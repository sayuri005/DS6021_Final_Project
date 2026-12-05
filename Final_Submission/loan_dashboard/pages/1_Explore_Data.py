import pandas as pd
import plotly.express as px
import streamlit as st

# from utils import (page_setup, load_data, numeric_columns,
#                    categorical_columns, COLORS, BG, REF_LINE, DIV_SCALE)
from utils import (page_setup, load_sample, numeric_columns,
                   categorical_columns, COLORS, BG, REF_LINE, DIV_SCALE)

page_setup("Explore Data", "🔎", "Get to know the borrowers before modeling.")

# df = load_data()
df = load_sample()
num_cols = numeric_columns(df)
cat_cols = categorical_columns(df)

tabs = st.tabs([
    "Row Count",
    "Default Breakdown",
    "Numeric Summary",
    "Missing Data",
    "Categorical Variables",
    "Binned Default Rates",
    "Correlation Heatmap",
    "Scatterplot",
])

# ---------------------------------------------------------------- 1
with tabs[0]:
    st.subheader("Dataset Size")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total rows", f"{len(df):,}")
    c2.metric("Columns", df.shape[1] - 1)  # minus the helper Outcome column
    c3.metric("Unique borrowers (LoanID)", f"{df['LoanID'].nunique():,}")
    st.markdown("##### Preview")
    st.dataframe(df.drop(columns="Outcome").head(10), hide_index=True)

# ---------------------------------------------------------------- 2
with tabs[1]:
    st.subheader("Default vs. No Default")
    counts = df["Outcome"].value_counts().reset_index()
    counts.columns = ["Status", "Count"]
    counts["Percent"] = (counts["Count"] / counts["Count"].sum() * 100).round(2)

    c1, c2 = st.columns(2)
    for col, (_, row) in zip([c1, c2], counts.iterrows()):
        col.metric(row["Status"], f"{row['Percent']:.1f}%")
        col.caption(f"{row['Count']:,} borrowers")

    fig = px.pie(counts, names="Status", values="Count", hole=0.55,
                 color="Status", color_discrete_map=COLORS)
    fig.update_traces(textinfo="percent+label", marker_line=dict(color=BG, width=3))
    fig.update_layout(showlegend=False, height=380)
    st.plotly_chart(fig, width="stretch", theme=None)

# ---------------------------------------------------------------- 3
with tabs[2]:
    st.subheader("Summary Statistics for a Numeric Variable")
    col = st.selectbox("Choose a numeric variable", num_cols, key="summary_var")
    s = df[col]

    c = st.columns(6)
    stats = {"Min": s.min(), "Max": s.max(), "Range": s.max() - s.min(),
             "Median": s.median(), "Mean": s.mean(), "Mode": s.mode().iloc[0]}
    for box, (name, value) in zip(c, stats.items()):
        box.metric(name, f"{value:,.2f}")

    fig = px.histogram(df, x=col, nbins=50, title=f"Distribution of {col}",
                       color_discrete_sequence=[COLORS["No Default"]])
    fig.update_layout(yaxis_title="Count", bargap=0.05)
    st.plotly_chart(fig, width="stretch", theme=None)

# ---------------------------------------------------------------- 4
with tabs[3]:
    st.subheader("Missing Data")
    missing = df.drop(columns="Outcome").isna().sum().reset_index()
    missing.columns = ["Column", "Missing Count"]
    missing["Missing %"] = (missing["Missing Count"] / len(df) * 100).round(2)

    total_missing = missing["Missing Count"].sum()
    if total_missing == 0:
        st.success("No missing values found in any column.")
    else:
        st.warning(f"{total_missing:,} missing values found.")
    st.dataframe(missing, hide_index=True)

    st.markdown("""
    **Notes**
    - The dataset has no missing values, so no rows need to be dropped or imputed.
    - `LoanID` is a unique identifier and should not be used as a model feature.
    - `DTIRatio` was renamed to `DebtToIncomeRatio`, and `LoanToIncomeRatio`
      (LoanAmount / Income) was added. Income is never 0, so the ratio has no missing values.
    """)

# ---------------------------------------------------------------- 5
with tabs[4]:
    st.subheader("Default Counts and Rates by Categorical Variable")
    col = st.selectbox("Choose a categorical variable", cat_cols, key="bar_var")

    # one row per category: counts + default %
    table = (df.groupby(col)["Default"]
               .agg(Total="count", Defaults="sum")
               .reset_index())
    table["No Defaults"] = table["Total"] - table["Defaults"]
    table["Default %"] = (table["Defaults"] / table["Total"] * 100).round(2)

    c1, c2 = st.columns(2)
    with c1:
        grouped = df.groupby([col, "Outcome"]).size().reset_index(name="Count")
        # within-category share, shown on hover and as the label
        grouped["Pct"] = grouped["Count"] / grouped.groupby(col)["Count"].transform("sum") * 100
        grouped["Label"] = grouped.apply(lambda r: f"{r['Count']:,}<br>({r['Pct']:.1f}%)", axis=1)
        fig = px.bar(grouped, x=col, y="Count", color="Outcome", barmode="group",
                     text="Label", color_discrete_map=COLORS, title="Counts")
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(margin=dict(r=40))
        st.plotly_chart(fig, width="stretch", theme=None)
    with c2:
        overall = df["Default"].mean() * 100
        fig = px.bar(table, x=col, y="Default %", text="Default %",
                     title=f"Default rate (%) · dotted line = overall {overall:.1f}%",
                     color_discrete_sequence=[COLORS["Default"]])
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
        fig.add_hline(y=overall, line_dash="dot", line_color=REF_LINE)
        st.plotly_chart(fig, width="stretch", theme=None)

    st.dataframe(table[[col, "Total", "No Defaults", "Defaults", "Default %"]],
                 hide_index=True)

# ---------------------------------------------------------------- 6
with tabs[5]:
    st.subheader("Default Rate by Binned Numeric Variable")
    c1, c2, c3 = st.columns(3)
    col = c1.selectbox("Numeric variable", num_cols, key="bin_var")
    n_bins = c2.slider("Number of bins", 2, 30, 10)
    show = c3.radio("Show", ["Default rate (%)", "Counts"], horizontal=True)

    binned = df[[col, "Default", "Outcome"]].copy()
    # pd.cut splits the range into equal-width bins
    binned["Bin"] = pd.cut(binned[col], bins=n_bins).astype(str)
    order = sorted(binned["Bin"].unique(),
                   key=lambda b: float(b.strip("(]").split(",")[0]))

    if show == "Default rate (%)":
        rate = binned.groupby("Bin")["Default"].agg(["mean", "count"]).reset_index()
        rate["Default Rate (%)"] = (rate["mean"] * 100).round(2)
        fig = px.bar(rate, x="Bin", y="Default Rate (%)", hover_data=["count"],
                     category_orders={"Bin": order}, text="Default Rate (%)",
                     color_discrete_sequence=[COLORS["Default"]])
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
    else:
        counts = binned.groupby(["Bin", "Outcome"]).size().reset_index(name="Count")
        fig = px.bar(counts, x="Bin", y="Count", color="Outcome",
                     barmode="group", color_discrete_map=COLORS,
                     category_orders={"Bin": order})
    fig.update_layout(xaxis_title=f"{col} (binned)")
    st.plotly_chart(fig, width="stretch", theme=None)

# ---------------------------------------------------------------- 7
with tabs[6]:
    st.subheader("Correlation Heatmap (numeric variables + Default)")
    corr = df[num_cols + ["Default"]].corr().round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale=DIV_SCALE,
                    zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(height=650, xaxis_showgrid=False, yaxis_showgrid=False)
    st.plotly_chart(fig, width="stretch", theme=None)

# ---------------------------------------------------------------- 8
with tabs[7]:
    st.subheader("Relationship Between Two Variables")
    c1, c2, c3 = st.columns(3)
    x = c1.selectbox("X variable", num_cols, index=0, key="sx")
    y = c2.selectbox("Y variable", num_cols, index=1, key="sy")
    n = c3.slider("Sample size (points)", 500, 20000, 5000, step=500)
    st.caption("A random sample is plotted because 255k points would be slow to draw.")

    sample = df.sample(n=n, random_state=42)
    fig = px.scatter(sample, x=x, y=y, color="Outcome",
                     color_discrete_map=COLORS, opacity=0.55)
    fig.update_traces(marker=dict(size=6, line=dict(width=0)))
    fig.update_layout(height=550)
    st.plotly_chart(fig, width="stretch", theme=None)
