import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

# from utils import page_setup, load_data, COLORS, BG, REF_LINE, DIV_SCALE
from utils import page_setup, load_sample, COLORS, BG, REF_LINE, DIV_SCALE

page_setup("K-Means Clustering", " ",
           "Group borrowers by their financial profile, without using Default.")

# df = load_data()
df = load_sample()

# Variables used to build the clusters (Default is NOT included)
cluster_vars = [
    'Age',
    'Income',
    'LoanAmount',
    'CreditScore',
    'MonthsEmployed',
    'InterestRate',
    'DebtToIncomeRatio',
    'LoanToIncomeRatio'
]
# Friendly names used in the group labels
NICE = {"Age": "Age", "Income": "Income", "LoanAmount": "Loan Amount",
        "CreditScore": "Credit Score", "MonthsEmployed": "Job Tenure",
        "InterestRate": "Interest Rate", "DebtToIncomeRatio": "Debt-to-Income",
        "LoanToIncomeRatio": "Loan-to-Income"}
# One color per group (validated for dark backgrounds); max 8 groups
GROUP_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05",
                "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
K_RANGE = range(2, 11)  # Ks shown on the elbow / silhouette charts

# ====================================================================== controls
with st.sidebar:
    st.header("Clustering settings")
    k = st.slider("Number of clusters (K)", 2, 8, 4)
    n_rows = st.select_slider("Rows used (random sample)",
                                    options=sorted({250, 500, 750, 1000, len(df)}), value=len(df))
    st.caption("Silhouette scores are estimated on a random 10,000-row subsample "
               "(computing them on every row is very slow).")

st.info("**Standardized:** all 8 variables are scaled to mean 0, SD 1 before clustering, so "
        "large-valued variables like Income don't dominate the distances. "
        "**Default is not used to build the clusters.** It's only shown afterwards, on the "
        "*Default Rate by Group* tab, to describe the groups.")


# ====================================================================== modeling
@st.cache_data(show_spinner="Scaling data...")
def prepare(n_rows):
    data = df.sample(n=min(n_rows, len(df)), random_state=42).reset_index(drop=True)
    X = StandardScaler().fit_transform(data[cluster_vars])
    return data, X


@st.cache_data(show_spinner="Trying K = 2 to 10 for the elbow and silhouette charts...")
def k_search(n_rows):
    data, X = prepare(n_rows)
    rows = []
    for kk in K_RANGE:
        km = KMeans(n_clusters=kk, n_init=10, random_state=42).fit(X)
        rows.append({
            "K": kk,
            "WCSS": km.inertia_,                                # total within-cluster sum of squares
            "Mean within-cluster variation": km.inertia_ / len(X),  # avg squared distance to centroid
            "Avg silhouette": silhouette_score(X, km.labels_, sample_size=min(10000, len(X)),
                                               random_state=42),
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner="Fitting K-means...")
def fit_k(n_rows, k):
    data, X = prepare(n_rows)
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    labels = km.labels_

    # subsample for silhouette values + 2D map (keeps it fast)
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X), size=min(5000, len(X)), replace=False)
    sil = silhouette_samples(X[idx], labels[idx])
    pca = PCA(n_components=2, random_state=42).fit(X)
    xy = pca.transform(X[idx])
    centers_xy = pca.transform(km.cluster_centers_)
    return (labels, km.cluster_centers_, km.inertia_, idx, sil, xy, centers_xy,
            pca.explained_variance_ratio_)


def describe_groups(centers_z):
    """Turn each centroid (in z-scores) into a short descriptive name,
    e.g. 'High Income · Low Loan-to-Income'."""
    names = []
    for i, row in enumerate(centers_z):
        order = np.argsort(-np.abs(row))
        parts = [f"{'High' if row[j] > 0 else 'Low'} {NICE[cluster_vars[j]]}"
                 for j in order[:2] if abs(row[j]) >= 0.4]
        name = " · ".join(parts) if parts else "Average Profile"
        if name in names:  # keep names unique
            third = order[2]
            name += f" · {'High' if row[third] > 0 else 'Low'} {NICE[cluster_vars[third]]}"
        names.append(name)
    return names


search = k_search(n_rows)
data, X = prepare(n_rows)
labels, centers_z, wcss, idx, sil, xy, centers_xy, pca_var = fit_k(n_rows, k)

group_names = describe_groups(centers_z)
group_of = np.array(group_names)[labels]
data["Group"] = group_of
color_map = dict(zip(group_names, GROUP_COLORS))
group_order = list(pd.Series(group_of).value_counts().index)  # largest group first

chosen = search.loc[search["K"] == k].iloc[0]
best_sil_k = int(search.loc[search["Avg silhouette"].idxmax(), "K"])

c = st.columns(4)
c[0].metric("K (clusters)", k)
c[1].metric("Avg silhouette", f"{chosen['Avg silhouette']:.3f}")
c[2].metric("WCSS", f"{chosen['WCSS']:,.0f}")
c[3].metric("Mean within-cluster variation", f"{chosen['Mean within-cluster variation']:.3f}")

tab_k, tab_prof, tab_sil, tab_map, tab_def = st.tabs(
    ["Choosing K", "Group Profiles", "Silhouette Values", "Cluster Map", "Default Rate by Group"])

# ---------------------------------------------------------------- choosing K
with tab_k:
    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        "Elbow: WCSS by K (look for the bend)",
        "Average silhouette by K (higher is better)"))
    fig.add_trace(go.Scatter(x=search["K"], y=search["WCSS"], mode="lines+markers",
                             line=dict(color=COLORS["No Default"], width=2),
                             marker=dict(size=8), name="WCSS"), row=1, col=1)
    fig.add_trace(go.Scatter(x=search["K"], y=search["Avg silhouette"], mode="lines+markers",
                             line=dict(color=COLORS["Default"], width=2),
                             marker=dict(size=8), name="Avg silhouette"), row=1, col=2)
    # mark the chosen K on both charts
    for col, ycol in [(1, "WCSS"), (2, "Avg silhouette")]:
        fig.add_trace(go.Scatter(
            x=[k], y=[chosen[ycol]], mode="markers+text", text=[f"Chosen K = {k}"],
            textposition="top right", showlegend=False,
            marker=dict(symbol="star", size=18, color="#ffffff", line=dict(color=BG, width=1.5))),
            row=1, col=col)
    fig.update_xaxes(title_text="Number of clusters (K)", dtick=1)
    fig.update_yaxes(title_text="WCSS", row=1, col=1)
    fig.update_yaxes(title_text="Average silhouette", row=1, col=2)
    fig.update_layout(height=450, showlegend=False)
    st.plotly_chart(fig, width="stretch", theme=None)

    def highlight(row):
        if row["K"] == k:
            return ["background-color: rgba(37,125,224,0.30); font-weight: 600"] * len(row)
        return [""] * len(row)

    st.markdown("##### K vs WCSS, mean within-cluster variation and average silhouette")
    st.dataframe(search.style.apply(highlight, axis=1)
                 .format({"WCSS": "{:,.0f}", "Mean within-cluster variation": "{:.4f}",
                          "Avg silhouette": "{:.4f}"}),
                 hide_index=True, width="stretch")
    st.caption(f"Highlighted = your chosen K. Highest average silhouette is at K = {best_sil_k}. "
               "Mean within-cluster variation = WCSS / number of rows (average squared "
               "distance from a borrower to its group's center, in standardized units).")

# ---------------------------------------------------------------- profiles
with tab_prof:
    sizes = data["Group"].value_counts().reindex(group_order)
    profile = (data.groupby("Group")[cluster_vars].mean().reindex(group_order)
               .rename(columns=NICE).round(2))
    profile.insert(0, "Borrowers", sizes.values)
    profile.insert(1, "% of borrowers", (sizes.values / len(data) * 100).round(1))

    st.markdown("##### Group sizes")
    fig = px.bar(x=sizes.values, y=sizes.index, orientation="h", color=sizes.index,
                 color_discrete_map=color_map, text=[f"{v:,} ({v / len(data):.0%})" for v in sizes],
                 labels={"x": "Borrowers", "y": ""})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(showlegend=False, height=60 + 55 * k, margin=dict(t=20, r=80),
                      yaxis=dict(categoryorder="array", categoryarray=group_order[::-1]))
    st.plotly_chart(fig, width="stretch", theme=None)

    st.markdown("##### What makes each group different (z-scores of the group centers)")
    z = pd.DataFrame(centers_z, index=group_names,
                     columns=[NICE[v] for v in cluster_vars]).reindex(group_order)
    fig = px.imshow(z.round(2), text_auto=True, color_continuous_scale=DIV_SCALE,
                    zmin=-1.5, zmax=1.5, aspect="auto")
    fig.update_layout(height=120 + 60 * k, xaxis_showgrid=False, yaxis_showgrid=False,
                      coloraxis_colorbar=dict(title="z"), margin=dict(t=20))
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Orange = above the overall average, blue = below (in standard deviations). "
               "Group names come from the 1–2 variables that stand out most (|z| ≥ 0.4).")

    st.markdown("##### Group averages (original units)")
    st.dataframe(profile, width="stretch")

# ---------------------------------------------------------------- silhouette values
with tab_sil:
    sil_df = pd.DataFrame({"Group": group_of[idx], "Silhouette": sil})
    sil_df["Group"] = pd.Categorical(sil_df["Group"], categories=group_order, ordered=True)
    sil_df = sil_df.sort_values(["Group", "Silhouette"], ascending=[True, False])
    sil_df["Rank"] = range(len(sil_df))

    fig = px.bar(sil_df, x="Silhouette", y="Rank", color="Group", orientation="h",
                 color_discrete_map=color_map, category_orders={"Group": group_order},
                 title="Silhouette value of each borrower, grouped by cluster")
    fig.update_traces(marker_line_width=0, width=1.0)
    fig.add_vline(x=sil.mean(), line_dash="dot", line_color=REF_LINE,
                  annotation_text=f"average = {sil.mean():.3f}", annotation_position="top right")
    fig.update_layout(height=650, bargap=0, yaxis=dict(visible=False, autorange="reversed"),
                      barcornerradius=0, margin=dict(t=60), legend=dict(orientation="h", yanchor="top", y=-0.15, x=0, title_text=""))
    st.plotly_chart(fig, width="stretch", theme=None)

    by_group = (sil_df.groupby("Group", observed=True)["Silhouette"]
                .agg(["mean", "min", "max", "count"]).round(3)
                .rename(columns={"mean": "Avg silhouette", "count": "Borrowers in sample"}))
    st.dataframe(by_group, width="stretch")
    st.caption("Silhouette ranges from −1 to 1: near 1 = clearly in the right group, near 0 = "
               "on the border between groups, below 0 = probably closer to another group. "
               "Shown for a 5,000-borrower sample.")

# ---------------------------------------------------------------- PCA map
with tab_map:
    map_df = pd.DataFrame({"PC1": xy[:, 0], "PC2": xy[:, 1], "Group": group_of[idx]})
    fig = px.scatter(map_df, x="PC1", y="PC2", color="Group", opacity=0.55,
                     color_discrete_map=color_map, category_orders={"Group": group_order},
                     title="Groups projected onto 2 principal components")
    fig.update_traces(marker=dict(size=5, line=dict(width=0)))
    # label each group at its center so color isn't the only cue
    for name, (cx, cy) in zip(group_names, centers_xy):
        fig.add_annotation(x=cx, y=cy, text=f"<b>{name}</b>", showarrow=False,
                           font=dict(color="#ffffff", size=12), bgcolor="rgba(14,17,23,0.75)",
                           bordercolor=color_map[name], borderwidth=1.5, borderpad=4)
    fig.update_layout(height=650, margin=dict(t=60), legend=dict(orientation="h", yanchor="top", y=-0.15, x=0, title_text=""),
                      xaxis_title=f"PC1 ({pca_var[0]:.0%} of variance)",
                      yaxis_title=f"PC2 ({pca_var[1]:.0%} of variance)")
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("PCA squeezes the 8 standardized variables into 2 dimensions just for "
               "plotting, so some groups that look overlapping here are separated in the "
               "other dimensions. 5,000 borrowers shown.")

# ---------------------------------------------------------------- default rate (profiling only)
with tab_def:
    st.caption("Default was **not** used to build the groups. This only checks whether the "
               "groups the algorithm found happen to differ in default risk.")
    rate = (data.groupby("Group")["Default"].agg(["mean", "count"]).reindex(group_order)
            .reset_index())
    rate["Default rate (%)"] = (rate["mean"] * 100).round(2)
    overall = data["Default"].mean() * 100

    fig = px.bar(rate, x="Default rate (%)", y="Group", orientation="h", color="Group",
                 color_discrete_map=color_map, text="Default rate (%)",
                 title=f"Default rate by group · dotted line = overall {overall:.1f}%")
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
    fig.add_vline(x=overall, line_dash="dot", line_color=REF_LINE)
    fig.update_layout(showlegend=False, height=120 + 55 * k, margin=dict(r=60),
                      yaxis=dict(categoryorder="array", categoryarray=group_order[::-1], title=""))
    st.plotly_chart(fig, width="stretch", theme=None)

    st.dataframe(rate[["Group", "count", "Default rate (%)"]]
                 .rename(columns={"count": "Borrowers"}), hide_index=True, width="stretch")
