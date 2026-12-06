import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage, set_link_color_palette
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# from utils import page_setup, load_data, COLORS, BG, REF_LINE, DIV_SCALE
from utils import page_setup, load_sample, COLORS, BG, REF_LINE, DIV_SCALE

page_setup("Hierarchical Clustering", "🌳",
           "Agglomerative clustering with Euclidean distance, without using Default.")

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
NICE = {"Age": "Age", "Income": "Income", "LoanAmount": "Loan Amount",
        "CreditScore": "Credit Score", "MonthsEmployed": "Job Tenure",
        "InterestRate": "Interest Rate", "DebtToIncomeRatio": "Debt-to-Income",
        "LoanToIncomeRatio": "Loan-to-Income"}
GROUP_COLORS = ["#338ced", "#e76624", "#00a888", "#d28e05",
                "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
LINKAGES = ["ward", "complete", "average", "single"]
K_RANGE = list(range(2, 11))

# ====================================================================== controls
with st.sidebar:
    st.header("Clustering settings")
    method = st.radio("Linkage", LINKAGES,
                      captions=["Merge groups that add the least variance",
                                "Distance between the two farthest points",
                                "Average distance between all pairs",
                                "Distance between the two closest points"])
    size_options = sorted({n for n in [500, 1000, 2000, 3000, 5000] if n < len(df)}
                    | {min(5000, len(df))})
    n_rows = st.select_slider("Sample size (borrowers)", options=size_options,
                              value=min(2000, len(df)),
                              help="Hierarchical clustering compares every pair of borrowers, "
                                   "so memory and time grow with the square of the sample.")
    n_leaves = st.slider("Branches shown in dendrogram", 10, 60, 30, 5,
                         help="The tree is cut off at the top N merges so it stays readable.")

st.info("**Standardized:** all 8 variables are scaled to mean 0, SD 1, and distances are "
        "**Euclidean**. **Default is not used** to build the clusters.")


# ====================================================================== modeling
@st.cache_data(show_spinner="Sampling and scaling data...")
def prepare(n_rows):
    data = df.sample(n=n_rows, random_state=42).reset_index(drop=True)
    X = StandardScaler().fit_transform(data[cluster_vars])
    return data, X


@st.cache_data(show_spinner="Building the tree and scoring K = 2 to 10...")
def build(n_rows, method):
    data, X = prepare(n_rows)
    Z = linkage(X, method=method, metric="euclidean")
    scores = []
    for k in K_RANGE:
        labels = fcluster(Z, t=k, criterion="maxclust")
        n_found = len(np.unique(labels))
        sil = silhouette_score(X, labels) if n_found > 1 else np.nan
        smallest = np.bincount(labels)[1:].min()
        scores.append({"K": k, "Avg silhouette": sil, "Smallest cluster": int(smallest)})
    return Z, pd.DataFrame(scores)


def cut_height(Z, k):
    """Height that cuts the tree into exactly k clusters (halfway between merges)."""
    h = Z[:, 2]
    return (h[-k] + h[-k + 1]) / 2


def describe_groups(centers_z):
    """Name each cluster after the 1-2 variables that stand out most."""
    names = []
    for row in centers_z:
        order = np.argsort(-np.abs(row))
        parts = [f"{'High' if row[j] > 0 else 'Low'} {NICE[cluster_vars[j]]}"
                 for j in order[:2] if abs(row[j]) >= 0.4]
        name = " · ".join(parts) if parts else "Average Profile"
        if name in names:
            j = order[2]
            name += f" · {'High' if row[j] > 0 else 'Low'} {NICE[cluster_vars[j]]}"
        names.append(name)
    return names


data, X = prepare(n_rows)
Z, scores = build(n_rows, method)
best = scores.loc[scores["Avg silhouette"].idxmax()]
best_k = int(best["K"])

st.success(f"**Optimal K for {method} linkage = {best_k}** "
           f"(highest average silhouette: {best['Avg silhouette']:.3f})")

c = st.columns(4)
c[0].metric("Linkage", method)
c[1].metric("Optimal K", best_k)
c[2].metric("Avg silhouette at optimal K", f"{best['Avg silhouette']:.3f}")
c[3].metric("Borrowers in sample", f"{n_rows:,}")

tab_dendro, tab_sil, tab_profile, tab_compare = st.tabs(
    ["Dendrogram", "Silhouette vs K", "Cluster Profiles (Optimal K)", "Compare Linkages"])

# ---------------------------------------------------------------- dendrogram
with tab_dendro:
    threshold = cut_height(Z, best_k)
    set_link_color_palette(GROUP_COLORS)
    d = dendrogram(Z, truncate_mode="lastp", p=n_leaves, color_threshold=threshold,
                   above_threshold_color="#5b6577", no_plot=True)

    fig = go.Figure()
    for xs, ys, color in zip(d["icoord"], d["dcoord"], d["color_list"]):
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=2),
                                 hoverinfo="y", showlegend=False))
    fig.add_hline(y=threshold, line_dash="dot", line_color="#ffffff",
                  annotation_text=f"cut here → K = {best_k}", annotation_position="top left",
                  annotation_font_color="#ffffff")
    leaf_x = [5 + 10 * i for i in range(len(d["ivl"]))]
    fig.update_layout(
        title=f"Dendrogram ({method} linkage, top {n_leaves} branches)",
        height=560, xaxis=dict(tickmode="array", tickvals=leaf_x, ticktext=d["ivl"],
                               tickangle=-60, title="Borrowers in each branch (count)"),
        yaxis_title="Merge distance (Euclidean, standardized)")
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Branches below the dotted cut line are colored by the cluster they end up in. "
               "Leaf labels like (312) mean 312 borrowers were merged below that point. "
               "Big vertical gaps above the cut suggest well-separated clusters.")

# ---------------------------------------------------------------- silhouette vs K
with tab_sil:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=scores["K"], y=scores["Avg silhouette"], mode="lines+markers",
                             line=dict(color=COLORS["Default"], width=2), marker=dict(size=8),
                             name="Avg silhouette"))
    fig.add_trace(go.Scatter(
        x=[best_k], y=[best["Avg silhouette"]], mode="markers+text",
        text=[f"Optimal K = {best_k}"], textposition="top right",
        marker=dict(symbol="star", size=20, color="#ffffff", line=dict(color=BG, width=1.5)),
        name="Optimal"))
    fig.update_layout(title=f"Average silhouette by K ({method} linkage); higher is better",
                      xaxis=dict(title="Number of clusters (K)", dtick=1),
                      yaxis_title="Average silhouette", height=450, showlegend=False)
    st.plotly_chart(fig, width="stretch", theme=None)

    def highlight(row):
        on = row["K"] == best_k
        return ["background-color: rgba(37,125,224,0.30); font-weight: 600" if on else ""] * len(row)

    st.dataframe(scores.style.apply(highlight, axis=1).format({"Avg silhouette": "{:.4f}"}),
                 hide_index=True, width="stretch")
    if method == "single" or best["Smallest cluster"] < 0.02 * n_rows:
        st.warning("At the optimal K the smallest cluster has only "
                   f"{int(best['Smallest cluster'])} borrowers. A high silhouette can come from "
                   "splitting off a few outliers rather than finding meaningful groups "
                   "(common with single linkage).")

# ---------------------------------------------------------------- profiles
with tab_profile:
    labels = fcluster(Z, t=best_k, criterion="maxclust")
    centers_z = np.array([X[labels == c].mean(axis=0) for c in np.unique(labels)])
    names = describe_groups(centers_z)
    data["Cluster"] = np.array(names)[labels - 1]
    order = list(data["Cluster"].value_counts().index)  # largest first
    color_map = dict(zip(order, GROUP_COLORS))

    st.markdown(f"##### Profile of the {best_k} clusters ({method} linkage)")
    sizes = data["Cluster"].value_counts().reindex(order)
    cols = st.columns(min(best_k, 4))
    for i, name in enumerate(order):
        cols[i % len(cols)].metric(name, f"{sizes[name]:,} borrowers")
        cols[i % len(cols)].caption(f"{sizes[name] / n_rows:.0%} of sample")

    # Mean and median of each variable, per cluster + overall
    rows = []
    for var in cluster_vars:
        row = {"Variable": NICE[var]}
        for name in order:
            vals = data.loc[data["Cluster"] == name, var]
            row[(name, "Mean")] = vals.mean()
            row[(name, "Median")] = vals.median()
        row[("All borrowers", "Mean")] = data[var].mean()
        row[("All borrowers", "Median")] = data[var].median()
        rows.append(row)
    profile = pd.DataFrame(rows).set_index("Variable")
    profile.columns = pd.MultiIndex.from_tuples(profile.columns)
    st.dataframe(profile.style.format("{:,.2f}"), width="stretch")

    # Visual: how far each cluster's mean is from the overall mean (in SDs)
    z = pd.DataFrame(centers_z, columns=[NICE[v] for v in cluster_vars])
    z["Cluster"] = names
    z_long = z.melt(id_vars="Cluster", var_name="Variable", value_name="Mean (z-score)")
    fig = px.bar(z_long, x="Variable", y="Mean (z-score)", color="Cluster", barmode="group",
                 color_discrete_map=color_map, category_orders={"Cluster": order},
                 title="Cluster means relative to all borrowers (0 = overall average, in SDs)")
    fig.add_hline(y=0, line_color=REF_LINE)
    fig.update_layout(height=450, legend=dict(orientation="h", yanchor="top", y=-0.2, x=0))
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Cluster names come from the 1–2 variables whose cluster mean differs most "
               "from the overall mean (|z| ≥ 0.4). Means and medians are in original units.")

# ---------------------------------------------------------------- compare linkages
with tab_compare:
    rows, curves = [], []
    for m in LINKAGES:
        _, s = build(n_rows, m)
        b = s.loc[s["Avg silhouette"].idxmax()]
        rows.append({"Linkage": m, "Optimal K": int(b["K"]),
                     "Best avg silhouette": b["Avg silhouette"],
                     "Smallest cluster at optimal K": int(b["Smallest cluster"])})
        curves.append(s.assign(Linkage=m))
    comp = pd.DataFrame(rows)

    fig = px.line(pd.concat(curves), x="K", y="Avg silhouette", color="Linkage", markers=True,
                  color_discrete_sequence=GROUP_COLORS[:4],
                  title="Average silhouette by K for every linkage")
    fig.update_layout(height=450, xaxis_dtick=1)
    st.plotly_chart(fig, width="stretch", theme=None)

    st.dataframe(comp.style.apply(
        lambda r: ["background-color: rgba(37,125,224,0.30); font-weight: 600"
                   if r["Linkage"] == method else ""] * len(r), axis=1)
        .format({"Best avg silhouette": "{:.4f}"}), hide_index=True, width="stretch")
    st.caption("Highlighted = the linkage selected in the sidebar. Check the smallest-cluster "
               "column: a high silhouette with a tiny cluster usually means outliers were split "
               "off, not that real groups were found.")
