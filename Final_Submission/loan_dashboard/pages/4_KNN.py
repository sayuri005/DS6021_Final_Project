import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# from utils import page_setup, load_data, numeric_columns, categorical_columns, COLORS, BG, SEQ_SCALE
from utils import page_setup, load_sample, numeric_columns, categorical_columns, COLORS, BG, SEQ_SCALE

page_setup("KNN", " ",
           "K-nearest neighbors: tune K, distance metric and voting rule with cross-validation.")

# df = load_data()
df = load_sample()
num_cols = numeric_columns(df)
cat_cols = categorical_columns(df)
K_OPTIONS = list(range(1, 41, 2))  # 1, 3, 5, ..., 39

# ====================================================================== controls
# A form means the (slow) grid search only runs when you press the button
with st.sidebar.form("knn_settings"):
    st.header("Grid search settings")
    num_feats = st.multiselect("Numeric features", num_cols, num_cols)
    cat_feats = st.multiselect("Categorical features (one-hot encoded)", cat_cols, cat_cols)

    k_min, k_max = st.select_slider("Range of K (odd values)", options=K_OPTIONS, value=(1, 39))
    metrics = st.multiselect("Distance metric", ["euclidean", "manhattan"],
                             ["euclidean", "manhattan"])
    weights = st.multiselect("Voting rule", ["uniform", "distance"], ["uniform", "distance"])
    cv_folds = st.slider("Cross-validation folds", 3, 10, 5)

    st.divider()
    test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
        # KNN compares every pair of rows, so it is capped at 5,000 even with the full data
    knn_sizes = sorted({250, 500, 750, 1000, min(len(df), 5000)})
    n_rows = st.select_slider("Rows used (random sample)", options=knn_sizes,
                              value=knn_sizes[-1],
                              help="KNN compares every point to every other point, so it gets "
                                   "slow quickly. ~30 s for 5,000 rows with the full grid.")
    st.form_submit_button("Run grid search", type="primary", width="stretch")

if not (num_feats or cat_feats) or not metrics or not weights:
    st.warning("Pick at least one feature, one distance metric and one voting rule.")
    st.stop()

k_values = [k for k in K_OPTIONS if k_min <= k <= k_max]


# ====================================================================== modeling
def split(num_feats, cat_feats, test_size, n_rows):
    data = df.sample(n=min(n_rows, len(df)), random_state=42)
    X = data[list(num_feats) + list(cat_feats)]
    y = data["Default"]
    # stratify=y keeps the same default rate in train and test
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)


def build_pipeline(num_feats, cat_feats):
    # KNN uses distances, so numeric features must be on the same scale
    # drop="if_binary": KNN has no coefficients, so there is no multicollinearity to avoid.
    # Only 2-level variables (Yes/No) lose one column, so they don't count double in the distance.
    prep = ColumnTransformer([
        ("num", StandardScaler(), list(num_feats)),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), list(cat_feats)),
    ])
    return Pipeline([("prep", prep), ("knn", KNeighborsClassifier())])


@st.cache_data(show_spinner="Running grid search (this can take a minute)...")
def run_grid(num_feats, cat_feats, k_values, metrics, weights, cv_folds, test_size, n_rows):
    X_train, X_test, y_train, y_test = split(num_feats, cat_feats, test_size, n_rows)

    grid = GridSearchCV(
        build_pipeline(num_feats, cat_feats),
        param_grid={"knn__n_neighbors": list(k_values),
                    "knn__metric": list(metrics),
                    "knn__weights": list(weights)},
        scoring="balanced_accuracy",
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42),
        return_train_score=True,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    results_df = pd.DataFrame(grid.cv_results_)
    results_df["k"] = results_df["param_knn__n_neighbors"].astype(int)
    results_df["metric"] = results_df["param_knn__metric"]
    results_df["cv_balanced_error"] = 1 - results_df["mean_test_score"]
    results_df["train_balanced_error"] = 1 - results_df["mean_train_score"]
    results_df["weights"] = results_df["param_knn__weights"]
    results_df["sd_cv_balanced_error"] = results_df["std_test_score"]

    best = grid.best_params_
    best_pred = grid.predict(X_test)
    return results_df, best, y_test.to_numpy(), best_pred


@st.cache_data(show_spinner="Fitting your model...")
def fit_one(num_feats, cat_feats, k, metric, weight, test_size, n_rows):
    X_train, X_test, y_train, y_test = split(num_feats, cat_feats, test_size, n_rows)
    pipe = build_pipeline(num_feats, cat_feats)
    pipe.set_params(knn__n_neighbors=k, knn__metric=metric, knn__weights=weight)
    pipe.fit(X_train, y_train)
    return y_test.to_numpy(), pipe.predict(X_test)


def test_metrics(y, pred):
    acc = accuracy_score(y, pred)
    bal = balanced_accuracy_score(y, pred)
    return {
        "Accuracy": acc,
        "Classification error (1 - accuracy)": 1 - acc,
        "Balanced accuracy": bal,
        "Balanced classification error": 1 - bal,
        "Precision for Default": precision_score(y, pred, zero_division=0),
        "Recall for Default": recall_score(y, pred, zero_division=0),
        "F1 for Default": f1_score(y, pred, zero_division=0),
    }


def confusion_fig(y, pred, title):
    cm = confusion_matrix(y, pred)
    labels = ["No Default (0)", "Default (1)"]
    text = [[f"{cm[i, j]:,}<br>({cm[i, j] / cm.sum():.1%})" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, text=text, texttemplate="%{text}",
                               textfont=dict(size=15), colorscale=SEQ_SCALE, showscale=False))
    fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="Actual",
                      yaxis_autorange="reversed", height=380,
                      xaxis_showgrid=False, yaxis_showgrid=False)
    return fig


results_df, best, y_test, best_pred = run_grid(
    tuple(num_feats), tuple(cat_feats), tuple(k_values), tuple(metrics), tuple(weights),
    cv_folds, test_size, n_rows)

best_k, best_metric, best_weight = (best["knn__n_neighbors"], best["knn__metric"],
                                    best["knn__weights"])
# the exact row GridSearchCV chose (ties are broken by grid order)
is_best = ((results_df["k"] == best_k) & (results_df["metric"] == best_metric) &
           (results_df["weights"] == best_weight))
best_row = results_df.loc[is_best].iloc[0]

st.info("**Standardized:** numeric features are scaled to mean 0, SD 1 with `StandardScaler` "
        "before computing distances, so large-valued variables like Income can't dominate. "
        "The scaler is part of the pipeline, so in every CV fold it is fit on the training "
        "part only (no leakage into the validation fold or test set). Categorical variables "
        "become 0/1 dummy columns (one column per level; Yes/No variables get a single column "
        "so they don't count double in the distance).")

st.info(f"**About the sample:** to keep the page fast, this dashboard fits the models on a random "
        f"sample of {n_rows:,} of the {len(df):,} loans (change it with *Rows used* in the "
        f"sidebar), not the full dataset. The sample uses a fixed random seed (42), so you get the "
        f"same sample on every run. Because KNN is a small-sample estimate, the best K can differ "
        f"from our full-data notebook (K = 1 there), but the CV errors for nearby values of K are "
        f"very close, so the difference is mostly noise.")

st.success(f"**Best model (lowest CV balanced error):** K = {best_k}, {best_metric} distance, "
           f"{best_weight} voting. CV balanced error = {best_row['cv_balanced_error']:.3f}")

# ====================================================================== your pick
st.markdown("#### Pick your own model to compare on the test set")
c1, c2, c3 = st.columns(3)
my_k = c1.selectbox("K", k_values, index=k_values.index(best_k))
my_metric = c2.selectbox("Distance metric", metrics, index=metrics.index(best_metric))
my_weight = c3.selectbox("Voting rule", weights, index=weights.index(best_weight))

tab_plot, tab_table, tab_test = st.tabs(
    ["CV Error vs K", "Grid Search Results", "Test Set: Best vs Your Model"])

# ---------------------------------------------------------------- plot
with tab_plot:
    plot_df = results_df.sort_values("k").copy()
    plot_df["Setting"] = plot_df["metric"] + " · " + plot_df["weights"]
    fig = px.line(plot_df, x="k", y="cv_balanced_error", color="metric", line_dash="weights",
                  markers=True, hover_data={"sd_cv_balanced_error": ":.4f",
                                            "train_balanced_error": ":.4f",
                                            "cv_balanced_error": ":.4f"},
                  color_discrete_map={"euclidean": COLORS["No Default"],
                                      "manhattan": COLORS["Default"]},
                  labels={"k": "Number of neighbors (K)",
                          "cv_balanced_error": "CV balanced classification error",
                          "metric": "Distance", "weights": "Voting"},
                  title=f"{cv_folds}-fold CV balanced classification error by K")
    fig.update_traces(line=dict(width=2), marker=dict(size=7))

    # star + label on the best model
    fig.add_trace(go.Scatter(
        x=[best_k], y=[best_row["cv_balanced_error"]], mode="markers+text",
        marker=dict(symbol="star", size=20, color="#ffffff", line=dict(color=BG, width=1.5)),
        text=[f"Best: K={best_k}, {best_metric}, {best_weight}"], textposition="bottom center",
        name="Best model"))

    # ring around the user's pick (if different from best)
    mine = results_df[(results_df["k"] == my_k) & (results_df["metric"] == my_metric) &
                      (results_df["weights"] == my_weight)].iloc[0]
    if (my_k, my_metric, my_weight) != (best_k, best_metric, best_weight):
        fig.add_trace(go.Scatter(
            x=[my_k], y=[mine["cv_balanced_error"]], mode="markers",
            marker=dict(symbol="circle-open", size=18, color="#ffffff", line=dict(width=2)),
            name="Your pick"))
    fig.update_layout(height=520, xaxis=dict(dtick=2))
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Lower is better. Where a dotted line is hidden, the two voting rules gave "
               "identical results. Balanced error averages the error rate of each class, so the "
               "rare Default class counts as much as No Default.")

# ---------------------------------------------------------------- table
with tab_table:
    table = (results_df[["k", "metric", "weights", "cv_balanced_error",
                         "sd_cv_balanced_error", "train_balanced_error", "rank_test_score"]]
             .sort_values("rank_test_score")
             .rename(columns={"rank_test_score": "rank"}))

    def highlight_best(row):
        best = (row["k"], row["metric"], row["weights"]) == (best_k, best_metric, best_weight)
        return ["background-color: rgba(37,125,224,0.30); font-weight: 600" if best else ""] * len(row)

    st.dataframe(table.style.apply(highlight_best, axis=1)
                 .format({"cv_balanced_error": "{:.4f}", "sd_cv_balanced_error": "{:.4f}",
                          "train_balanced_error": "{:.4f}"}),
                 hide_index=True, width="stretch", height=450)
    st.caption("Highlighted row = best model chosen by GridSearchCV (ties share a rank; the "
               "first one in the grid wins). With **distance** voting, training error is ~0 "
               "because each training point is its own nearest neighbor.")

# ---------------------------------------------------------------- test set
with tab_test:
    my_y, my_pred = fit_one(tuple(num_feats), tuple(cat_feats), my_k, my_metric, my_weight,
                            test_size, n_rows)
    best_m = test_metrics(y_test, best_pred)
    my_m = test_metrics(my_y, my_pred)

    compare = pd.DataFrame({
        "Metric": list(best_m.keys()),
        f"Best (K={best_k}, {best_metric}, {best_weight})": list(best_m.values()),
        f"Yours (K={my_k}, {my_metric}, {my_weight})": list(my_m.values()),
    })
    st.dataframe(compare.style.format({c: "{:.3f}" for c in compare.columns[1:]}),
                 hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    c1.plotly_chart(confusion_fig(y_test, best_pred, "Best model: test confusion matrix"),
                    width="stretch", theme=None)
    c2.plotly_chart(confusion_fig(my_y, my_pred, "Your model: test confusion matrix"),
                    width="stretch", theme=None)
