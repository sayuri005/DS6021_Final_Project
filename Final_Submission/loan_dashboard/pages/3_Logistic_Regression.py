import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# from utils import page_setup, load_data, numeric_columns, categorical_columns, COLORS, BG, REF_LINE, SEQ_SCALE
from utils import page_setup, load_sample, numeric_columns, categorical_columns, COLORS, BG, REF_LINE, SEQ_SCALE

warnings.filterwarnings("ignore")

page_setup("Logistic Regression", " ",
           "Predict Default (1) vs No Default (0) and tune the classification threshold.")

# df = load_data()
df = load_sample()
num_cols = numeric_columns(df)
cat_cols = categorical_columns(df)

# ====================================================================== controls
with st.sidebar:
    st.header("Model settings")
    num_feats = st.multiselect("Numeric features", num_cols, num_cols)
    cat_feats = st.multiselect("Categorical features (one-hot encoded)", cat_cols, cat_cols)

    reg = st.radio("Regularization", ["None", "Ridge (L2)", "Lasso (L1)"])
    lam = 0.0
    if reg != "None":
        lam = st.select_slider(
            "Lambda (λ); larger = stronger penalty",
            options=[0.01, 0.1, 1, 10, 100, 1000, 5000, 10000, 50000], value=100,
            help="sklearn uses C = 1/λ. The penalty is compared to the total loss over "
                 "all training rows, so with many rows λ must be large to have an effect.")

    st.divider()
    test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
    n_rows = st.select_slider("Rows used (random sample)",
                              options=sorted({250, 500, 750, 1000, len(df)}), value=len(df),
                              help="Smaller samples train much faster, especially for Lasso + polynomial.")

if not num_feats and not cat_feats:
    st.warning("Pick at least one feature in the sidebar.")
    st.stop()


# ====================================================================== modeling
@st.cache_data(show_spinner="Training model...")
def fit(num_feats, cat_feats, reg, lam, test_size, n_rows):
    data = df.sample(n=min(n_rows, len(df)), random_state=42)
    X = data[list(num_feats) + list(cat_feats)]
    y = data["Default"]
    # stratify=y keeps the same default rate (~11.6%) in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=42)

    prep = ColumnTransformer([
        ("num", StandardScaler(), list(num_feats)),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), list(cat_feats)),
    ])
    # l1_ratio = 0 -> Ridge (L2), l1_ratio = 1 -> Lasso (L1); C = 1/λ
    if reg == "None":
        model = LogisticRegression(C=np.inf, max_iter=1000)
    elif reg == "Ridge (L2)":
        model = LogisticRegression(C=1 / lam, l1_ratio=0.0, max_iter=1000)
    else:
        model = LogisticRegression(C=1 / lam, l1_ratio=1.0, solver="liblinear", max_iter=1000)

    pipe = Pipeline([("prep", prep), ("model", model)]).fit(X_train, y_train)

    names = [n.replace("num__", "").replace("cat__", "")
             for n in pipe.named_steps["prep"].get_feature_names_out()]
    coef = pipe.named_steps["model"].coef_[0]
    coefs = pd.DataFrame({"Feature": names, "Coefficient": coef, "Odds Ratio": np.exp(coef)})

    return dict(
        coefs=coefs,
        intercept=pipe.named_steps["model"].intercept_[0],
        y_train=y_train.to_numpy(), p_train=pipe.predict_proba(X_train)[:, 1],
        y_test=y_test.to_numpy(), p_test=pipe.predict_proba(X_test)[:, 1],
    )


def threshold_metrics(y, p, t):
    pred = (p >= t).astype(int)
    return {"Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "AUC": roc_auc_score(y, p),
            "Log Loss": log_loss(y, p)}


res = fit(tuple(num_feats), tuple(cat_feats), reg, lam, test_size, n_rows)
y_test, p_test = res["y_test"], res["p_test"]

# ====================================================================== threshold
st.markdown("#### Classification threshold")
threshold = st.slider("Predict **Default** when the predicted probability is ≥ threshold",
                      0.01, 0.99, 0.50, 0.01, key="threshold")

test_m = threshold_metrics(y_test, p_test, threshold)
train_m = threshold_metrics(res["y_train"], res["p_train"], threshold)

c = st.columns(6)
for box, (name, value) in zip(c, test_m.items()):
    box.metric(f"Test {name}", f"{value:.3f}")
st.caption("Accuracy, precision, recall and F1 change with the threshold. "
           "AUC and log loss use the raw probabilities, so they don't.")

tab_cm, tab_err, tab_roc, tab_coef, tab_metrics = st.tabs(
    ["Confusion Matrix", "Errors vs Threshold", "ROC Curve", "Coefficients & Odds Ratios",
     "Train vs Test Metrics"])

# ---------------------------------------------------------------- confusion matrix
with tab_cm:
    cm = confusion_matrix(y_test, (p_test >= threshold).astype(int))
    labels = ["No Default (0)", "Default (1)"]
    text = [[f"{cm[i, j]:,}<br>({cm[i, j] / cm.sum():.1%})" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=cm, x=labels, y=labels, text=text, texttemplate="%{text}",
        textfont=dict(size=16), colorscale=SEQ_SCALE, showscale=False))
    fig.update_layout(title=f"Test set confusion matrix (threshold = {threshold:.2f})",
                      xaxis_title="Predicted", yaxis_title="Actual",
                      yaxis_autorange="reversed", height=450,
                      xaxis_showgrid=False, yaxis_showgrid=False)
    st.plotly_chart(fig, width="stretch", theme=None)

    tn, fp, fn, tp = cm.ravel()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("True negatives", f"{tn:,}")
    c2.metric("False positives (false alarms)", f"{fp:,}")
    c3.metric("False negatives (missed defaults)", f"{fn:,}")
    c4.metric("True positives", f"{tp:,}")

# ---------------------------------------------------------------- errors vs threshold
with tab_err:
    ts = np.round(np.arange(0.05, 0.96, 0.01), 2)
    fps = [int(((p_test >= t) & (y_test == 0)).sum()) for t in ts]
    fns = [int(((p_test < t) & (y_test == 1)).sum()) for t in ts]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=fps, mode="lines", name="False positives (false alarms)",
                             line=dict(color=COLORS["No Default"], width=2)))
    fig.add_trace(go.Scatter(x=ts, y=fns, mode="lines", name="False negatives (missed defaults)",
                             line=dict(color=COLORS["Default"], width=2)))
    fig.add_vline(x=threshold, line_dash="dot", line_color=REF_LINE,
                  annotation_text=f"current = {threshold:.2f}", annotation_position="top right")
    fig.update_layout(title="Test-set errors vs classification threshold",
                      xaxis_title="Threshold", yaxis_title="Number of borrowers",
                      hovermode="x unified", height=450)
    st.plotly_chart(fig, width="stretch", theme=None)

# ---------------------------------------------------------------- ROC
with tab_roc:
    fpr, tpr, roc_t = roc_curve(y_test, p_test)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC = {test_m['AUC']:.3f})",
                             line=dict(color=COLORS["No Default"], width=2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess (AUC = 0.5)",
                             line=dict(color=REF_LINE, dash="dash")))
    # mark where the current threshold sits on the curve
    cm_t = confusion_matrix(y_test, (p_test >= threshold).astype(int))
    pt_fpr = cm_t[0, 1] / cm_t[0].sum()
    pt_tpr = cm_t[1, 1] / cm_t[1].sum()
    fig.add_trace(go.Scatter(x=[pt_fpr], y=[pt_tpr], mode="markers",
                             name=f"Threshold {threshold:.2f}",
                             marker=dict(size=12, color=COLORS["Default"],
                                         line=dict(color=BG, width=2))))
    fig.update_layout(title="ROC curve (test set)", height=500,
                      xaxis_title="False positive rate", yaxis_title="True positive rate (recall)",
                      xaxis_range=[0, 1], yaxis_range=[0, 1.02])
    st.plotly_chart(fig, width="stretch", theme=None)

# ---------------------------------------------------------------- coefficients
with tab_coef:
    coefs = res["coefs"].sort_values("Coefficient", key=abs, ascending=False)

    if reg == "Lasso (L1)":
        kept = (coefs["Coefficient"] != 0).sum()
        st.info(f"Lasso kept **{kept}** of {len(coefs)} terms. "
                f"Dropped (coefficient = 0): {', '.join(coefs.loc[coefs['Coefficient'] == 0, 'Feature']) or 'none'}")

    plot = coefs.sort_values("Coefficient")
    fig = px.bar(plot, x="Coefficient", y="Feature", orientation="h",
                 hover_data={"Odds Ratio": ":.3f", "Coefficient": ":.4f"},
                 color=np.where(plot["Coefficient"] >= 0, "Raises default odds", "Lowers default odds"),
                 color_discrete_map={"Raises default odds": COLORS["Default"],
                                     "Lowers default odds": COLORS["No Default"]},
                 title="Coefficients (log-odds); hover a bar for its odds ratio")
    fig.update_layout(height=max(400, 24 * len(plot)), yaxis_title="", legend_title="")
    st.plotly_chart(fig, width="stretch", theme=None)

    st.dataframe(coefs.style.format({"Coefficient": "{:.4f}", "Odds Ratio": "{:.4f}"}),
                 hide_index=True, width="stretch")
    st.caption(f"Intercept: {res['intercept']:.4f}. Numeric features are standardized, so a numeric "
               "odds ratio is the change in default odds for a 1-SD increase. A categorical odds "
               "ratio compares that category with the dropped baseline category.")

# ---------------------------------------------------------------- train vs test
with tab_metrics:
    table = pd.DataFrame([train_m, test_m], index=["Train", "Test"]).round(4)
    st.dataframe(table, width="stretch")
    st.caption(f"Train/test split is stratified: default rate is "
               f"{res['y_train'].mean():.2%} in train and {y_test.mean():.2%} in test.")
