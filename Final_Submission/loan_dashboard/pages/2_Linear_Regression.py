import warnings
from math import comb

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from plotly.subplots import make_subplots
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

# from utils import page_setup, load_data, numeric_columns, categorical_columns, COLORS, REF_LINE
from utils import page_setup, load_sample, numeric_columns, categorical_columns, COLORS, REF_LINE

warnings.filterwarnings("ignore")  # hide Lasso convergence warnings for tiny lambdas

page_setup("Linear Regression", " ",
           "Compare linear, polynomial and Lasso models on a train/test split.")

# df = load_data()
df = load_sample()
num_cols = numeric_columns(df)
cat_cols = categorical_columns(df)
MODELS = ["Linear", "Polynomial", "Lasso (Linear)", "Lasso (Polynomial)"]

# ====================================================================== controls
with st.sidebar:
    st.header("Model settings")
    target = st.selectbox("Target (y)", num_cols + ["Default"],
                          index=num_cols.index("InterestRate"))

    # LoanToIncomeRatio is built from LoanAmount and Income, so leave it out
    # by default when predicting either one (it would leak the answer)
    leaky = {"LoanAmount", "Income", "LoanToIncomeRatio"}
    default_feats = [c for c in num_cols if c != target and
                     not (target in leaky and c in leaky)]
    num_feats = st.multiselect("Numeric features",
                               [c for c in num_cols if c != target], default_feats)
    # Default (0/1) can be used as a feature when it isn't the target; it is one-hot encoded
    cat_options = cat_cols + (["Default"] if target != "Default" else [])
    cat_feats = st.multiselect("Categorical features (one-hot encoded)", cat_options, [])

    model_type = st.radio("Model", MODELS)
    degree = 1
    if "Polynomial" in model_type:
        degree = st.slider("Polynomial degree", 2, 3, 2)
    alpha = 0.0
    if "Lasso" in model_type:
        alpha = st.number_input("Lambda (λ, called alpha in sklearn)", min_value=0.0001,
                                value=0.442, step=0.01, format="%.4f")

    st.divider()
    test_size = st.slider("Test set size", 0.1, 0.4, 0.3, 0.05)
    seed = int(st.number_input("Split seed (random_state)", value=6021, step=1,
                               help="Used for the row sample and the train/test split."))
    n_rows = st.select_slider("Rows used (random sample)",
                              options=sorted({250, 500, 750, 1000, len(df)}), value=len(df),
                              help="Smaller samples train much faster, especially for Lasso + polynomial.")
    cv_folds = st.slider("Cross-validation folds", 3, 10, 5)
    cv_seed = int(st.number_input("CV fold seed (KFold random_state)", value=123, step=1))

if not num_feats and not cat_feats:
    st.warning("Pick at least one feature in the sidebar.")
    st.stop()


# ====================================================================== modeling
def build_pipeline(model_type, degree, alpha, num_feats, cat_feats):
    """Scale numeric + one-hot categoricals -> (polynomial terms of ALL columns) -> model."""
    prep = ColumnTransformer([
        ("numeric", StandardScaler(), num_feats),
        ("categorical", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_feats),
    ], verbose_feature_names_out=False)
    steps = [("preprocessing", prep)]
    if "Polynomial" in model_type:
        steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
    steps.append(("model", Lasso(alpha=alpha) if "Lasso" in model_type else LinearRegression()))
    return Pipeline(steps)


def n_terms(num_feats, cat_feats, degree):
    """How many columns the model will see (used to block huge polynomial models)."""
    p = len(num_feats) + sum(df[c].nunique() - 1 for c in cat_feats)
    return int(comb(p + degree, degree) - 1) if degree > 1 else p


def adjusted_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


@st.cache_data(show_spinner="Training model...")
def fit(target, num_feats, cat_feats, model_type, degree, alpha, test_size, n_rows, cv_folds,
        seed, cv_seed):
    # All rows -> use the data in its original order (same as a notebook that doesn't sample)
    data = df if n_rows >= len(df) else df.sample(n=n_rows, random_state=seed)
    X = data[list(num_feats) + list(cat_feats)]
    y = data[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed)

    pipe = build_pipeline(model_type, degree, alpha, list(num_feats), list(cat_feats))

    # Cross-validation on the TRAINING set only
    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=cv_seed)
    cv_rmse = -cross_val_score(pipe, X_train, y_train, cv=cv,
                               scoring="neg_root_mean_squared_error")

    pipe.fit(X_train, y_train)
    pred_train, pred_test = pipe.predict(X_train), pipe.predict(X_test)

    names = pipe.named_steps["preprocessing"].get_feature_names_out()
    if "poly" in pipe.named_steps:
        names = pipe.named_steps["poly"].get_feature_names_out(names)
    coefs = pd.DataFrame({"Feature": names, "Coefficient": pipe.named_steps["model"].coef_})
    p = int((coefs["Coefficient"] != 0).sum())  # predictors actually used

    r2_tr, r2_te = r2_score(y_train, pred_train), r2_score(y_test, pred_test)
    metrics = pd.DataFrame({
        "Set": ["Train", "Test"],
        "R²": [r2_tr, r2_te],
        "Adjusted R²": [adjusted_r2(r2_tr, len(y_train), p), adjusted_r2(r2_te, len(y_test), p)],
        "RMSE": [np.sqrt(mean_squared_error(y_train, pred_train)),
                 np.sqrt(mean_squared_error(y_test, pred_test))],
        f"Mean CV RMSE ({cv_folds}-fold)": [cv_rmse.mean(), np.nan],
        "SD CV RMSE": [cv_rmse.std(ddof=1), np.nan],  # sample SD
    })
    return dict(
        metrics=metrics, coefs=coefs, p=p,
        intercept=pipe.named_steps["model"].intercept_,
        train=pd.DataFrame({"Fitted": pred_train, "Residual": y_train - pred_train}),
        test=pd.DataFrame({"Fitted": pred_test, "Residual": y_test - pred_test}),
    )


if n_terms(num_feats, cat_feats, degree) > 1500:
    st.warning(f"Degree {degree} with these features creates "
               f"{n_terms(num_feats, cat_feats, degree):,} terms, which is too large to fit "
               "here. Lower the degree or use fewer features.")
    st.stop()
res = fit(target, tuple(num_feats), tuple(cat_feats), model_type, degree, alpha,
          test_size, n_rows, cv_folds, seed, cv_seed)
m = res["metrics"]

# ====================================================================== headline
label = model_type + (f", degree {degree}" if degree > 1 else "") + \
        (f", λ = {alpha}" if "Lasso" in model_type else "")
st.markdown(f"#### {label}  →  predicting **{target}**")

c = st.columns(6)
c[0].metric("Train R²", f"{m.loc[0, 'R²']:.4f}")
c[1].metric("Test R²", f"{m.loc[1, 'R²']:.4f}")
c[2].metric("Test adjusted R²", f"{m.loc[1, 'Adjusted R²']:.4f}")
c[3].metric("Test RMSE", f"{m.loc[1, 'RMSE']:.4f}")
c[4].metric("Mean CV RMSE", f"{m.iloc[0, 4]:.4f}")
c[5].metric("SD CV RMSE", f"{m.iloc[0, 5]:.4f}")

tab_metrics, tab_coef, tab_resid, tab_lasso, tab_compare = st.tabs(
    ["Metrics", "Coefficients", "Residual Plots", "Lasso Variable Selection", "Compare All Models"])

# ---------------------------------------------------------------- metrics
with tab_metrics:
    shown = m.copy()
    for col in shown.columns[1:]:  # format numbers; CV columns don't apply to the test set
        shown[col] = shown[col].map(lambda v: "—" if pd.isna(v) else f"{v:.4f}")
    st.dataframe(shown, hide_index=True, width="stretch")
    st.caption(f"Cross-validation is run on the training set only. "
               f"Adjusted R² uses p = {res['p']} non-zero predictors.")

# ---------------------------------------------------------------- coefficients
with tab_coef:
    coefs = res["coefs"].copy()
    coefs["|Coefficient|"] = coefs["Coefficient"].abs()
    coefs = coefs.sort_values("|Coefficient|", ascending=False)
    top = coefs.head(30).sort_values("|Coefficient|")

    fig = px.bar(top, x="Coefficient", y="Feature", orientation="h",
                 color=np.where(top["Coefficient"] >= 0, "Positive", "Negative"),
                 color_discrete_map={"Positive": COLORS["No Default"], "Negative": COLORS["Default"]},
                 title=f"Largest coefficients (top {len(top)} of {len(coefs)})")
    fig.update_layout(height=max(350, 22 * len(top)), yaxis_title="", legend_title="")
    st.plotly_chart(fig, width="stretch", theme=None)

    st.caption(f"Intercept: {res['intercept']:.4f}. Numeric features are standardized (before any polynomial terms are made), "
               "so each coefficient is the change in the target for a 1-SD change in that feature.")
    st.dataframe(coefs[["Feature", "Coefficient"]], hide_index=True, width="stretch")

# ---------------------------------------------------------------- residuals
with tab_resid:
    fig = make_subplots(rows=2, cols=2, subplot_titles=(
        "Train: residuals vs fitted", "Test: residuals vs fitted",
        "Train: residual distribution", "Test: residual distribution"))
    for col, (name, d) in enumerate([("Train", res["train"]), ("Test", res["test"])], start=1):
        d = d.sample(n=min(3000, len(d)), random_state=1)  # keep the plot fast
        color = COLORS["No Default"] if name == "Train" else COLORS["Default"]
        fig.add_trace(go.Scatter(x=d["Fitted"], y=d["Residual"], mode="markers",
                                 marker=dict(size=5, color=color, opacity=0.4), name=name),
                      row=1, col=col)
        fig.add_hline(y=0, line_dash="dot", line_color=REF_LINE, row=1, col=col)
        fig.add_trace(go.Histogram(x=d["Residual"], nbinsx=50, marker_color=color,
                                   showlegend=False), row=2, col=col)
    fig.update_xaxes(title_text="Fitted value", row=1)
    fig.update_yaxes(title_text="Residual", row=1, col=1)
    fig.update_layout(height=700, showlegend=False, bargap=0.05)
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption("Up to 3,000 points per panel are shown.")

# ---------------------------------------------------------------- lasso
with tab_lasso:
    if "Lasso" not in model_type:
        st.info("Choose a Lasso model in the sidebar to see which variables it keeps.")
    else:
        coefs = res["coefs"]
        kept = coefs[coefs["Coefficient"] != 0]
        dropped = coefs[coefs["Coefficient"] == 0]

        c1, c2, c3 = st.columns(3)
        c1.metric("Terms kept", len(kept))
        c2.metric("Terms dropped (coef = 0)", len(dropped))
        c3.metric("λ", alpha)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### ✅ Kept")
            st.dataframe(kept.sort_values("Coefficient", key=abs, ascending=False),
                         hide_index=True, width="stretch")
        with c2:
            st.markdown("##### ❌ Dropped")
            st.dataframe(dropped[["Feature"]], hide_index=True, width="stretch")

        # For polynomial Lasso: which ORIGINAL variables appear in any kept term?
        if "Polynomial" in model_type:
            originals = list(num_feats) + list(cat_feats)
            used = [v for v in originals if kept["Feature"].str.contains(v, regex=False).any()]
            st.markdown("##### Original variables appearing in at least one kept term")
            st.write(", ".join(used) if used else "None")

# ---------------------------------------------------------------- comparison
with tab_compare:
    st.write("Fits all four models with the current settings "
             f"(polynomial degree {max(degree, 2)}, λ = {alpha if alpha else 0.01}).")
    if st.button("Run comparison"):
        rows = []
        for mt in MODELS:
            d = max(degree, 2) if "Polynomial" in mt else 1
            a = (alpha if alpha else 0.01) if "Lasso" in mt else 0.0
            r = fit(target, tuple(num_feats), tuple(cat_feats), mt, d, a,
                    test_size, n_rows, cv_folds, seed, cv_seed)
            mm = r["metrics"]
            rows.append({"Model": mt, "Terms used": r["p"],
                         "Train R²": mm.loc[0, "R²"], "Test R²": mm.loc[1, "R²"],
                         "Test adj. R²": mm.loc[1, "Adjusted R²"],
                         "Train RMSE": mm.loc[0, "RMSE"], "Test RMSE": mm.loc[1, "RMSE"],
                         "Mean CV RMSE": mm.iloc[0, 4], "SD CV RMSE": mm.iloc[0, 5]})
        comp = pd.DataFrame(rows)
        st.dataframe(comp.style.format("{:.4f}", subset=comp.columns[2:]),
                     hide_index=True, width="stretch")

        fig = px.bar(comp, x="Model", y="Mean CV RMSE", error_y="SD CV RMSE",
                     title="Mean CV RMSE (± 1 SD); lower is better",
                     color_discrete_sequence=[COLORS["No Default"]])
        st.plotly_chart(fig, width="stretch", theme=None)
