"""Shared helpers used by every page: data loading, cleaning, and styling."""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from sklearn.model_selection import train_test_split


# Build the path from this file's location, so it works no matter which folder
# `streamlit run` is started from (Streamlit Cloud runs from the repo root)
DATA_PATH = Path(__file__).parent / "data" / "Loan_default.csv"
TARGET = "Default"

# Colors used everywhere for the two outcome groups
NO_DEFAULT_COLOR = "#257de0"   # blue
DEFAULT_COLOR = "#f47230"      # orange
COLORS = {"No Default": NO_DEFAULT_COLOR, "Default": DEFAULT_COLOR}


# ------------------------------------------------------------------ data
def clean_data(df):
    """All cleaning / feature engineering lives here."""
    df_clean = df.copy()

    df_clean = df_clean.rename(columns={
        "DTIRatio": "DebtToIncomeRatio"
    })
    # Compare the loan amount with the borrower's annual income
    df_clean["LoanToIncomeRatio"] = (
        df_clean["LoanAmount"] / df_clean["Income"]
    )
    return df_clean


@st.cache_data  # load + clean the CSV once, then reuse it on every page
def load_data():
    df = pd.read_csv(DATA_PATH)
    df_clean = clean_data(df)
    # Text label version of the target, handy for plot colors/legends
    df_clean["Outcome"] = df_clean[TARGET].map({0: "No Default", 1: "Default"})
    return df_clean


def numeric_columns(df):
    """Numeric columns, excluding the 0/1 target."""
    return [c for c in df.select_dtypes("number").columns if c != TARGET]


def categorical_columns(df):
    """Text columns, excluding the ID and our helper label."""
    return [c for c in df.select_dtypes(exclude="number").columns
            if c not in ("LoanID", "Outcome")]

# load only sample data for purposes of dashboard
@st.cache_data
def load_sample(n_rows=2000):
    df = load_data()

    if n_rows >= len(df):
        return df

    sample, _ = train_test_split(
        df,
        train_size=n_rows,
        stratify=df["Default"],
        random_state=42
    )

    return sample


# ------------------------------------------------------------------ styling
# Dark theme colors (the blue/orange series colors above stay the same)
BG = "#0e1117"        # page background
CARD = "#161b26"      # cards / panels
BORDER = "#2a3242"
TEXT = "#e6e9ef"
MUTED = "#9aa4b2"
GRID = "rgba(255,255,255,0.07)"
REF_LINE = "#8b95a5"  # dotted reference lines

# Confusion matrices: dark -> blue (light text stays readable on every cell)
SEQ_SCALE = [[0, "#1c2533"], [1, "#257de0"]]
# Correlations: blue (negative) -> dark gray (0) -> orange (positive)
DIV_SCALE = [[0, "#257de0"], [0.5, "#2a3242"], [1, "#f47230"]]

pio.templates["loan"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=TEXT),
    title=dict(font=dict(size=16, color=TEXT)),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    colorway=["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"],
    xaxis=dict(showgrid=False, linecolor=BORDER, ticks="outside", tickcolor=BORDER,
               zeroline=False, color=MUTED, title_font_color=TEXT),
    yaxis=dict(gridcolor=GRID, zeroline=False, linecolor=BORDER, color=MUTED,
               title_font_color=TEXT),
    legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, title_text="",
                font=dict(color=TEXT)),
    margin=dict(l=10, r=10, t=90, b=10),
    hoverlabel=dict(bgcolor=CARD, bordercolor=BORDER, font=dict(color=TEXT, size=13)),
    barcornerradius=4,
    bargap=0.25,
))
pio.templates.default = "plotly_dark+loan"

CSS = f"""
<style>
.block-container {{padding-top: 2rem; max-width: 1300px;}}
h1 {{font-weight: 700; letter-spacing: -0.5px; color: #ffffff;}}
h2, h3, h4, h5 {{color: {TEXT};}}
[data-testid="stCaptionContainer"] {{color: {MUTED};}}
/* sidebar */
[data-testid="stSidebar"] {{background: {CARD}; border-right: 1px solid {BORDER};}}
/* metric cards with a blue accent bar */
[data-testid="stMetric"] {{
    background: {CARD};
    border: 1px solid {BORDER};
    border-left: 3px solid #257de0;
    border-radius: 12px;
    padding: 14px 18px;
    box-shadow: 0 4px 14px rgba(0,0,0,0.25);
}}
[data-testid="stMetricLabel"] p {{color: {MUTED};}}
[data-testid="stMetricValue"] {{color: #ffffff;}}
/* tables */
[data-testid="stDataFrame"] {{border: 1px solid {BORDER}; border-radius: 10px;}}
/* selected tab */
.stTabs [aria-selected="true"] p {{color: #5aa2f0; font-weight: 600;}}
</style>
"""


def page_setup(title, icon, subtitle=None):
    """Call at the top of every page."""
    st.set_page_config(page_title=title, page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title(f"{icon} {title}")
    if subtitle:
        st.caption(subtitle)
