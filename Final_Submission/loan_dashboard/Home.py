"""Home page. Run with:  streamlit run Home.py"""
import streamlit as st

# from utils import page_setup, load_data
from utils import page_setup, load_data


page_setup("Loan Default Dashboard", " ",
           "Explore borrower data and compare predictive models.")

df = load_data()
c1, c2, c3 = st.columns(3)
c1.metric("Borrowers", f"{len(df):,}")
c2.metric("Default rate", f"{df['Default'].mean():.1%}")
c3.metric("Variables", df.shape[1] - 2)  # minus LoanID and helper label

st.markdown("#### Pages")
st.markdown("""
1. **Explore Data**: distributions, default rates, correlations
2. **Linear Regression**: linear, polynomial and Lasso models
3. **Logistic Regression**
4. **KNN**
5. **K-Means Clustering**
6. **Hierarchical Clustering**
""")
