import pandas as pd
import streamlit as st

from app_core import find_results

st.title("Tuning results")
st.write("Every setting combination tried by the hyperparameter search. Supervised models: scored with 5-fold "
         "cross-validation on the training data only (the test set was never used to choose settings). "
         "Clustering: scored with silhouette and Davies-Bouldin, never with IsCanceled.")

tables = find_results("tuning_results.csv")
if not tables:
    st.info("No tuning tables found in the outputs folder yet.")

for title, path in tables:
    with st.expander(title, expanded=False):
        st.dataframe(pd.read_csv(path), hide_index=True)
