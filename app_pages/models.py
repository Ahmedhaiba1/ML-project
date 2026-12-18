import pandas as pd
import streamlit as st

from app_core import MODEL_FILES, MODEL_NAMES, find_results, test_results

st.title("Model comparison")

st.subheader("Models used in this app")
st.write("The app loads these saved files; nothing is retrained when it starts.")
price, cancel = test_results("price"), test_results("cancel")
selected = pd.DataFrame([
    {"task": "Price (regression)", "model": f"{MODEL_NAMES['price']} (tuned)", "file": MODEL_FILES["price"].name,
     "test result": f"MAE {price['MAE']:.2f}, RMSE {price['RMSE']:.2f}, R² {price['R2']:.3f}" if price else "not saved"},
    {"task": "Cancellation (classification)", "model": f"{MODEL_NAMES['cancel']} (tuned)", "file": MODEL_FILES["cancel"].name,
     "test result": f"F1 {cancel['f1']:.3f}, ROC-AUC {cancel['roc_auc']:.3f}" if cancel else "not saved"},
    {"task": "Customer segment (clustering)", "model": "K-Means (k = 3)", "file": MODEL_FILES["segment_model"].name,
     "test result": "no test set (unsupervised)"},
])
st.dataframe(selected, hide_index=True)
st.caption("Selection rules: regression = lowest cross-validated RMSE, classification = highest cross-validated F1, "
           "clustering = no cluster under 1% or over 90%, then the lowest Davies-Bouldin.")

st.subheader("Baseline vs tuned")
st.caption("Price and cancellation: 5-fold cross-validation on the training data. Clustering: silhouette and Davies-Bouldin.")
tables = find_results("baseline_vs_tuned.csv")
if not tables:
    st.info("No comparison tables found in the outputs folder yet.")
for title, path in tables:
    st.markdown(f"**{title}**")
    table = pd.read_csv(path)
    st.dataframe(table.rename(columns={"Unnamed: 0": "model"}), hide_index=True)   # the first column holds the model names

st.subheader("Final test results (each model tested once)")
for title, path in find_results("test_results.csv"):
    st.markdown(f"**{title}**")
    st.dataframe(pd.read_csv(path), hide_index=True)
