import streamlit as st

from app_core import MODEL_NAMES, cancel_threshold, load_models, predict_cancel, test_results, to_model_row

models = load_models()
booking = st.session_state["booking"]
row = to_model_row(booking)

st.title("Cancellation risk")
probability = predict_cancel(models, row)
threshold = cancel_threshold(models)
st.metric("Probability that this booking will be canceled", f"{probability:.0%}")
st.progress(probability)
if probability >= threshold:
    st.error("High risk: the model predicts this booking will be canceled.")
else:
    st.success("Low risk: the model predicts this booking will not be canceled.")

scores = test_results("cancel")
if scores:
    st.caption(f"Model: tuned {MODEL_NAMES['cancel']}, decision threshold {threshold:.2f} "
               f"(chosen on out-of-fold training predictions). On unseen test bookings: "
               f"F1 {scores['f1']:.3f}, recall {scores['recall']:.3f}, precision {scores['precision']:.3f}, "
               f"ROC-AUC {scores['roc_auc']:.3f}.")
