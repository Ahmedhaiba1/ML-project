import streamlit as st

from app_core import MODEL_NAMES, load_models, predict_price, test_results, to_model_row

models = load_models()
booking = st.session_state["booking"]
row = to_model_row(booking)

st.title("Price prediction")
price = predict_price(models, row)
st.metric("Predicted average daily rate (ADR)", f"{price:,.2f} per night")
st.write(f"Estimated total for {booking['nights']} night(s): **{price * booking['nights']:,.2f}**")

scores = test_results("price")
if scores:
    st.caption(f"Model: tuned {MODEL_NAMES['price']}. On unseen test bookings: average error "
               f"{scores['MAE']:.2f} per night, RMSE {scores['RMSE']:.2f}, R² {scores['R2']:.3f}.")
