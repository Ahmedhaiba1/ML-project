import streamlit as st

from app_core import load_models, load_segments, predict_price, predict_segment, to_model_row

models = load_models()
SEGMENTS = load_segments()
booking = st.session_state["booking"]
row = to_model_row(booking)

st.title("Customer segment")
price = predict_price(models, row)
segment = predict_segment(models, row, price)

st.metric("This booking belongs to", SEGMENTS[segment]["name"])
st.write(SEGMENTS[segment]["text"])
st.caption(f"K-Means (k = 3) uses the booking details plus its price; the price used here is the "
           f"predicted ADR of {price:,.2f} from the price model.")

st.subheader("The 3 segments found by K-Means")
for number, info in SEGMENTS.items():
    marker = "  ← this booking" if number == segment else ""
    st.markdown(f"**{info['name']}**{marker}  \n{info['text']}")
