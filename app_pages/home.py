import streamlit as st

st.title("City Hotel booking predictor")
st.write(
    "Fill in a booking in the sidebar. Every page updates instantly when you change a value, "
    "using models that were trained and saved in advance (nothing is retrained here)."
)

col1, col2, col3 = st.columns(3)
col1.subheader("Price prediction")
col1.write("Predicted average daily rate (ADR) for the booking, and how it changes across the year.")
col2.subheader("Cancellation risk")
col2.write("Probability that the booking will be canceled, and how it changes with the lead time.")
col3.subheader("Customer segment")
col3.write("Which of the 3 customer groups found by K-Means clustering the booking belongs to.")

st.subheader("Results pages")
st.write("**Dataset overview**: size, cleaning and key charts. **Clustering analysis**: how the segments were found. "
         "**Model comparison** and **Tuning results**: baseline vs tuned scores of every model, and every setting tried.")
