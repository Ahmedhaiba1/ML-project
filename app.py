import streamlit as st

from app_core import booking_sidebar, category_options, load_models

st.set_page_config(page_title="City Hotel booking predictor", page_icon="🏨", layout="wide")

models = load_models()
st.session_state["booking"] = booking_sidebar(category_options(models))

pages = {
    "Start": [
        st.Page("app_pages/home.py", title="Home", default=True),
        st.Page("app_pages/overview.py", title="Dataset overview"),
    ],
    "Predict a booking (real time)": [
        st.Page("app_pages/price.py", title="Price prediction"),
        st.Page("app_pages/cancellation.py", title="Cancellation risk"),
        st.Page("app_pages/segment.py", title="Customer segment"),
    ],
    "Results": [
        st.Page("app_pages/clustering.py", title="Clustering analysis"),
        st.Page("app_pages/models.py", title="Model comparison"),
        st.Page("app_pages/tuning.py", title="Tuning results"),
    ],
}
st.navigation(pages).run()
