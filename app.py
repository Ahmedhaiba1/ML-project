import streamlit as st

from app_core import booking_sidebar, category_options, load_models

st.set_page_config(page_title="City Hotel booking predictor", page_icon="🏨", layout="wide")

# card look for the numbers and softer headings (the colours themselves are in .streamlit/config.toml)
st.markdown("""
<style>
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E2D9CB;
    border-left: 4px solid #C9973F;
    border-radius: 0.8rem;
    padding: 0.9rem 1.2rem;
    box-shadow: 0 2px 6px rgba(31, 42, 48, 0.06);
}
h1 { color: #0E4F4C; letter-spacing: -0.01em; }
h2, h3 { color: #1F3B4A; }
[data-testid="stSidebar"] h2 { color: #D8B26E; }
</style>
""", unsafe_allow_html=True)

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
