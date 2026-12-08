import calendar
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_FILES = {
    "price": PROJECT_DIR / "artifacts" / "regression" / "hgb" / "hgb_regression_pipeline.joblib",
    "cancel": PROJECT_DIR / "artifacts" / "classification" / "hgb" / "hgb_classification_pipeline.joblib",
    "segment_prep": PROJECT_DIR / "artifacts" / "clustering" / "kmeans_preprocessor.joblib",
    "segment_model": PROJECT_DIR / "artifacts" / "clustering" / "kmeans_model.joblib",
}

RESULT_FILES = {
    "price": PROJECT_DIR / "outputs" / "regression" / "hgb" / "hgb_test_results.csv",
    "cancel": PROJECT_DIR / "outputs" / "classification" / "hgb" / "hgb_test_results.csv",
}

# Names and typical values of the 3 K-Means segments (from the K-Means cluster profile table)
SEGMENTS = {
    0: {"name": "Last-minute short stays",
        "text": "Books about 3 weeks ahead, about 2 nights, 1-2 adults. Often business-like trips. Cancels less often (about 18%)."},
    1: {"name": "Early-planned leisure stays",
        "text": "Books about 3.5 months ahead, about 4 nights, 2 adults. Mostly online travel agencies. Cancels about twice as often (about 36%)."},
    2: {"name": "Complimentary stays",
        "text": "Free or special-rate rooms (price close to 0), mostly the Complementary market segment, often booked directly."},
}

MONTHS = list(calendar.month_name)[1:]

# we load every saved model
@st.cache_resource
def load_models():
    missing = [str(path) for path in MODEL_FILES.values() if not path.exists()]
    if missing:
        st.error("These model files are missing. Run the notebooks that create them first:\n\n" + "\n".join(missing))
        st.stop()
    return {name: joblib.load(path) for name, path in MODEL_FILES.items()}

# The saved test-set scores of a model or None if the table was not saved
def test_results(name):
    path = RESULT_FILES[name]
    return pd.read_csv(path).iloc[0].to_dict() if path.exists() else None

#   None first, then numeric IDs in number order, then text in alphabetical order
def _sort_options(values):
    return sorted(values, key=lambda v: (v != "None", not v.isdigit(), int(v) if v.isdigit() else 0, v))

# The categories each model learned, used as the choices in the dropdowns
def category_options(models):
    options = {}
    for key in ("price", "cancel"):
        prep = models[key].named_steps["prep"]
        columns = prep.transformers_[1][2]
        for column, cats in zip(columns, prep.named_transformers_["cat"].categories_):
            options.setdefault(column, set()).update(str(c) for c in cats)
    return {column: _sort_options(values) for column, values in options.items()}


def _choice(label, options, default, container):
    index = options.index(default) if default in options else 0
    return container.selectbox(label, options, index=index)

    # booking form in the sidebar and return the booking as a dictionary of raw values
def booking_sidebar(options):
    sb = st.sidebar
    sb.header("Booking details")
    arrival = sb.date_input("Arrival date", value=date(2017, 8, 15),
                            min_value=date(2015, 7, 1), max_value=date(2018, 12, 31))
    nights = sb.number_input("Number of nights", min_value=1, max_value=30, value=3)
    lead_time = sb.number_input("Days booked in advance (lead time)", min_value=0, max_value=700, value=60)
    adults = sb.number_input("Adults", min_value=1, max_value=4, value=2)
    children = sb.number_input("Children", min_value=0, max_value=3, value=0)
    babies = sb.number_input("Babies", min_value=0, max_value=2, value=0)
    room = _choice("Reserved room type", options["ReservedRoomType"], "A", sb)
    meal = _choice("Meal plan", options["Meal"], "BB", sb)
    segment = _choice("Market segment", options["MarketSegment"], "Online TA", sb)
    channel = _choice("Distribution channel", options["DistributionChannel"], "TA/TO", sb)
    customer = _choice("Customer type", options["CustomerType"], "Transient", sb)
    deposit = _choice("Deposit type", options["DepositType"], "No Deposit", sb)
    agent = _choice("Travel agent ID", options["Agent"], "9", sb)

    with sb.expander("More details"):
        country = _choice("Country", options["Country"], "PRT", st)
        company = _choice("Company ID", options["Company"], "None", st)
        repeated = st.checkbox("Repeated guest")
        prev_cancel = st.number_input("Previous cancellations", min_value=0, max_value=30, value=0)
        prev_ok = st.number_input("Previous stays (not canceled)", min_value=0, max_value=80, value=0)
        waiting = st.number_input("Days on the waiting list", min_value=0, max_value=400, value=0)

    return {
        "arrival": arrival, "nights": int(nights), "LeadTime": int(lead_time),
        "Adults": int(adults), "Children": int(children), "Babies": int(babies),
        "ReservedRoomType": room, "Meal": meal, "MarketSegment": segment, "DistributionChannel": channel,
        "CustomerType": customer, "DepositType": deposit, "Agent": agent, "Country": country, "Company": company,
        "IsRepeatedGuest": int(repeated), "PreviousCancellations": int(prev_cancel),
        "PreviousBookingsNotCanceled": int(prev_ok), "DaysInWaitingList": int(waiting),
    }

  # Turn a booking into one table row with every column the models use (date parts, night split, derived features).

    # changes lets a page ask "what if" (for example a different arrival date or lead time) without touching the form.
def to_model_row(booking, **changes):
    b = {**booking, **changes}
    arrival = b["arrival"]
    stay = [arrival + timedelta(days=i) for i in range(b["nights"])]
    weekend_nights = sum(1 for night in stay if night.weekday() in (5, 6))     # Saturday or Sunday nights
    row = {
        **{k: v for k, v in b.items() if k not in ("arrival", "nights")},
        "ArrivalDateYear": arrival.year,
        "ArrivalDateMonth": MONTHS[arrival.month - 1],
        "ArrivalDateWeekNumber": arrival.isocalendar().week,
        "ArrivalDateDayOfMonth": arrival.day,
        "ArrivalWeekday": arrival.weekday(),
        "StaysInWeekendNights": weekend_nights,
        "StaysInWeekNights": b["nights"] - weekend_nights,
        "TotalNights": b["nights"],
        "HasKids": int(b["Children"] + b["Babies"] > 0),
    }
    return pd.DataFrame([row])


def predict_price(models, row):
    """Predicted price per night (ADR); a price below 0 is not possible, so it is cut at 0."""
    model = models["price"]
    return max(0.0, float(model.predict(row[list(model.feature_names_in_)])[0]))


def predict_cancel(models, row):
    """Predicted probability that the booking will be canceled."""
    model = models["cancel"]
    return float(model.predict_proba(row[list(model.feature_names_in_)])[0, 1])


def predict_segment(models, row, price):
    row = row.assign(ADR=price)
    features = models["segment_prep"].transform(row)
    return int(models["segment_model"].predict(features)[0])
