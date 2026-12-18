import calendar
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from Src.data.cleaning import clean_bookings, load_raw

PROJECT_DIR = Path(__file__).resolve().parent

# The selected (best) model of each task, chosen by the team's rules:
# regression = lowest CV RMSE, classification = highest CV F1, clustering = size rule + lowest Davies-Bouldin
MODEL_FILES = {
    "price": PROJECT_DIR / "artifacts" / "regression" / "xgboost_regressor.joblib",
    "cancel": PROJECT_DIR / "artifacts" / "classification" / "gradient_boosting_classifier.joblib",
    "segment_prep": PROJECT_DIR / "artifacts" / "clustering" / "kmeans_preprocessor.joblib",
    "segment_model": PROJECT_DIR / "artifacts" / "clustering" / "kmeans_model.joblib",
}
MODEL_NAMES = {"price": "XGBoost", "cancel": "Gradient Boosting (HistGradientBoosting)", "segment": "K-Means"}

RESULT_FILES = {
    "price": PROJECT_DIR / "outputs" / "regression" / "xgboost" / "xgb_test_results.csv",
    "cancel": PROJECT_DIR / "outputs" / "classification" / "gradient_boosting" / "gb_test_results.csv",
}

# The final model folders whose result tables are shown in the app
RESULT_FOLDERS = ["regression/xgboost", "regression/lightgbm", "regression/ridge",
                  "classification/gradient_boosting", "classification/random_forest", "classification/mlp",
                  "clustering"]

RESULT_NAMES = {"xgb": "XGBoost", "lgbm": "LightGBM", "ridge": "Ridge", "gb": "Gradient Boosting",
                "rf": "Random Forest", "mlp": "MLP", "kmeans": "K-Means", "agglomerative": "Agglomerative",
                "gmm": "GMM", "dbscan": "DBSCAN"}

MONTHS = list(calendar.month_name)[1:]

OUTPUT_DIR = PROJECT_DIR / "outputs"
KMEANS_PROFILE_FILE = OUTPUT_DIR / "clustering" / "kmeans_cluster_profiles.csv"


# the hotel data, cleaned with the team's shared rules (Src/data/cleaning.py, the same as every model)
@st.cache_data
def load_data():
    raw = load_raw()
    return raw, clean_bookings(raw)


# Names of the K-Means segments, read from the saved cluster profile table
# (the cluster numbers can change when the model is retrained, the profiles do not)
@st.cache_data
def load_segments():
    profile = pd.read_csv(KMEANS_PROFILE_FILE, index_col="cluster")
    complimentary = profile["avg_adr"].idxmin()
    others = profile.drop(index=complimentary)
    early = others["avg_lead_time"].idxmax()
    segments = {}
    for number, info in profile.iterrows():
        if number == complimentary:
            name = "Complimentary stays"
            text = (f"Free or special-rate rooms (average price {info['avg_adr']:.0f} per night), "
                    f"mostly the {info['top_MarketSegment']} market segment.")
        elif number == early:
            name = "Early-planned longer stays"
            text = (f"Books about {info['avg_lead_time']:.0f} days ahead for about {info['avg_nights']:.1f} nights, "
                    f"mostly {info['avg_adults']:.0f} adults through {info['top_MarketSegment']}.")
        else:
            name = "Last-minute short stays"
            text = (f"Books about {info['avg_lead_time']:.0f} days ahead for about {info['avg_nights']:.1f} nights, "
                    f"often 1-2 adults.")
        text += f" {info['bookings_%']:.1f}% of the bookings, about {info['cancel_rate']:.0%} cancel."
        segments[int(number)] = {"name": name, "text": text}
    return dict(sorted(segments.items()))


# every saved result table (or figure) of the final models whose file name ends with `ending`, with a readable title
def find_results(ending):
    found = []
    paths = [path for folder in RESULT_FOLDERS for path in sorted((OUTPUT_DIR / folder).glob(f"*{ending}"))]
    for path in paths:
        task = path.relative_to(OUTPUT_DIR).parts[0].capitalize()
        prefix = path.name.replace(ending, "").strip("_")
        found.append((f"{task}: {RESULT_NAMES.get(prefix, prefix)}", path))
    return found

# we load every saved model
@st.cache_resource
def load_models():
    missing = [str(path) for path in MODEL_FILES.values() if not path.exists()]
    if missing:
        st.error("These model files are missing. Create them first with python main.py train / cluster "
                 "(see the README):\n\n" + "\n".join(missing))
        st.stop()
    return {name: joblib.load(path) for name, path in MODEL_FILES.items()}

# The saved test-set scores of a model or None if the table was not saved
def test_results(name):
    path = RESULT_FILES[name]
    return pd.read_csv(path).iloc[0].to_dict() if path.exists() else None

#   None first, then numeric IDs in number order, then text in alphabetical order
def _sort_options(values):
    return sorted(values, key=lambda v: (v != "None", not v.isdigit(), int(v) if v.isdigit() else 0, v))

# The values seen in the cleaned training data, used as the choices in the dropdowns
def category_options(models):
    _, df = load_data()
    columns = ["ReservedRoomType", "Meal", "MarketSegment", "DistributionChannel", "CustomerType",
               "DepositType", "Agent", "Country", "Company"]
    return {column: _sort_options(set(df[column].dropna().astype(str))) for column in columns}


# Draw a dropdown that starts on the default value (or on the first option if the default is missing)
def _choice(label, options, default, container):
    if default in options:
        start = options.index(default)
    else:
        start = 0
    return container.selectbox(label, options, index=start)


# The booking form in the sidebar; returns the booking as a dictionary of raw values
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


# Week number counted like the dataset: weeks start on Sunday and 1 January is always in week 1
def week_number(day):
    jan_first = date(day.year, 1, 1)
    days_before = (jan_first.weekday() + 1) % 7      # days from Sunday to 1 January
    return (day.timetuple().tm_yday - 1 + days_before) // 7 + 1


# Turn the booking into one table row with the exact columns the models were trained on.
def to_model_row(booking):
    arrival = booking["arrival"]
    nights = booking["nights"]

    # Count the weekend nights like the dataset: checked on all bookings, it counts Sunday and Monday nights
    weekend_nights = 0
    for i in range(nights):
        night = arrival + timedelta(days=i)
        if night.weekday() in (6, 0):
            weekend_nights += 1

    # Start from the booking values, without "arrival" and "nights" (the models don't know these names)
    row = booking.copy()
    del row["arrival"]
    del row["nights"]

    # Add the date parts the models use
    row["ArrivalDateYear"] = arrival.year
    row["ArrivalDateMonth"] = MONTHS[arrival.month - 1]
    row["ArrivalDateWeekNumber"] = week_number(arrival)
    row["ArrivalDateDayOfMonth"] = arrival.day
    row["ArrivalWeekday"] = arrival.weekday()

    # Split the nights the way the dataset does
    row["StaysInWeekendNights"] = weekend_nights
    row["StaysInWeekNights"] = nights - weekend_nights
    row["TotalNights"] = nights

    # 1 if the booking has any children or babies, else 0
    if booking["Children"] + booking["Babies"] > 0:
        row["HasKids"] = 1
    else:
        row["HasKids"] = 0

    return pd.DataFrame([row])


# Predicted price per night (ADR); the saved model already gives Complementary bookings 0 and cuts negatives at 0
def predict_price(models, row):
    bundle = models["price"]                                  # {"model", "features", ...}
    prediction = bundle["model"].predict(row[bundle["features"]])[0]   # [0] = the prediction for our one row
    return max(0.0, float(prediction))


# Predicted probability that the booking will be canceled
def predict_cancel(models, row):
    bundle = models["cancel"]                                 # {"model", "features", "threshold", ...}
    probabilities = bundle["model"].predict_proba(row[bundle["features"]])   # [[P(not canceled), P(canceled)]]
    return float(probabilities[0, 1])                         # row 0, column 1 = P(canceled)


# The decision threshold saved with the classifier (chosen on out-of-fold training predictions)
def cancel_threshold(models):
    return float(models["cancel"]["threshold"])


# Customer segment (0, 1 or 2); K-Means needs a price, so we use the predicted one
def predict_segment(models, row, price):
    row = row.assign(ADR=price)
    features = models["segment_prep"].transform(row)   # same log / scaling / one-hot as in training
    cluster = models["segment_model"].predict(features)[0]
    return int(cluster)
