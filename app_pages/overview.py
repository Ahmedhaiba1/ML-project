import pandas as pd
import streamlit as st

from app_core import MONTHS, load_data

raw, df = load_data()

st.title("Dataset overview")
st.write("City Hotel (H2) bookings, July 2015 to August 2017, cleaned with the team's shared rules.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Bookings in the file", f"{len(raw):,}")
col2.metric("After cleaning", f"{len(df):,}")
col3.metric("Canceled", f"{df['IsCanceled'].mean():.1%}")
col4.metric("Average price per night", f"{df['ADR'].mean():.2f}")

st.caption("Cleaning: exact duplicates removed; bookings with 0 nights, 0 adults, a price below 0 or above 500, "
           "or more than 4 babies removed.")

st.subheader("Bookings and average price by arrival month")
by_month = df.groupby("ArrivalDateMonth").agg(bookings=("ADR", "size"), average_price=("ADR", "mean")).reindex(MONTHS)
by_month.index = [m[:3] for m in by_month.index]
left, right = st.columns(2)
left.bar_chart(by_month, y="bookings", sort=False)
right.bar_chart(by_month, y="average_price", sort=False)

st.subheader("Cancellation rate by market segment")
cancel_rate = df.groupby("MarketSegment")["IsCanceled"].mean().sort_values(ascending=False)
st.bar_chart(cancel_rate.rename("cancel rate"))

with st.expander("Show the first 20 cleaned bookings"):
    st.dataframe(df.head(20))
