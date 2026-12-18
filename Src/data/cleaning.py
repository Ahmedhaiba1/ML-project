"""Shared data cleaning: the same rules for every model, notebook and the app (52,820 bookings at the end)."""
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_DIR / "data" / "H2.csv"
RANDOM_STATE = 42

# the text columns of H2.csv (their values carry extra spaces, e.g. "BB       ")
TEXT_COLUMNS = ["ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
                "ReservedRoomType", "AssignedRoomType", "DepositType", "Agent", "Company",
                "CustomerType", "ReservationStatus", "ReservationStatusDate"]


def load_raw(path=DATA_FILE):
    """Read the original City Hotel file (79,330 bookings, 31 columns)."""
    return pd.read_csv(path)


def clean_bookings(raw):
    """Apply the agreed cleaning rules and return the cleaned bookings."""
    df = raw.drop_duplicates().copy()                  # exact copies of the same booking

    # 4 bookings have no number of children: treated as 0 children
    df["Children"] = pd.to_numeric(df["Children"], errors="coerce").fillna(0).astype(int)

    # remove the extra spaces from every text value
    for col in TEXT_COLUMNS:
        df[col] = df[col].astype(str).str.strip()

    # NULL / missing means "no agent", "no company" or "country not recorded": kept as its own category
    df["Agent"] = df["Agent"].replace({"NULL": "None", "nan": "None"})
    df["Company"] = df["Company"].replace({"NULL": "None", "nan": "None"})
    df["Country"] = df["Country"].replace({"NULL": "Unknown", "nan": "Unknown"})

    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]

    # impossible bookings
    df = df[df["TotalNights"] > 0]                     # 0-night stay
    df = df[df["Adults"] > 0]                          # no adult in the booking
    df = df[(df["ADR"] >= 0) & (df["ADR"] <= 500)]     # negative or extreme price (ADR = 0 is kept)
    df = df[df["Babies"] <= 4]                         # more than 4 babies = typing error

    return df.reset_index(drop=True)


def load_clean():
    """Raw file -> cleaned bookings."""
    return clean_bookings(load_raw())
