"""The price (ADR) model wrapper shared by the regression notebooks, the training script and the app."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# The 17 features chosen by the feature test (known when the booking is requested)
# Never used (outcome, or known only after the booking request): IsCanceled, ReservationStatus,
# ReservationStatusDate, AssignedRoomType, BookingChanges, DaysInWaitingList,
# RequiredCarParkingSpaces, TotalOfSpecialRequests
# Removed by the feature test: Country, Babies, IsRepeatedGuest, PreviousCancellations, PreviousBookingsNotCanceled
NUMBER_COLUMNS = ["LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
                  "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children"]
CATEGORY_COLUMNS = ["ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
                    "ReservedRoomType", "DepositType", "Agent", "Company", "CustomerType"]
FEATURES = NUMBER_COLUMNS + CATEGORY_COLUMNS
TARGET = "ADR"


class PriceModel(BaseEstimator, RegressorMixin):
    """Preprocessing + regressor, then the complimentary rule (option B).

    model   : the regressor (XGBoost, LightGBM, Ridge, ...)
    columns : the columns to use (the 17 features unless another list is given)
    scale   : False -> numbers as they are and categories as number codes (tree models)
              True  -> numbers scaled and categories one-hot (linear models such as Ridge)
    After predicting, Complementary bookings get price 0 and negative prices become 0.
    """

    def __init__(self, model, columns=None, scale=False):
        self.model = model
        self.columns = columns
        self.scale = scale

    def fit(self, X, y):
        columns = self.columns or FEATURES
        numbers = [c for c in columns if pd.api.types.is_numeric_dtype(X[c])]
        categories = [c for c in columns if c not in numbers]
        if self.scale:
            prep = ColumnTransformer([
                ("num", StandardScaler(), numbers),
                ("cat", OneHotEncoder(handle_unknown="ignore"), categories),
            ])
        else:
            prep = ColumnTransformer([
                ("num", "passthrough", numbers),
                ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categories),
            ])
        self.pipeline_ = Pipeline([("prep", prep), ("model", self.model)])
        self.pipeline_.fit(X, y)
        return self

    def predict(self, X):
        prices = self.pipeline_.predict(X)
        prices = np.where(X["MarketSegment"] == "Complementary", 0, prices)
        return np.clip(prices, 0, None)
