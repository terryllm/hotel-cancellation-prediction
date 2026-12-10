"""Loading, cleaning, de-duplication, feature building and temporal splitting."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config as C

MONTH_NUM = {m: i + 1 for i, m in enumerate(C.MONTHS)}


def load_raw(path=C.DATA_PATH) -> pd.DataFrame:
    """Raw Kaggle file: 119,390 rows x 32 columns."""
    return pd.read_csv(path)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop impossible rows. 119,390 -> 119,210 (0 guests) -> 119,208 (ADR < 0 or > 1,000).

    One row = one booked ROOM. Used for every business (per-room) number.
    """
    df = raw.copy()
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    df = df[guests > 0]
    df = df[(df["adr"] >= 0) & (df["adr"] <= 1000)]
    df = add_dates(df)
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["room_value"] = df["adr"] * df["total_nights"]
    return df


def add_dates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["arrival_month"] = df["arrival_date_month"].map(MONTH_NUM)
    df["arrival_date"] = pd.to_datetime(dict(
        year=df["arrival_date_year"], month=df["arrival_month"], day=df["arrival_date_day_of_month"]))
    return df


def dedupe(rooms: pd.DataFrame) -> pd.DataFrame:
    """Collapse identical rows (travel-agency room blocks) into one DECISION.

    119,208 rooms -> 87,228 unique bookings. `block_size` keeps how many identical
    rooms each decision stood for, so the model still knows it was a block.
    """
    raw_cols = [c for c in rooms.columns if c not in ("arrival_month", "arrival_date",
                                                     "total_nights", "room_value")]
    key = pd.util.hash_pandas_object(rooms[raw_cols], index=False)
    sizes = key.map(key.value_counts())
    out = rooms.assign(block_size=sizes.values)
    out = out[~key.duplicated().values].copy()
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """27 booking-time features: 18 as recorded, 5 cleaned, 4 engineered."""
    X = pd.DataFrame(index=df.index)
    for c in ["hotel", "market_segment", "distribution_channel", "reserved_room_type",
              "deposit_type", "customer_type"]:
        X[c] = df[c].astype(str)
    # cleaned
    X["meal"] = df["meal"].replace("Undefined", "SC").astype(str)
    X["country"] = df["country"].fillna("unknown").astype(str)
    X["agent"] = df["agent"].fillna(-1).astype(int).astype(str).replace("-1", "none")
    X["has_company"] = df["company"].notna().astype(int)
    X["arrival_month"] = df["arrival_month"]
    # recorded as-is
    for c in ["lead_time", "arrival_date_week_number", "arrival_date_day_of_month",
              "stays_in_weekend_nights", "stays_in_week_nights", "adults", "is_repeated_guest",
              "previous_cancellations", "previous_bookings_not_canceled",
              "days_in_waiting_list", "adr", "total_of_special_requests"]:
        X[c] = df[c]
    # engineered
    X["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    X["kids"] = df["children"].fillna(0) + df["babies"]
    X["arrival_weekday"] = df["arrival_date"].dt.weekday
    X["block_size"] = df["block_size"] if "block_size" in df else 1
    return X[C.FEATURES]


class TopN(BaseEstimator, TransformerMixin):
    """Keep the N most frequent agents / countries seen in training; map the rest to 'other'.

    Used in front of the scikit-learn rivals (one-hot / ordinal encoders). CatBoost gets the
    raw 333 agents and 177 countries and handles them natively with ordered target statistics.
    """

    def __init__(self, cols=("agent", "country"), n=C.TOP_N_CATEGORIES):
        self.cols, self.n = cols, n

    def fit(self, X, y=None):
        self.keep_ = {c: set(X[c].value_counts().index[: self.n]) for c in self.cols}
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.cols:
            X[c] = X[c].where(X[c].isin(self.keep_[c]), "other")
        return X


def temporal_split(df: pd.DataFrame):
    """Train: arrivals Jul 2015-Sep 2016 | Validate: Oct-Dec 2016 | Test: Jan-Aug 2017."""
    tr = df[df["arrival_date"] <= C.TRAIN_END]
    va = df[(df["arrival_date"] > C.TRAIN_END) & (df["arrival_date"] <= C.VAL_END)]
    te = df[df["arrival_date"] > C.VAL_END]
    return tr, va, te


def load_all():
    """Convenience: (rooms, bookings, splits) ready for modelling."""
    rooms = clean(load_raw())
    bookings = dedupe(rooms)
    return rooms, bookings, temporal_split(bookings)


