from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RESTAURANTS = pd.read_csv(ROOT / "data" / "restaurants.csv")

TARGET = "delivery_time_min"
USE_PREP_TIME = False
DISTANCE_BINS = [0, 3, 6, np.inf]
DISTANCE_LABELS = ["short", "medium", "long"]

NUMERIC = [
    "distance_km", "rider_load", "items", "order_value_inr", "promo_used",
    "hour", "is_peak", "hour_sin", "hour_cos", "restaurant_freq", "dist_x_rain",
    "rating", "avg_prep_min", "price_tier",
]
if USE_PREP_TIME:
    NUMERIC = NUMERIC + ["prep_time_min"]
CATEGORICAL = ["weather", "city", "cuisine", "payment_mode", "distance_band"]


def build_features(df, freq_counts):
    out = df.merge(RESTAURANTS, on="restaurant_id", how="left")
    ts = pd.to_datetime(out["order_ts"])
    out["hour"] = ts.dt.hour
    out["is_peak"] = ((out["hour"] >= 19) & (out["hour"] <= 21)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0)
    raining = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["dist_x_rain"] = out["distance_km"] * raining
    out["distance_band"] = pd.cut(
        out["distance_km"], bins=DISTANCE_BINS, labels=DISTANCE_LABELS
    ).astype(object)
    return out


def load_train_test():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    return train, test


def get_freq_counts(train):
    return train["restaurant_id"].value_counts().to_dict()


def make_preprocessor(linear, extra_numeric=()):
    numeric = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, NUMERIC + list(extra_numeric)), ("cat", categorical, CATEGORICAL)]
    )


def make_pipeline(model, freq_counts, linear, extra_numeric=()):
    return Pipeline(
        [
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
            ("prep", make_preprocessor(linear, extra_numeric)),
            ("model", model),
        ]
    )