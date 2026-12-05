import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CHECK_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_FILL = ["distance_km", "prep_time_min", "rider_load"]


def count_missing(df):
    return int(df[CHECK_COLS].isna().sum().sum())


def add_log(log, step, df):
    log.append({"step": step, "rows": len(df), "missing_cells": count_missing(df)})


def clean_orders(df, log=None):
    if log is None:
        log = []
    df = df.copy()
    add_log(log, "0. raw file", df)

    # Cleaning step 1: remove exact duplicate rows
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    add_log(log, "1. remove duplicates", df)

    # Cleaning step 2: standardise strings
    df["city"] = df["city"].str.strip().str.title()
    df["city"] = df["city"].replace("Bangalore", "Bengaluru")
    df["weather"] = df["weather"].str.strip().replace("NA", np.nan)
    add_log(log, "2. standardise strings", df)

    # Cleaning step 3: correct types
    cleaned = (
        df["order_value_inr"].astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["order_value_inr"] = pd.to_numeric(cleaned).astype(float)

    is_day_first = df["order_ts"].str.contains("/", regex=False)
    year_first = pd.to_datetime(df.loc[~is_day_first, "order_ts"], format="%Y-%m-%d %H:%M")
    day_first = pd.to_datetime(df.loc[is_day_first, "order_ts"], format="%d/%m/%Y %H:%M")
    df["order_ts"] = pd.concat([year_first, day_first]).sort_index()
    add_log(log, "3. correct types", df)

    # Cleaning step 4: remove impossible values
    keep = (df["items"] >= 1) & ~(df["distance_km"] < 0)
    df = df[keep].reset_index(drop=True)
    add_log(log, "4. remove impossible values", df)

    return df

def check_cleaned(df):
    assert not df.duplicated().any(), "duplicate rows remain"

    expected_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
    assert set(df["city"].unique()) == expected_cities, "city values are wrong"

    assert (df["items"] >= 1).all(), "an order has fewer than 1 item"
    assert (df["distance_km"].dropna() > 0).all(), "a distance is zero or negative"

    assert df["order_ts"].notna().all(), "some dates were not parsed"
    assert df["order_ts"].min() >= pd.Timestamp("2026-01-01 00:00"), "a date is too early"
    assert df["order_ts"].max() <= pd.Timestamp("2026-04-30 23:59"), "a date is too late"

    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order value is not numeric"

    print("All cleaning checks passed")


def log_to_markdown(log):
    lines = ["| Step | Rows | Missing cells |", "|---|---|---|"]
    for row in log:
        lines.append(f"| {row['step']} | {row['rows']} | {row['missing_cells']} |")
    return "\n".join(lines)

def split_train_test(df):
    train, test = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["cancelled"]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def flag_outliers(train, test):
    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr

    train = train.copy()
    test = test.copy()
    train["is_value_outlier"] = ((train["order_value_inr"] < low) | (train["order_value_inr"] > high)).astype(int)
    test["is_value_outlier"] = ((test["order_value_inr"] < low) | (test["order_value_inr"] > high)).astype(int)
    return train, test, low, high


def impute_train_test(train, test):
    fill_values = train[NUMERIC_FILL].median().to_dict()
    fill_values["weather"] = train["weather"].mode()[0]

    train = train.copy()
    test = test.copy()
    for col, value in fill_values.items():
        train[col] = train[col].fillna(value)
        test[col] = test[col].fillna(value)

    cols = list(fill_values)
    assert train[cols].isna().sum().sum() == 0, "train still has missing values"
    assert test[cols].isna().sum().sum() == 0, "test still has missing values"
    return train, test, fill_values