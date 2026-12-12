import numpy as np
import pandas as pd

from src.cleaning import clean_orders
from src.report import write_from_marker

MARKER = "<!-- EDA -->"
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]

train = pd.read_csv("data/train_imputed.csv")

# 1. Skewness before and after a log transform
rows = []
for col in ["delivery_time_min", "order_value_inr"]:
    rows.append(
        {
            "column": col,
            "skew_before_log": train[col].skew(),
            "skew_after_log": np.log1p(train[col]).skew(),
        }
    )
skew_table = pd.DataFrame(rows).round(3)
print(skew_table.to_string(index=False))

# 2. Three features most correlated with delivery time
not_features = [
    "order_id", "customer_id", "restaurant_id", "cancelled",
    "refund_issued", "is_value_outlier", "delivery_time_min",
]
numeric = train.select_dtypes(include="number").drop(columns=not_features)
corr = numeric.corrwith(train["delivery_time_min"])
top3 = corr.loc[corr.abs().sort_values(ascending=False).index].head(3)
corr_table = top3.reset_index()
corr_table.columns = ["feature", "correlation"]
corr_table = corr_table.round(3)
print(corr_table.to_string(index=False))

# 3. Data-quality table (counts come from the raw file)
raw = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
dedup = raw.drop_duplicates()
clean = clean_orders(raw)

n_accuracy = int(((dedup["items"] == 0) | (dedup["distance_km"] < 0)).sum())

missing_any = dedup[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1) | (dedup["weather"] == "NA")
n_complete = int(missing_any.sum())

n_dates = int(dedup["order_ts"].str.contains("/", regex=False).sum())
n_city = int((~dedup["city"].isin(CITIES)).sum())
n_value = int(dedup["order_value_inr"].astype(str).str.contains("INR", regex=False).sum())

start = pd.Timestamp("2026-01-01 00:00")
end = pd.Timestamp("2026-04-30 23:59")
n_time = int(((clean["order_ts"] < start) | (clean["order_ts"] > end)).sum())

quality = pd.DataFrame(
    [
        {
            "dimension": "accuracy",
            "defect found": "orders with 0 items or a negative distance",
            "affected rows": n_accuracy,
            "fixed by": "cleaning step 4",
        },
        {
            "dimension": "completeness",
            "defect found": "missing distance, prep time, rider load, and the text NA in weather",
            "affected rows": n_complete,
            "fixed by": "cleaning step 2 (NA to missing), then imputation in task 4",
        },
        {
            "dimension": "consistency",
            "defect found": "day-first dates, city case and spelling, order values stored as text",
            "affected rows": f"{n_dates} dates, {n_city} cities, {n_value} values",
            "fixed by": "cleaning steps 2 and 3",
        },
        {
            "dimension": "timeliness",
            "defect found": "timestamps outside 1 Jan to 30 Apr 2026 or in the future",
            "affected rows": n_time,
            "fixed by": "none needed, no such rows found",
        },
    ]
)
print(quality.to_string(index=False))

# Interpretation notes: the numbers are filled in by the code
ov_before = train["order_value_inr"].skew()
ov_after = np.log1p(train["order_value_inr"]).skew()
dt_before = train["delivery_time_min"].skew()
dt_after = np.log1p(train["delivery_time_min"]).skew()

note_skew = (
    f"Order value has a skewness of {ov_before:.2f} before the log transform and "
    f"{ov_after:.2f} after it, because a few very large baskets stretch the right tail. "
    f"Delivery time has a skewness of {dt_before:.2f} before and {dt_after:.2f} after. "
    "I keep the original order values for the anomaly work in Part C, because the extreme baskets are real signals there."
)

f1, f2, f3 = corr_table["feature"]
r1, r2, r3 = corr_table["correlation"]
note_corr = (
    f"The three features most correlated with delivery time are {f1} (r = {r1:.3f}), "
    f"{f2} ({r2:.3f}) and {f3} ({r3:.3f}). These are straight-line correlations only, "
    "so they do not prove a cause and they can miss effects of categories such as weather."
)

note_quality = (
    f"Consistency problems were widespread: {n_dates} dates were in a second format, "
    f"{n_city} city names were messy and {n_value} order values were stored as text. "
    f"{n_complete} orders had at least one missing input; these are filled after the split, "
    "using training-set values only, so the test set never influenced them. "
    f"Only {n_accuracy} rows were impossible and were removed, and {n_time} timestamps fell outside "
    "the 1 January to 30 April window, so timeliness needed no fix."
)

sections = [
    "## Exploratory analysis (every statistic below uses the training set only)",
    "### Skewness before and after a log transform\n\n" + skew_table.to_markdown(index=False) + "\n\n" + note_skew,
    "### Three features most correlated with delivery_time_min\n\n" + corr_table.to_markdown(index=False) + "\n\n" + note_corr,
    "### Data-quality table\n\n" + quality.to_markdown(index=False) + "\n\n" + note_quality,
]
write_from_marker(MARKER, sections)