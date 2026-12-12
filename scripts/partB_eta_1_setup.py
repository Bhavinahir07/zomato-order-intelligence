import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error

from src.features import (
    CATEGORICAL,
    NUMERIC,
    TARGET,
    get_freq_counts,
    load_train_test,
    make_pipeline,
)
from src.report import write_from_marker

PATH = "reports/partB_eta_model.md"
MARKER = "<!-- ETA SETUP -->"

train, test = load_train_test()
freq_counts = get_freq_counts(train)
X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

baseline_value = y_train.mean()
baseline_pred = np.full(len(test), baseline_value)
baseline_rmse = root_mean_squared_error(test[TARGET], baseline_pred)
target_rmse = 0.7 * baseline_rmse
print("Baseline value (train mean):", round(baseline_value, 3))
print("Baseline test RMSE:", round(baseline_rmse, 3))
print("Success criterion: test RMSE at most", round(target_rmse, 3))

pipe = make_pipeline(LinearRegression(), freq_counts, linear=True)
pipe.fit(X_train, y_train)
X = pipe[:-1].transform(X_train)
if hasattr(X, "toarray"):
    X = X.toarray()
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
print("Design matrix columns including intercept:", X.shape[1] + 1, "| rank:", rank)
assert rank == X.shape[1] + 1, "the linear design matrix is not full rank"

used = set(NUMERIC + CATEGORICAL)
orders_columns = list(pd.read_csv("data/orders.csv", nrows=0).columns)
register_columns = [c for c in orders_columns if c not in used] + ["rider_load"]

reasons = {
    "order_id": "row identifier only; carries no generalizable signal for delivery time",
    "customer_id": "identifier only; customer-level attributes are not used for ETA prediction here",
    "restaurant_id": "used to join restaurant features and compute training frequency rather than kept as a raw ID",
    "order_ts": "raw timestamp string; converted into hour, cyclical hour features, and peak-hour indicator",
    "delivery_time_min": "target variable (ETA); excluded from inputs to prevent target leakage",
    "cancelled": "outcome of the order, known only after the order ends rather than at estimate time",
    "refund_issued": "recorded after order completion/outcome; excluded due to post-outcome leakage",
    "prep_time_min": "excluded because actual order kitchen time is only known after the kitchen finishes, not when the estimate is shown; avg_prep_min is used instead",
    "rider_load": "kept because dispatch knows active rider load before the estimate is shown and it directly impacts delivery time",
}
missing_reasons = [c for c in register_columns if not reasons.get(c, "").strip()]
if missing_reasons:
    print("Reason still empty for:", missing_reasons)

register = pd.DataFrame(
    [
        {
            "column": c,
            "used as feature": "yes" if c in used else "no",
            "reason": reasons.get(c, ""),
        }
        for c in register_columns
    ]
)

framing = pd.DataFrame(
    {
        "item": [
            "target",
            "problem type",
            "success metric",
            "baseline",
            "baseline RMSE on the test set",
            "success criterion",
        ],
        "value": [
            TARGET,
            "regression",
            "RMSE, in minutes",
            f"predict the training-set mean ({baseline_value:.2f} minutes) for every order",
            f"{baseline_rmse:.3f} minutes",
            f"final test RMSE of at most {target_rmse:.3f} minutes (at least 30 percent below the baseline)",
        ],
    }
)

features = pd.DataFrame(
    {
        "feature": [
            "hour, is_peak",
            "hour_sin, hour_cos",
            "restaurant_freq",
            "dist_x_rain",
            "distance_band",
            "restaurant columns",
        ],
        "built from": [
            "order time; peak means 19:00 to 21:59",
            "hour on a 24-hour circle",
            "number of training orders of the restaurant",
            "distance_km times a rain-or-heavy-rain flag (interaction)",
            "distance_km cut at 3 km and 6 km: short, medium, long",
            "rating, avg_prep_min, price_tier and cuisine joined from restaurants.csv",
        ],
    }
)

note_framing = (
    f"Framing ETA as a regression task in minutes means RMSE measures how far off a typical delivery estimate is "
    f"from actual delivery time, against a constant-mean baseline of {baseline_value:.3f} min (test RMSE {baseline_rmse:.3f} min) "
    f"and a target cap of {target_rmse:.3f} min (at least 30% below baseline); the test set is held out and evaluated only once at the end."
)

sections = [
    "# Part B, Stage 1 - Delivery-time (ETA) regression model",
    "## Task 1: problem framing\n\n" + framing.to_markdown(index=False) + "\n\n" + note_framing,
    "## Task 2: features, pipeline and leakage register\n\n"
    "The first step of every saved pipeline is build_features, wrapped as "
    "FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts}). "
    "The restaurant counts are computed once from the training set and use no target, "
    "so computing them on the whole training set is acceptable. Imputation, scaling and "
    "one-hot encoding are fitted on training data only. The linear models use "
    "OneHotEncoder(drop='first', handle_unknown='ignore'); tree models keep the full encoding.\n\n"
    + features.to_markdown(index=False)
    + f"\n\nFull-rank check for the linear design matrix: {X.shape[1] + 1} columns including the intercept, "
    f"matrix rank {rank}.\n\n### Leakage register\n\n"
    + register.to_markdown(index=False),
]
write_from_marker(MARKER, sections, PATH)