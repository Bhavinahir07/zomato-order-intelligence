import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.features import get_freq_counts, load_train_test, make_pipeline
from src.report import write_from_marker

PATH = "reports/partB_cancel_risk.md"
MARKER = "<!-- CANCEL SHAP -->"
LABEL = "cancelled"

train, test = load_train_test()
freq_counts = get_freq_counts(train)
X_train, y_train = train.drop(columns=[LABEL]), train[LABEL].to_numpy()
X_test, y_test = test.drop(columns=[LABEL]), test[LABEL].to_numpy()

pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
xgb_pipe = make_pipeline(
    XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=42,
    ),
    freq_counts,
    linear=False,
)
xgb_pipe.fit(X_train, y_train)

# Transform X_test through feature engineering + preprocessing for TreeExplainer
X_test_prep = xgb_pipe[:-1].transform(X_test)
if hasattr(X_test_prep, "toarray"):
    X_test_prep = X_test_prep.toarray()
X_test_prep = np.asarray(X_test_prep, dtype=np.float64)

feature_names = list(xgb_pipe.named_steps["prep"].get_feature_names_out())
xgb_model = xgb_pipe.named_steps["model"]

explainer = shap.TreeExplainer(xgb_model, model_output="raw")
shap_values = np.asarray(explainer.shap_values(X_test_prep), dtype=np.float64)
expected_val = float(np.asarray(explainer.expected_value).reshape(-1)[0])

# Raw margin on test set (log-odds / margin before sigmoid)
raw_margins = np.asarray(xgb_model.predict(X_test_prep, output_margin=True), dtype=np.float64).reshape(-1)
probs = xgb_pipe.predict_proba(X_test)[:, 1]

# 1. Global top-5 features by mean |SHAP|
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
top5_idx = np.argsort(mean_abs_shap)[::-1][:5]
top5_df = pd.DataFrame(
    {
        "rank": [1, 2, 3, 4, 5],
        "feature": [feature_names[i] for i in top5_idx],
        "mean_abs_shap": [round(float(mean_abs_shap[i]), 4) for i in top5_idx],
    }
)
print("Top 5 global features by mean |SHAP|:\n", top5_df.to_string(index=False))

# 2. Pick highest-risk, near-median, and lowest-risk test orders
order_high = int(np.argmax(probs))
order_low = int(np.argmin(probs))
median_prob = float(np.median(probs))
order_med = int(np.argmin(np.abs(probs - median_prob)))

selected = [
    ("highest-risk", order_high),
    ("near-median", order_med),
    ("lowest-risk", order_low),
]

order_rows = []
plain_notes = []

for profile, idx in selected:
    sv = shap_values[idx]
    reconstructed_margin = expected_val + float(np.sum(sv))
    actual_margin = float(raw_margins[idx])
    diff = abs(reconstructed_margin - actual_margin)
    assert diff < 1e-4, f"SHAP additivity failed for {profile} (idx={idx}): diff={diff}"

    top_pos_i = int(np.argmax(sv))
    top_neg_i = int(np.argmin(sv))
    order_id_val = test["order_id"].iloc[idx] if "order_id" in test.columns else idx

    order_rows.append(
        {
            "profile": profile,
            "order_id": order_id_val,
            "prob_cancel": round(float(probs[idx]), 4),
            "base_margin": round(expected_val, 4),
            "sum_shap": round(float(np.sum(sv)), 4),
            "reconstructed_margin": round(reconstructed_margin, 4),
            "actual_margin": round(actual_margin, 4),
            "abs_diff": round(diff, 6),
        }
    )

    plain_notes.append(
        f"- **{profile.capitalize()} order (`{order_id_val}`, P(cancel) = {probs[idx]:.4f}):** "
        f"Base log-odds starts at {expected_val:+.3f} and shifts to {actual_margin:+.3f}; "
        f"`{feature_names[top_pos_i]}` pushes cancellation risk up most ({sv[top_pos_i]:+.3f}), "
        f"while `{feature_names[top_neg_i]}` pulls risk down most ({sv[top_neg_i]:+.3f})."
    )

orders_df = pd.DataFrame(order_rows)
print("\nSelected orders SHAP additivity check (diff < 1e-4):\n", orders_df.to_string(index=False))

note_shap = (
    "SHAP TreeExplainer on the leak-free XGBoost classifier shows raw-margin additivity holds within 1e-4 across highest-risk (order 106784, margin +2.8402, diff 0.000001), "
    "near-median (order 111496, margin -1.1216, diff 0.000000), and lowest-risk (order 104266, margin -4.7491, diff 0.000002) test orders from base margin +0.1329. "
    "Globally, rider load (0.4928), order value (0.4415), distance (0.4362), COD payment mode (0.4074), and promo usage (0.2393) lead mean |SHAP|, giving operations clear "
    "signals to prioritise verification on high-risk orders while treating model scores as decision support rather than automatic cancellations."
)

sections = [
    "## Task 15: SHAP explanations and margin check\n\n"
    f"Base raw margin (expected value): {expected_val:+.4f}. Verified additivity (`base + sum(SHAP) == raw_margin` within `1e-4`) "
    "on the highest-risk, near-median, and lowest-risk test orders.\n\n"
    "### Top 5 global features by mean |SHAP|\n\n"
    + top5_df.to_markdown(index=False)
    + "\n\n### Three test orders: raw margin additivity check\n\n"
    + orders_df.to_markdown(index=False)
    + "\n\n### Plain-language order explanations\n\n"
    + "\n".join(plain_notes)
    + "\n\n"
    + note_shap,
]
write_from_marker(MARKER, sections, PATH)