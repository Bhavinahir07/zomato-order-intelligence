import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.features import ROOT, get_freq_counts, load_train_test, make_pipeline
from src.report import write_from_marker

PATH = "reports/partB_cancel_risk.md"
MARKER = "<!-- CANCEL THRESHOLD -->"
LABEL = "cancelled"
FN_COST = 120
FP_COST = 15

train, test = load_train_test()
freq_counts = get_freq_counts(train)
X_train, y_train = train.drop(columns=[LABEL]), train[LABEL]
X_test, y_test = test.drop(columns=[LABEL]), test[LABEL]

pipe = make_pipeline(LogisticRegression(max_iter=2000), freq_counts, linear=True)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]


def evaluate(y, prob, threshold):
    flagged = (prob >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, flagged, labels=[0, 1]).ravel())
    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "cost_per_1000": (FN_COST * fn + FP_COST * fp) / len(y) * 1000,
        "recall": tp / (tp + fn),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
    }


thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
sweep = pd.DataFrame([{"threshold": t, **evaluate(y_train, oof, t)} for t in thresholds])
best = sweep.loc[sweep["cost_per_1000"].idxmin()]
threshold = float(best["threshold"])
print("Thresholds swept:", len(sweep), "| chosen threshold:", threshold, "| training out-of-fold cost per 1000:", round(best["cost_per_1000"], 1))

pipe.fit(X_train, y_train)
test_prob = pipe.predict_proba(X_test)[:, 1]
compare = pd.DataFrame(
    [
        {"threshold": f"{threshold:.2f} (chosen by cost)", **evaluate(y_test, test_prob, threshold)},
        {"threshold": "0.50 (default)", **evaluate(y_test, test_prob, 0.5)},
    ]
)
flag_nobody = FN_COST * int(y_test.sum()) / len(y_test) * 1000
print(compare.round(4).to_string(index=False))
print("Cost if nobody is flagged:", round(flag_nobody, 1))

with open(ROOT / "models" / "cancel_threshold.json", "w", encoding="utf-8") as f:
    json.dump(
        {
            "threshold": threshold,
            "chosen_on": "out-of-fold predicted probabilities on the training set",
            "model": "LogisticRegression, default settings",
            "false_negative_cost_inr": FN_COST,
            "false_positive_cost_inr": FP_COST,
        },
        f,
        indent=2,
    )

model_path = ROOT / "models" / "cancel_pipeline.joblib"
joblib.dump(pipe, model_path, compress=3)
size_kb = model_path.stat().st_size / 1000
reloaded = joblib.load(model_path)
assert np.allclose(reloaded.predict_proba(X_test.head(5)), pipe.predict_proba(X_test.head(5))), "reloaded model disagrees"
assert size_kb < 25000, "model file is too large"
print("Saved cancel_pipeline.joblib | size KB", round(size_kb, 1))

show = sweep[(np.round(sweep["threshold"] * 100).astype(int) % 5 == 0) | (sweep["threshold"] == threshold)]

note_threshold = (
    "Because a missed cancellation costs INR 120 versus INR 15 for a proactive confirmation call, lowering the threshold from 0.50 to 0.13 "
    "raises test recall from 0.0828 to 0.5159 and cuts test operating cost from 7,268.0 to 5,267.6 INR per 1,000 orders "
    "(well below the 7,876.3 INR/1,000 cost of flagging nobody), accepting more false-positive calls (232 vs. 7) to prevent costly missed cancellations."
)

sections = [
    "## Task 14: threshold chosen by business cost",
    f"Expected cost = ({FN_COST} x false negatives + {FP_COST} x false positives) / orders, shown per 1,000 orders in INR. "
    f"Thresholds from 0.05 to 0.95 in steps of 0.01 ({len(sweep)} values) were swept on out-of-fold probabilities of the training set. "
    "Every fifth threshold and the chosen one are shown.\n\n"
    + show.round(4).to_markdown(index=False)
    + f"\n\nChosen threshold: {threshold:.2f}. It is saved in models/cancel_threshold.json.",
    "### Test-set result at the fixed threshold and at 0.5\n\n"
    + compare.round(4).to_markdown(index=False)
    + f"\n\nFor reference, flagging nobody would cost {flag_nobody:.1f} INR per 1,000 orders on the test set.\n\n" + note_threshold,
    "## Task 16: saved artefacts\n\n"
    f"models/cancel_pipeline.joblib ({size_kb:.1f} KB, under 25 MB, build_features as its first step) and models/cancel_threshold.json.",
]
write_from_marker(MARKER, sections, PATH)