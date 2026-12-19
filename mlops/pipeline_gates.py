import argparse
import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, mean_squared_error

from src.features import CATEGORICAL, NUMERIC, TARGET, build_features, get_freq_counts

ROOT = Path(__file__).resolve().parent.parent


def data_quality_gate(train, eta_pipe, min_minority):
    reasons = []
    features = build_features(train, get_freq_counts(train))
    expected = NUMERIC + CATEGORICAL
    present = [c for c in expected if c in features.columns]
    if len(present) != len(expected):
        reasons.append(f"expected {len(expected)} features, found {len(present)}")
    transformed = eta_pipe[:-1].transform(train)
    values = transformed.data if sparse.issparse(transformed) else np.asarray(transformed, dtype=float)
    if np.isnan(values).any():
        reasons.append("missing values remain after imputation")
    target = train["cancelled"].dropna()
    if not set(target.unique()) <= {0, 1} or target.nunique() < 2:
        reasons.append("cancelled is not a binary target with both classes")
    else:
        share = min(target.mean(), 1 - target.mean())
        if share < min_minority:
            reasons.append(f"minority-class share {share:.3f} is below {min_minority:.3f}")
    constant = [c for c in present if features[c].nunique(dropna=True) <= 1]
    if constant:
        reasons.append(f"constant feature(s): {', '.join(constant)}")
    return not reasons, reasons


def model_gate(train, test, eta_pipe, cancel_pipe):
    reasons = []
    known = test[test[TARGET].notna()]
    predictions = eta_pipe.predict(known)
    rmse = float(np.sqrt(mean_squared_error(known[TARGET], predictions)))
    baseline = float(np.sqrt(mean_squared_error(known[TARGET], np.full(len(known), train[TARGET].mean()))))
    if rmse > 0.7 * baseline:
        reasons.append(f"ETA RMSE {rmse:.2f} is not 30 percent below baseline {baseline:.2f}")
    probabilities = cancel_pipe.predict_proba(test)[:, 1]
    if np.isnan(probabilities).any():
        reasons.append("cancel probabilities contain NaN")
    else:
        positive_rate = float(test["cancelled"].mean())
        pr_auc = float(average_precision_score(test["cancelled"], probabilities))
        if pr_auc < 2 * positive_rate:
            reasons.append(f"PR-AUC {pr_auc:.3f} is below twice the positive rate {positive_rate:.3f}")
    return not reasons, reasons


def output_gate(test, eta_pipe, cancel_pipe, threshold):
    reasons = []
    labels = (cancel_pipe.predict_proba(test)[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel-risk labels other than 0 or 1")
    if not (eta_pipe.predict(test) > 0).all():
        reasons.append("ETA predictions that are not positive")
    return not reasons, reasons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", default=str(ROOT / "data" / "train.csv"))
    parser.add_argument("--min-minority", type=float, default=0.05)
    parser.add_argument("--demo-fail", action="store_true")
    args = parser.parse_args()

    train_path = Path(args.train_csv)
    if args.demo_fail:
        broken = pd.read_csv(train_path)
        broken["distance_km"] = 5.0
        train_path = Path(tempfile.mkdtemp()) / "train_constant_distance.csv"
        broken.to_csv(train_path, index=False)

    train = pd.read_csv(train_path)
    reference = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    eta_pipe = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel_pipe = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    threshold = json.loads((ROOT / "models" / "cancel_threshold.json").read_text(encoding="utf-8"))["threshold"]

    results = {
        "data-quality gate": data_quality_gate(train, eta_pipe, args.min_minority),
        "model gate": model_gate(reference, test, eta_pipe, cancel_pipe),
        "output gate": output_gate(test, eta_pipe, cancel_pipe, threshold),
    }
    failed = False
    for name, (passed, reasons) in results.items():
        if passed:
            print(f"[PASS] {name}")
        else:
            failed = True
            print(f"[FAIL] {name}: " + "; ".join(reasons))
    print("RELEASE BLOCKED" if failed else "RELEASE ALLOWED")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()