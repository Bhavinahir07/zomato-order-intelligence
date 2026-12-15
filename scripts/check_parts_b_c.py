import hashlib
import json
import subprocess

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import ROOT, TARGET, load_train_test

passed = []


def check(name, ok, detail=""):
    passed.append(bool(ok))
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({detail})" if detail else ""))


def has_terms(path, terms):
    file = ROOT / path
    text = file.read_text(encoding="utf-8").lower() if file.exists() else ""
    missing = [t for t in terms if t.lower() not in text]
    status = "ok    " if text and not missing else "LOOK  "
    print(f"{status}{path}" + (f"  (words not found: {', '.join(missing)})" if missing else ""))


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout


def load_model(name):
    file = ROOT / "models" / name
    return joblib.load(file) if file.exists() else None


train, test = load_train_test()

for path in ["models/eta_pipeline.joblib", "models/cancel_pipeline.joblib", "models/cancel_threshold.json", "models/cancel_mlp.pt"]:
    file = ROOT / path
    detail = f"{file.stat().st_size / 1000:.1f} KB" if file.exists() else "missing"
    check(f"{path} exists and is under 25 MB", file.exists() and file.stat().st_size < 25_000_000, detail)

log = pd.read_csv(ROOT / "experiments" / "experiment_log.csv")
columns = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]
check("experiment log has the 11 required columns", list(log.columns) == columns)
check("experiment log has at least 12 runs", len(log) >= 12, f"{len(log)} runs")
sha = hashlib.sha256((ROOT / "data" / "train.csv").read_bytes()).hexdigest()
check("data_version is the SHA-256 of data/train.csv in every row", (log["data_version"] == sha).all())
with_test = log[log["test_rmse"].notna()]
check("only the FINAL row has test metrics", len(with_test) == 1 and with_test["run_id"].iloc[0] == "FINAL", f"{len(with_test)} rows have them")
check("no logged run used early_stopping_rounds", all(json.loads(p).get("early_stopping_rounds") is None for p in log["params_json"]))

eta = load_model("eta_pipeline.joblib")
cancel = load_model("cancel_pipeline.joblib")
for name, pipe in [("ETA", eta), ("cancel-risk", cancel)]:
    if pipe is None:
        check(f"{name} pipeline loads", False, "file missing")
        continue
    first = pipe.steps[0][1]
    ok = getattr(getattr(first, "func", None), "__name__", "") == "build_features" and "freq_counts" in (getattr(first, "kw_args", None) or {})
    check(f"{name} pipeline starts with build_features and carries freq_counts", ok)

if eta is not None:
    pred = eta.predict(test.drop(columns=[TARGET]))
    check("ETA predictions are all positive and finite", np.isfinite(pred).all() and (pred > 0).all())
    baseline = root_mean_squared_error(test[TARGET], np.full(len(test), train[TARGET].mean()))
    final = log[log["run_id"] == "FINAL"]
    if len(final):
        rmse = float(final["test_rmse"].iloc[0])
        check("FINAL ETA test RMSE is at least 30 percent below the baseline", rmse <= 0.7 * baseline, f"{rmse:.3f} vs baseline {baseline:.3f}")
    else:
        check("the experiment log has a FINAL row", False)

if cancel is not None:
    prob = cancel.predict_proba(test.drop(columns=["cancelled"]))[:, 1]
    rate = test["cancelled"].mean()
    ap = average_precision_score(test["cancelled"], prob)
    check("cancel-risk probabilities contain no NaN", not np.isnan(prob).any())
    check("cancel-risk PR-AUC is at least twice the positive rate", ap >= 2 * rate, f"PR-AUC {ap:.3f}, positive rate {rate:.3f}")

file = ROOT / "models" / "cancel_threshold.json"
if file.exists():
    threshold = json.loads(file.read_text(encoding="utf-8"))["threshold"]
    check("saved threshold lies between 0.05 and 0.95", 0.05 <= threshold <= 0.95, f"{threshold}")

file = ROOT / "models" / "cancel_mlp.pt"
if file.exists():
    try:
        state = torch.load(file, map_location="cpu", weights_only=True)
        check("cancel_mlp.pt holds a state_dict with weights", isinstance(state, dict) and any(k.endswith("weight") for k in state), f"{len(state)} tensors")
    except Exception as error:
        check("cancel_mlp.pt loads as a state_dict", False, str(error)[:80])

has_terms("reports/partB_eta_model.md", ["baseline", "leakage register", "SHA-256", "residual"])
has_terms("reports/partB_cancel_risk.md", ["SMOTE", "Gini", "threshold", "SHAP"])
has_terms("reports/partB_neural_challenger.md", ["parameter", "early stopping", "learning rate", "recommend"])
has_terms("reports/partC_customer_intelligence.md", ["Dunn", "PCA", "isolation forest", "z-score", "IQR", "contamination", "sparsity", "RMSE"])

tracked = git("ls-files").splitlines()
bad = [f for f in tracked if f.lower().endswith((".ipynb", ".png", ".jpg", ".jpeg", ".gif", ".pdf", ".mp4"))]
check("no notebooks, images or PDFs are committed", not bad, ", ".join(bad))
days = git("log", "--date=short", "--pretty=format:%ad").split()
print(f"INFO  {len(days)} commits on {len(set(days))} different days so far (the brief needs 12 commits on 8 days by 20 Dec)")
check("everything is committed", git("status", "--porcelain").strip() == "")
print(f"{sum(passed)} of {len(passed)} checks passed")