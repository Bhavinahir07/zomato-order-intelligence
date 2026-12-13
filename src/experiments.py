import hashlib
import json

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split

from src.features import ROOT, TARGET

LOG_PATH = ROOT / "experiments" / "experiment_log.csv"
COLUMNS = [
    "run_id", "model", "data_version", "params_json", "cv_rmse_mean",
    "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes",
]


def data_version():
    return hashlib.sha256((ROOT / "data" / "train.csv").read_bytes()).hexdigest()


def eta_split(train):
    return train_test_split(train, test_size=0.2, random_state=42)


def cv_rmse(pipe, X, y):
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    return -scores.mean(), scores.std()


def val_rmse(pipe, train):
    fit_part, val_part = eta_split(train)
    model = clone(pipe)
    model.fit(fit_part.drop(columns=[TARGET]), fit_part[TARGET])
    pred = model.predict(val_part.drop(columns=[TARGET]))
    return root_mean_squared_error(val_part[TARGET], pred)


def log_run(run_id, model, params, cv_mean, cv_std, val, notes="", test=None):
    test = test or {}
    row = {
        "run_id": run_id,
        "model": model,
        "data_version": data_version(),
        "params_json": json.dumps(params, default=str, sort_keys=True),
        "cv_rmse_mean": round(cv_mean, 4),
        "cv_rmse_std": round(cv_std, 4),
        "val_rmse": round(val, 4),
        "test_rmse": test.get("rmse"),
        "test_mae": test.get("mae"),
        "test_r2": test.get("r2"),
        "notes": notes,
    }
    new = pd.DataFrame([row], columns=COLUMNS)
    if LOG_PATH.exists():
        old = pd.read_csv(LOG_PATH)
        old = old[old["run_id"] != run_id]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(LOG_PATH, index=False)


def run(run_id, name, pipe, train, notes=""):
    X = train.drop(columns=[TARGET])
    y = train[TARGET]
    cv_mean, cv_std = cv_rmse(pipe, X, y)
    val = val_rmse(pipe, train)
    params = pipe.named_steps["model"].get_params()
    log_run(run_id, name, params, cv_mean, cv_std, val, notes)
    return cv_mean, cv_std, val