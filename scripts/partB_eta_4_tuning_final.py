import hashlib

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from xgboost import XGBRegressor

from src.experiments import log_run, val_rmse
from src.features import ROOT, TARGET, get_freq_counts, load_train_test, make_pipeline
from src.report import write_from_marker

PATH = "reports/partB_eta_model.md"
MARKER = "<!-- ETA TUNING -->"
SCORING = "neg_root_mean_squared_error"

train, test = load_train_test()
freq_counts = get_freq_counts(train)
X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]
cv = KFold(n_splits=5, shuffle=True, random_state=42)

def tidy(params):
    clean = {}
    for key, value in params.items():
        value = value.item() if hasattr(value, "item") else value
        clean[key.replace("model__", "")] = round(value, 4) if isinstance(value, float) else value
    return clean

def log_search(prefix, label, search, base_pipe):
    results = search.cv_results_
    rows = []
    for i, params in enumerate(results["params"]):
        pipe = clone(base_pipe).set_params(**params)
        val = val_rmse(pipe, train)
        cv_mean = -results["mean_test_score"][i]
        cv_std = results["std_test_score"][i]
        log_run(f"{prefix}-{i + 1:02d}", label, pipe.named_steps["model"].get_params(), cv_mean, cv_std, val, "search candidate")
        row = {"candidate": i + 1}
        row.update({key.replace("model__", ""): value for key, value in params.items()})
        row.update({"cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std, "val_rmse": val})
        rows.append(row)
    return pd.DataFrame(rows)


enet_pipe = make_pipeline(ElasticNet(max_iter=20000), freq_counts, linear=True)
grid = GridSearchCV(
    enet_pipe,
    {"model__alpha": [0.0003, 0.001, 0.003, 0.01, 0.03], "model__l1_ratio": [0.1, 0.5, 0.9]},
    cv=cv, scoring=SCORING, n_jobs=1,
)
grid.fit(X_train, y_train)
grid_table = log_search("GRID", "ElasticNet", grid, enet_pipe)
print("Grid search best:", grid.best_params_, "| CV RMSE", round(-grid.best_score_, 4))

xgb_pipe = make_pipeline(XGBRegressor(random_state=42, n_jobs=-1), freq_counts, linear=False)
space = {
    "model__n_estimators": randint(100, 600),
    "model__learning_rate": loguniform(0.02, 0.2),
    "model__max_depth": randint(2, 7),
    "model__subsample": uniform(0.6, 0.4),
    "model__colsample_bytree": uniform(0.6, 0.4),
    "model__min_child_weight": randint(1, 10),
}
rand = RandomizedSearchCV(xgb_pipe, space, n_iter=20, cv=cv, scoring=SCORING, random_state=42, n_jobs=1)
rand.fit(X_train, y_train)
rand_table = log_search("RAND", "XGBRegressor", rand, xgb_pipe)
print("Random search best:", rand.best_params_, "| CV RMSE", round(-rand.best_score_, 4))

candidates = {
    "ElasticNet (grid search)": (grid, enet_pipe),
    "XGBRegressor (randomised search)": (rand, xgb_pipe),
}
name = min(candidates, key=lambda k: -candidates[k][0].best_score_)
search, base = candidates[name]
chosen = clone(base).set_params(**search.best_params_)
chosen_cv = -search.best_score_
chosen_std = search.cv_results_["std_test_score"][search.best_index_]
chosen_val = val_rmse(chosen, train)

chosen.fit(X_train, y_train)
pred = chosen.predict(X_test)
test_rmse = root_mean_squared_error(y_test, pred)
test_mae = mean_absolute_error(y_test, pred)
test_r2 = r2_score(y_test, pred)
baseline_rmse = root_mean_squared_error(y_test, np.full(len(y_test), y_train.mean()))
reduction = 100 * (1 - test_rmse / baseline_rmse)

log_run(
    "FINAL", name, chosen.named_steps["model"].get_params(), chosen_cv, chosen_std, chosen_val,
    "chosen by lowest cross-validated RMSE; test set used once",
    {"rmse": round(test_rmse, 4), "mae": round(test_mae, 4), "r2": round(test_r2, 4)},
)
print("Chosen model:", name)
print("FINAL test RMSE", round(test_rmse, 3), "| MAE", round(test_mae, 3), "| R2", round(test_r2, 4))
print("Baseline test RMSE", round(baseline_rmse, 3), "| reduction", round(reduction, 1), "percent")

model_path = ROOT / "models" / "eta_pipeline.joblib"
joblib.dump(chosen, model_path, compress=3)
size_mb = model_path.stat().st_size / 1e6
sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
reloaded = joblib.load(model_path)
sample = X_test.head(5)
assert np.allclose(reloaded.predict(sample), chosen.predict(sample)), "reloaded model disagrees"
assert size_mb < 25, "model file is too large"
print("Saved", model_path.name, "| size MB", round(size_mb, 2), "| sha256", sha)
print("Predictions for five test rows:", reloaded.predict(sample).round(1))

final_table = pd.DataFrame(
    {
        "item": [
            "chosen model", "chosen settings", "cross-validated RMSE (5-fold)", "RMSE on the ETA validation split",
            "baseline test RMSE", "FINAL test RMSE", "FINAL test MAE", "FINAL test R2",
            "reduction against the baseline", "30 percent target met",
        ],
        "value": [
            name, str(search.best_params_), f"{chosen_cv:.3f}", f"{chosen_val:.3f}",
            f"{baseline_rmse:.3f}", f"{test_rmse:.3f}", f"{test_mae:.3f}", f"{test_r2:.4f}",
            f"{reduction:.1f} percent", "yes" if reduction >= 30 else "no",
        ],
    }
)

best_grid_rmse = -grid.best_score_
best_rand_rmse = -rand.best_score_

note_search = (
    f"ElasticNet grid search across 15 combinations reached a best 5-fold CV RMSE of {best_grid_rmse:.4f} minutes "
    f"({tidy(grid.best_params_)}), while 20 sampled XGBoost configurations reached a best 5-fold CV RMSE of {best_rand_rmse:.4f} minutes "
    f"({tidy(rand.best_params_)}), comparing a regularised linear model against non-linear gradient-boosted trees without touching the test set."
)

target_met_text = (
    f"meets the target of at least a 30% reduction (a {reduction:.1f}% reduction against the baseline test RMSE of {baseline_rmse:.3f} minutes)"
    if reduction >= 30
    else f"falls short of the target of at least a 30% reduction (a {reduction:.1f}% reduction against the baseline test RMSE of {baseline_rmse:.3f} minutes)"
)
note_final = (
    f"Of the two tuned finalists, {name} had the lower cross-validated RMSE ({chosen_cv:.3f} min; validation split RMSE {chosen_val:.3f} min) "
    f"and recorded a final test RMSE of {test_rmse:.3f} minutes (MAE {test_mae:.3f} min, R² {test_r2:.4f}), which "
    f"{target_met_text}; test metrics were computed once on the held-out test set for this FINAL entry."
)

sections = [
    "## Task 6: tuning, validation protocol and the final model",
    "Nothing was chosen with the test set. Every choice below uses 5-fold cross-validation on the training set "
    "(shuffled, seed 42) and the ETA validation split. The test set is used once, for the FINAL row of the experiment log.\n\n"
    + note_search,
    "### Exhaustive grid search: ElasticNet, 15 combinations\n\n" + grid_table.round(4).to_markdown(index=False),
    "### Randomised search: XGBoost, 20 sampled configurations\n\n" + rand_table.round(4).to_markdown(index=False),
    "### Final model\n\n" + final_table.to_markdown(index=False) + "\n\n" + note_final,
    "## Task 8: saved artefact\n\n"
    f"File: models/eta_pipeline.joblib, size {size_mb:.2f} MB (limit 25 MB), saved with joblib compress=3.\n\n"
    f"SHA-256: {sha}\n\n"
    "The file was reloaded and predicted five rows of data/test.csv with the same values as the in-memory model. "
    "A model file must never be loaded from an untrusted source, because loading it can run arbitrary code.",
]
write_from_marker(MARKER, sections, PATH)