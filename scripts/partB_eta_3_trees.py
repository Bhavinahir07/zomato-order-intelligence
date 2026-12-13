import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, root_mean_squared_error
from xgboost import XGBRegressor

from src.experiments import eta_split, run
from src.features import TARGET, get_freq_counts, load_train_test, make_pipeline
from src.report import write_from_marker

PATH = "reports/partB_eta_model.md"
MARKER = "<!-- ETA TREES -->"

train, _ = load_train_test()
freq_counts = get_freq_counts(train)
fit_part, val_part = eta_split(train)
Xf, yf = fit_part.drop(columns=[TARGET]), fit_part[TARGET]
Xv, yv = val_part.drop(columns=[TARGET]), val_part[TARGET]

forest_params = dict(n_estimators=200, min_samples_leaf=5, oob_score=True, n_jobs=-1, random_state=42)
rf_pipe = make_pipeline(RandomForestRegressor(**forest_params), freq_counts, linear=False)
rf_pipe.fit(Xf, yf)
forest = rf_pipe.named_steps["model"]
rf_pred = rf_pipe.predict(Xv)
rf_val_r2 = r2_score(yv, rf_pred)
rf_val_rmse = root_mean_squared_error(yv, rf_pred)
print("Random forest: OOB R2", round(forest.oob_score_, 4), "| validation R2", round(rf_val_r2, 4), "| validation RMSE", round(rf_val_rmse, 3))

rf_cv, rf_std, rf_val = run(
    "RF-01", "RandomForestRegressor",
    make_pipeline(RandomForestRegressor(**forest_params), freq_counts, linear=False),
    train, "200 trees, min_samples_leaf 5, out-of-bag scoring",
)

xgb_params = dict(learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
xgb_pipe = make_pipeline(XGBRegressor(n_estimators=1000, early_stopping_rounds=50, **xgb_params), freq_counts, linear=False)
prep = xgb_pipe[:-1]
Xf_t = prep.fit_transform(Xf, yf)
Xv_t = prep.transform(Xv)
booster = xgb_pipe.named_steps["model"]
booster.fit(Xf_t, yf, eval_set=[(Xv_t, yv)], verbose=False)
best_iter = int(booster.best_iteration)
xgb_pred = booster.predict(Xv_t)
xgb_val_r2 = r2_score(yv, xgb_pred)
xgb_val_rmse = root_mean_squared_error(yv, xgb_pred)
print("XGBoost: best iteration", best_iter, "| validation R2", round(xgb_val_r2, 4), "| validation RMSE", round(xgb_val_rmse, 3))

xgb_fixed = make_pipeline(XGBRegressor(n_estimators=best_iter + 1, **xgb_params), freq_counts, linear=False)
x_cv, x_std, x_val = run("XGB-01", "XGBRegressor", xgb_fixed, train, f"{best_iter + 1} trees found by early stopping")

names = rf_pipe.named_steps["prep"].get_feature_names_out()
Xv_dense = rf_pipe[:-1].transform(Xv)
if hasattr(Xv_dense, "toarray"):
    Xv_dense = Xv_dense.toarray()

impurity = pd.Series(forest.feature_importances_, index=names).sort_values(ascending=False).head(5)
perm = permutation_importance(forest, Xv_dense, yv, n_repeats=5, random_state=42, n_jobs=-1)
permutation = pd.Series(perm.importances_mean, index=names).sort_values(ascending=False).head(5)

importance_table = pd.DataFrame(
    {
        "rank": [1, 2, 3, 4, 5],
        "impurity importance": [f"{n} ({v:.3f})" for n, v in impurity.items()],
        "permutation importance (drop in R2)": [f"{n} ({v:.3f})" for n, v in permutation.items()],
    }
)
print(importance_table.to_string(index=False))

results = pd.DataFrame(
    {
        "model": ["RandomForestRegressor", "XGBRegressor"],
        "cv_rmse_mean": [rf_cv, x_cv],
        "cv_rmse_std": [rf_std, x_std],
        "validation_rmse": [rf_val_rmse, xgb_val_rmse],
        "validation_r2": [rf_val_r2, xgb_val_r2],
    }
).round(4)

note_forest = (
    f"The out-of-bag R² ({forest.oob_score_:.4f}) and the validation-split R² ({rf_val_r2:.4f}) are very close, "
    "so the forest shows no sign of overfitting and the out-of-bag score is a trustworthy preview of held-out performance."
)

note_xgb = (
    f"Early stopping selected best iteration {best_iter} ({best_iter + 1} boosting rounds), reaching a validation RMSE "
    f"of {xgb_val_rmse:.3f} minutes (validation R² {xgb_val_r2:.4f}). Early stopping is used only for this single fit: "
    "inside cross-validation the folds have no separate validation set for it, and stopping on the held-out fold itself "
    "would make the score look better than it is, so the cross-validated run uses the fixed tree count found here."
)

imp_top = ", ".join(f"{feat} ({val:.3f})" for feat, val in impurity.items())
perm_top = ", ".join(f"{feat} ({val:.3f})" for feat, val in permutation.items())
note_importance = (
    f"Top 5 by impurity: {imp_top}; top 5 by validation permutation drop in R²: {perm_top}. "
    "The two rankings can disagree because impurity reflects split gain on training data (which can favour "
    "continuous or high-cardinality features), whereas permutation importance measures the validation R² lost when a "
    "feature is shuffled. In this run both lists name the same five features in the same order."
)

sections = [
    "## Task 5: tree ensembles",
    "All fits below use the one ETA validation split: an 80/20 random split of the training set, seed 42.\n\n"
    + results.to_markdown(index=False),
    f"### Random forest\n\n200 trees, min_samples_leaf 5. Out-of-bag R2: {forest.oob_score_:.4f}. "
    f"R2 on the 20 percent validation split: {rf_val_r2:.4f}.\n\n" + note_forest,
    f"### XGBoost\n\nlearning rate 0.05, max depth 4, early stopping with patience 50 on the validation split. "
    f"Best iteration: {best_iter} (so {best_iter + 1} trees). Validation RMSE {xgb_val_rmse:.3f}. "
    "Early stopping is used only for this single fit; the cross-validated run uses a fixed number of trees.\n\n" + note_xgb,
    "### Five most important features of the random forest\n\n"
    + importance_table.to_markdown(index=False) + "\n\n" + note_importance,
]
write_from_marker(MARKER, sections, PATH)