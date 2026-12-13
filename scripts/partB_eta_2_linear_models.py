import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor

from src.experiments import run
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
MARKER = "<!-- ETA LINEAR -->"

train, _ = load_train_test()
freq_counts = get_freq_counts(train)
X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

lin = make_pipeline(LinearRegression(), freq_counts, linear=True)
lin_cv, lin_std, lin_val = run("LIN-01", "LinearRegression", lin, train, "plain linear regression")
print("Linear regression: CV RMSE", round(lin_cv, 3), "| validation RMSE", round(lin_val, 3))

lin.fit(X_train, y_train)
prep = lin.named_steps["prep"]
names = prep.get_feature_names_out()
coefs = lin.named_steps["model"].coef_

scaler = prep.named_transformers_["num"].named_steps["scale"]
spread = dict(zip(NUMERIC, scaler.scale_))
encoder = prep.named_transformers_["cat"].named_steps["onehot"]
baseline = {
    col: cats[drop]
    for col, cats, drop in zip(CATEGORICAL, encoder.categories_, encoder.drop_idx_)
}
baseline_text = ", ".join(f"{col}: {value}" for col, value in baseline.items())


def describe(name, coef):
    kind, rest = name.split("__", 1)
    if kind == "num":
        return f"{coef:+.2f} min per 1 standard deviation ({coef / spread[rest]:+.3f} min per original unit)"
    col = next(c for c in CATEGORICAL if rest.startswith(c + "_"))
    return f"{coef:+.2f} min compared with the baseline category {baseline[col]} of {col}"


order = np.argsort(-np.abs(coefs))[:3]
top = pd.DataFrame(
    {
        "feature": names[order],
        "coefficient": coefs[order].round(3),
        "meaning": [describe(names[i], coefs[i]) for i in order],
    }
)
print(top.to_string(index=False))

knn_rows = []
for k in range(3, 32, 2):
    pipe = make_pipeline(KNeighborsRegressor(n_neighbors=k), freq_counts, linear=False)
    cv_mean, cv_std, val = run(f"KNN-{k:02d}", "KNeighborsRegressor", pipe, train, "scaled features")
    knn_rows.append({"k": k, "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std})
knn_table = pd.DataFrame(knn_rows).round(3)
best_k = int(knn_table.loc[knn_table["cv_rmse_mean"].idxmin(), "k"])
print(knn_table.to_string(index=False))
print("Best k:", best_k)


def sweep(prefix, label, build, grid):
    rows = []
    for alpha in grid:
        pipe = make_pipeline(build(alpha), freq_counts, linear=True)
        cv_mean, cv_std, val = run(f"{prefix}-{alpha:.4g}", label, pipe, train, "penalty sweep")
        rows.append({"alpha": float(alpha), "cv_rmse_mean": cv_mean, "cv_rmse_std": cv_std, "val_rmse": val})
    table = pd.DataFrame(rows)
    best_alpha = float(table.loc[table["cv_rmse_mean"].idxmin(), "alpha"])
    return table.round(4), best_alpha


ridge_table, ridge_alpha = sweep("RIDGE", "Ridge", lambda a: Ridge(alpha=a), np.logspace(-2, 3, 11))
lasso_table, lasso_alpha = sweep(
    "LASSO", "Lasso", lambda a: Lasso(alpha=a, max_iter=20000), np.logspace(-4, 0, 9)
)
enet_table, enet_alpha = sweep(
    "ENET", "ElasticNet", lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=20000), np.logspace(-4, 0, 9)
)
print("Chosen alpha: Ridge", ridge_alpha, "| Lasso", lasso_alpha, "| ElasticNet", enet_alpha)

best_lasso = make_pipeline(Lasso(alpha=lasso_alpha, max_iter=20000), freq_counts, linear=True)
best_lasso.fit(X_train, y_train)
lasso_names = best_lasso.named_steps["prep"].get_feature_names_out()
lasso_coef = best_lasso.named_steps["model"].coef_
zeroed = list(lasso_names[lasso_coef == 0])
print("Lasso coefficients set exactly to zero:", len(zeroed), "of", len(lasso_coef))
print(zeroed)

top_list = "; ".join(
    f"{row['feature']} ({row['coefficient']:+.3f} min: {row['meaning']})"
    for _, row in top.iterrows()
)
note_coef = (
    f"The three largest linear coefficients by magnitude are {top_list}. "
    "Each one-hot dummy shows the difference in minutes relative to its dropped baseline category rather than a standalone effect."
)

note_knn = (
    f"Across odd values of k from 3 to 31, k = {best_k} achieves the lowest 5-fold cross-validated RMSE; "
    "very small k can chase local noise, while larger k smooths over sharper local distance and weather shifts."
)

zeroed_summary = (
    f"{len(zeroed)} coefficients ({', '.join(str(z) for z in zeroed)})"
    if zeroed
    else "0 coefficients"
)
note_lasso = (
    f"At alpha = {lasso_alpha:.4g}, Lasso sets {zeroed_summary} to exactly zero. "
    "For a zeroed dummy this means no difference from its baseline category, and for a zeroed numeric feature it means "
    "the other features already carry its information. "
    "Lasso uses an L1 penalty with a sharp corner at zero, which can push weak weights to exactly zero, "
    "whereas Ridge uses an L2 penalty whose push gets smaller as a weight gets smaller, so it shrinks weights "
    "toward zero but in practice never makes them exactly zero."
)

sections = [
    "## Task 3: linear and distance-based models",
    f"Linear regression: 5-fold cross-validated RMSE {lin_cv:.3f} (standard deviation {lin_std:.3f}), "
    f"RMSE on the ETA validation split {lin_val:.3f}.\n\n"
    f"Baseline categories of the one-hot encoding (drop='first'): {baseline_text}.\n\n"
    "Three largest coefficients by absolute value:\n\n"
    + top.to_markdown(index=False) + "\n\n" + note_coef,
    "### k-nearest neighbours, 5-fold cross-validation over odd k from 3 to 31\n\n"
    + knn_table.to_markdown(index=False)
    + f"\n\nBest k: {best_k} (lowest mean cross-validated RMSE).\n\n" + note_knn,
    "## Task 4: regularisation\n\nPenalty strength chosen by 5-fold cross-validation on a logarithmic grid.\n\n"
    "### Ridge\n\n" + ridge_table.to_markdown(index=False) + f"\n\nChosen alpha: {ridge_alpha:.4g}.",
    "### Lasso\n\n" + lasso_table.to_markdown(index=False) + f"\n\nChosen alpha: {lasso_alpha:.4g}.",
    "### ElasticNet (l1_ratio 0.5)\n\n" + enet_table.to_markdown(index=False) + f"\n\nChosen alpha: {enet_alpha:.4g}.",
    f"### Lasso zeros\n\nAt the chosen alpha Lasso sets {len(zeroed)} of {len(lasso_coef)} coefficients exactly to zero: "
    + (", ".join(zeroed) if zeroed else "none") + ".\n\n" + note_lasso,
]
write_from_marker(MARKER, sections, PATH)