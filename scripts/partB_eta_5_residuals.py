import joblib
import pandas as pd
from sklearn.metrics import root_mean_squared_error

from src.features import ROOT, TARGET, load_train_test
from src.report import write_from_marker

PATH = "reports/partB_eta_model.md"
MARKER = "<!-- ETA RESIDUALS -->"

_, test = load_train_test()
model = joblib.load(ROOT / "models" / "eta_pipeline.joblib")

X_test = test.drop(columns=[TARGET])
y_test = test[TARGET].to_numpy()
pred = model.predict(X_test)
residuals = y_test - pred

res_mean = float(residuals.mean())
res_sd = float(residuals.std(ddof=1))
overall_rmse = float(root_mean_squared_error(y_test, pred))


def summarise(column_name, label, mask):
    y, p, r = y_test[mask], pred[mask], residuals[mask]
    return {
        column_name: label,
        "orders": int(mask.sum()),
        "rmse_min": round(float(root_mean_squared_error(y, p)), 3),
        "residual_mean": round(float(r.mean()), 3),
        "residual_sd": round(float(r.std(ddof=1)), 3),
    }


city_rows = [summarise("city", c, (test["city"] == c).to_numpy()) for c in sorted(test["city"].unique())]
city_table = pd.DataFrame(city_rows)

d = test["distance_km"].to_numpy()
has_dist = test["distance_km"].notna().to_numpy()
band_rows = [
    summarise("distance_band", "short (up to 3.0 km)", has_dist & (d <= 3.0)),
    summarise("distance_band", "medium (over 3.0 to 6.0 km)", has_dist & (d > 3.0) & (d <= 6.0)),
    summarise("distance_band", "long (over 6.0 km)", has_dist & (d > 6.0)),
    summarise("distance_band", "distance missing", ~has_dist),
]
band_table = pd.DataFrame(band_rows)

short_sd = float(band_table.loc[0, "residual_sd"])
long_sd = float(band_table.loc[2, "residual_sd"])
worst_band = band_table.loc[band_table["rmse_min"].idxmax()]
worst_city = city_table.loc[city_table["rmse_min"].idxmax()]

widening_note = (
    f"Error spread widens with distance as residual SD rises from {short_sd:.2f} min on short trips to {long_sd:.2f} min on long trips, "
    "so displaying a wider ETA window or range on longer deliveries is more honest than a single fixed-width point number."
    if long_sd > short_sd
    else f"Residual SD moves from {short_sd:.2f} min on short trips to {long_sd:.2f} min on long trips rather than widening steadily, "
    "so showing distance-aware uncertainty ranges still helps set realistic expectations."
)

numbers_text = (
    f"On the test set the residual mean is {res_mean:+.3f} min, the standard deviation is {res_sd:.3f} min and the RMSE is {overall_rmse:.3f} min. "
    f"The residual standard deviation rises from {short_sd:.2f} min on short trips to {long_sd:.2f} min on long trips. "
    f"The weakest distance segment is '{worst_band['distance_band']}' (RMSE {worst_band['rmse_min']:.2f} min) "
    f"and the weakest city is {worst_city['city']} (RMSE {worst_city['rmse_min']:.2f} min)."
)

my_view = (
    f"In business terms, a typical delivery estimate is off by roughly {overall_rmse:.2f} minutes, and {widening_note} "
    f"As for limitations, the model is least reliable in '{worst_band['distance_band']}' (RMSE {worst_band['rmse_min']:.2f} min, "
    f"with {worst_city['city']} highest among cities at {worst_city['rmse_min']:.2f} min) where trip variability is harder to capture. "
    "In addition, because it relies on historical tabular features and imputed inputs, it can miss sudden real-time traffic or kitchen spikes."
)

note_residuals = f"{numbers_text} {my_view}".strip()

print("Residual mean", round(res_mean, 3), "| SD", round(res_sd, 3), "| RMSE", round(overall_rmse, 3))
print(city_table.to_string(index=False))
print(band_table.to_string(index=False))

sections = [
    "## Task 7: residual and segment analysis\n\n"
    f"Test-set residuals (actual minus predicted): mean {res_mean:+.3f} min, standard deviation {res_sd:.3f} min, RMSE {overall_rmse:.3f} min.\n\n"
    "Distance bands: short up to 3 km, medium over 3 to 6 km, long over 6 km (the same cut points as the distance_band feature). "
    "Orders with a missing distance fall in no band and are reported in their own row.",
    "### By city\n\n" + city_table.to_markdown(index=False),
    "### By distance band\n\n" + band_table.to_markdown(index=False),
    note_residuals,
]
write_from_marker(MARKER, sections, PATH)