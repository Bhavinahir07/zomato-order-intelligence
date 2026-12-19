import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = ROOT / "reports" / "partE_serving_and_responsible_ai.md"

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = {"prep_time_min"}
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPSILON = 1e-4


def psi_from_shares(expected, actual):
    expected = np.where(expected == 0, EPSILON, expected)
    actual = np.where(actual == 0, EPSILON, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_psi(reference, current, bins=10):
    reference = reference.dropna().to_numpy(dtype=float)
    current = current.dropna().to_numpy(dtype=float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    inner = edges[1:-1]
    n_bins = len(inner) + 1
    ref_counts = np.bincount(np.searchsorted(inner, reference, side="left"), minlength=n_bins)
    cur_counts = np.bincount(np.searchsorted(inner, current, side="left"), minlength=n_bins)
    value = psi_from_shares(ref_counts / ref_counts.sum(), cur_counts / cur_counts.sum())
    return value, n_bins


def weather_psi(reference, current):
    def shares(series):
        filled = series.fillna("missing")
        counts = np.array([(filled == c).sum() for c in WEATHER_CATEGORIES], dtype=float)
        return counts / counts.sum()

    return psi_from_shares(shares(reference), shares(current)), len(WEATHER_CATEGORIES)


def flag(value):
    if value < 0.1:
        return "no drift"
    if value <= 0.2:
        return "monitor"
    return "significant drift"


def drift_table(reference, current):
    rows = []
    for column in NUMERIC:
        ks = ks_2samp(reference[column].dropna(), current[column].dropna())
        psi, n_bins = numeric_psi(reference[column], current[column])
        label = column + (" (not a model feature)" if column in NOT_MODEL_FEATURES else "")
        rows.append((label, ks.statistic, ks.pvalue, psi, n_bins, flag(psi)))
    psi, n_bins = weather_psi(reference["weather"], current["weather"])
    rows.append(("weather (categories incl. missing)", None, None, psi, n_bins, flag(psi)))
    return rows


def shifted_copy(test, seed=42):
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    target = round(0.25 * len(shifted))
    current = int((shifted["weather"] == "heavy_rain").sum())
    candidates = shifted.index[shifted["weather"] != "heavy_rain"].to_numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(candidates, size=target - current, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    assert int((shifted["weather"] == "heavy_rain").sum()) == target
    return shifted, current, target, len(chosen)


def to_markdown(title, rows):
    lines = [f"### {title}", "", "| Feature | KS statistic | KS p-value | PSI | Bins used | Flag |", "|---|---:|---:|---:|---:|---|"]
    for label, stat, pval, psi, n_bins, status in rows:
        ks_cells = ("n/a", "n/a") if stat is None else (f"{stat:.4f}", f"{pval:.4g}")
        lines.append(f"| {label} | {ks_cells[0]} | {ks_cells[1]} | {psi:.4f} | {n_bins} | {status} |")
    return "\n".join(lines)


def upsert(text, start, end, body):
    block = f"{start}\n{body.strip()}\n{end}"
    pattern = re.compile(rf"{re.escape(start)}.*?{re.escape(end)}", re.DOTALL)
    if pattern.search(text):
        return pattern.sub(lambda _: block, text)
    return text.rstrip() + "\n\n" + block + "\n"


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    shifted, before, target, relabelled = shifted_copy(test)

    table_a = drift_table(train, test)
    table_b = drift_table(train, shifted)

    distance_a = next(r for r in table_a if r[0].startswith("distance_km"))
    distance_b = next(r for r in table_b if r[0].startswith("distance_km"))
    assert all(r[3] <= 0.2 for r in table_a), "unshifted test shows PSI above 0.2"
    assert distance_b[3] > 0.2, "shifted distance_km should show significant drift"

    body = "\n\n".join([
        "## Drift detection",
        f"Reference: data/train.csv ({len(train)} rows). Weather missing: {int(train['weather'].isna().sum())} reference rows and {int(test['weather'].isna().sum())} test rows.",
        to_markdown("(a) Reference vs data/test.csv", table_a),
        f"Shifted copy: distance_km + 4; heavy_rain raised from {before} to {target} of {len(shifted)} rows ({relabelled} rows relabelled, seed 42).",
        to_markdown("(b) Reference vs shifted test set", table_b),
        "Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift.",
        "Retraining rule: retrain and re-run all release gates when any model feature shows significant drift (PSI above 0.2) for two consecutive weekly checks, or when cancel-risk precision-recall AUC on newly labelled orders falls below the release-gate limit. A single monitor-level feature, or drift only in a feature the model does not use, triggers investigation but not retraining.",
    ])
    print(body)

    text = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else "# Part E - Serving, MLOps, monitoring and responsible AI\n"
    REPORT_PATH.write_text(upsert(text, "<!-- DRIFT -->", "<!-- /DRIFT -->", body), encoding="utf-8")


if __name__ == "__main__":
    main()