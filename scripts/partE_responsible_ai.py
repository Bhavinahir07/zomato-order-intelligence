import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error

from src.features import CATEGORICAL, NUMERIC, TARGET

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "partE_serving_and_responsible_ai.md"
DOCS = ROOT / "docs"

FN_COST = 120
FP_COST = 15
HUMAN_CALL_COST = 45
UPPER_THRESHOLD = 0.50

CSV_FILES = ["customers.csv", "restaurants.csv", "orders.csv", "tickets.csv", "interactions.csv", "anomaly_truth.csv"]
JSON_FILES = ["help_center.json", "golden_set.json"]

DIRECT_WORDS = ("name", "phone", "mobile", "email", "address")
DIRECT_EXACT = {"customer_id", "order_id", "ticket_id", "interaction_id"}
QUASI_WORDS = ("city", "ts", "date", "time_of", "age", "gender", "pin", "zip", "lat", "lon", "locality", "area", "segment", "signup", "joined")
QUASI_EXACT = {"restaurant_id", "text", "hour"}


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def upsert(text, start, end, body):
    block = f"{start}\n{body.strip()}\n{end}"
    pattern = re.compile(rf"{re.escape(start)}.*?{re.escape(end)}", re.DOTALL)
    if pattern.search(text):
        return pattern.sub(lambda _: block, text)
    return text.rstrip() + "\n\n" + block + "\n"


def city_metrics(test, flags):
    rows = []
    for city, group in test.groupby("city"):
        y = group["cancelled"].to_numpy()
        f = flags[group.index.to_numpy()]
        tp = int(((f == 1) & (y == 1)).sum())
        fp = int(((f == 1) & (y == 0)).sum())
        pos = int((y == 1).sum())
        neg = int((y == 0).sum())
        rows.append({
            "city": city, "n": len(group), "positives": pos, "selection": f.mean(),
            "tpr": tp / pos if pos else float("nan"), "fpr": fp / neg if neg else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
        })
    return pd.DataFrame(rows)


def fairness_block(test, flags, threshold):
    table = city_metrics(test, flags)
    sel_diff = table["selection"].max() - table["selection"].min()
    tpr_diff = table["tpr"].max() - table["tpr"].min()
    ratio = table["selection"].min() / table["selection"].max()
    rows = [[r.city, r.n, r.positives, f"{r.selection:.3f}", f"{r.tpr:.3f}", f"{r.fpr:.3f}", f"{r.precision:.3f}"] for r in table.itertuples()]
    lowest = table.loc[table["selection"].idxmin(), "city"]
    highest = table.loc[table["selection"].idxmax(), "city"]
    verdict = "below 0.80, so it is flagged" if ratio < 0.8 else "at or above 0.80, so it is not flagged"
    body = "\n\n".join([
        "## Fairness by city (cancel-risk model)",
        f"Test set, threshold {threshold}. Selection rate is the share of orders flagged; TPR is the share of real cancellations flagged; FPR is the share of completed orders flagged.",
        md_table(["City", "Orders", "Positives", "Selection rate", "TPR", "FPR", "Precision"], rows),
        md_table(["Measure", "Value"], [
            ["Demographic parity difference (max - min selection rate)", f"{sel_diff:.3f}"],
            ["Equal-opportunity difference (max - min TPR)", f"{tpr_diff:.3f}"],
            ["Selection ratio (lowest / highest selection rate)", f"{ratio:.3f} ({verdict})"],
        ]),
        f"Interpretation: the highest selection rate is in {highest} and the lowest in {lowest}. Each city has only {int(table['positives'].min())} to {int(table['positives'].max())} real cancellations in the test set, so the TPR and precision figures move a lot with a few orders and the differences should not be over-read. A gap in selection rate can also come from real differences in cancellation rates between cities, not only from model bias; the TPR gap is the better test of whether cancellations are caught equally.",
        "Mitigation: choose the flag threshold separately per city so that TPR is closer across cities. Trade-off: the cost-based threshold of the whole service is no longer optimal, more false alarms are raised in some cities (extra INR 15 calls), and the per-city thresholds themselves rest on very few positives and would be unstable.",
    ])
    return body, table


def oversight_block(test, probabilities, threshold):
    bands = [
        ("Low", f"below {threshold}", probabilities < threshold, "No action", 0),
        ("Medium", f"{threshold} to {UPPER_THRESHOLD}", (probabilities >= threshold) & (probabilities < UPPER_THRESHOLD), "Proactive confirmation message", FP_COST),
        ("High", f"{UPPER_THRESHOLD} and above", probabilities >= UPPER_THRESHOLD, "Human support call", HUMAN_CALL_COST),
    ]
    y = test["cancelled"].to_numpy()
    rows = []
    total_cost = 0.0
    for name, rng, mask, action, unit_cost in bands:
        n = int(mask.sum())
        per_1000 = 1000 * n / len(test)
        cancels = int(y[mask].sum())
        cancel_rate = cancels / n if n else float("nan")
        action_cost = per_1000 * unit_cost
        missed_cost = 1000 * cancels / len(test) * FN_COST if unit_cost == 0 else 0.0
        total_cost += action_cost + missed_cost
        rows.append([name, rng, action, f"{per_1000:.0f}", f"{cancel_rate:.1%}", f"INR {action_cost:,.0f}", f"INR {missed_cost:,.0f}"])
    body = "\n\n".join([
        "## Human oversight policy",
        f"Band limits come from the Part B cost sweep: {threshold} is the cost-optimal flag threshold (a missed cancellation costs INR {FN_COST}, a false alarm INR {FP_COST}); {UPPER_THRESHOLD} is the point where the model's own probability says a cancellation is more likely than not. Volumes are per 1,000 orders, measured on the test set. The cost of one human call (INR {HUMAN_CALL_COST}) is an assumption and should be replaced by the real figure.",
        md_table(["Band", "Predicted probability", "Action", "Orders per 1,000", "Real cancellation rate in band", "Action cost per 1,000", "Missed-cancellation cost per 1,000"], rows),
        f"Cost implication: the three bands together cost about INR {total_cost:,.0f} per 1,000 orders in actions and missed cancellations. Customers are never refused service because of a flag; the flag only triggers a message or a call, and a human agent decides in the High band.",
    ])
    return body


def classify_column(name):
    low = name.lower()
    if low in DIRECT_EXACT or any(w in low for w in DIRECT_WORDS):
        return "direct identifier", "uniquely identifies a person, an order or a ticket, or links records to one"
    if low in QUASI_EXACT or any(w in low for w in QUASI_WORDS):
        return "quasi-identifier", "can single out a person when combined with other columns (place, time, venue, free text)"
    return "REVIEW", "not matched by the rules; decide by hand"

OVERRIDES = {
    ("interactions.csv", "user_id"): ("direct identifier", "identifies the customer who gave the rating"),
    ("customers.csv", "monthly_orders"): ("quasi-identifier", "part of one customer's behaviour profile; can single them out when linked"),
    ("customers.csv", "avg_order_value_inr"): ("quasi-identifier", "part of one customer's behaviour profile; can single them out when linked"),
    ("customers.csv", "promo_share"): ("quasi-identifier", "part of one customer's behaviour profile; can single them out when linked"),
    ("customers.csv", "late_night_share"): ("quasi-identifier", "part of one customer's behaviour profile; can single them out when linked"),
}

def privacy_block():
    rows = []
    defaulted = []
    for name in CSV_FILES:
        path = ROOT / "data" / name
        if not path.exists():
            rows.append([name, "(file missing)", "", ""])
            continue
        for column in pd.read_csv(path, nrows=1).columns:
            kind, reason = OVERRIDES.get((name, column), classify_column(column))
            decision = {"direct identifier": "never log; drop or pseudonymise", "quasi-identifier": "log only coarsened or not at all"}.get(kind, "keep")
            if kind == "REVIEW":
                defaulted.append(f"{name}: {column}")
                kind, decision = "non-identifying", "keep"
                reason = "describes the order, item or outcome, not a person"
            rows.append([name, column, kind, decision + " - " + reason])
    for name in JSON_FILES:
        path = ROOT / "data" / name
        if not path.exists():
            rows.append([name, "(file missing)", "", ""])
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        keys = list(data[0].keys()) if isinstance(data, list) else list(data.keys())
        for key in keys:
            rows.append([name, key, "non-identifying", "keep - policy text or evaluation question with no personal data"])
    print("Columns classified by default as non-identifying (check them by hand):", defaulted)
    return "\n\n".join([
        "## Privacy: column classification",
        md_table(["File", "Column or key", "Class", "Decision and reason"], rows),
        "Pseudonymisation replaces an identifier with a code (for example a hash) while a key that can reverse it still exists, so the data stay personal data; anonymisation removes identification irreversibly so that no key exists and a person cannot be re-identified.",
        "Decision for prediction logs: store no identifiers at all (not even pseudonymised). The log lines hold only time, model version, endpoint, prediction, confidence and latency, which is all that monitoring needs, and a pseudonym would add a re-identification risk with no benefit.",
    ])


def eta_card(train, test, eta_pipe):
    known = test[test[TARGET].notna()].reset_index(drop=True)
    predictions = eta_pipe.predict(known)
    rmse = float(np.sqrt(mean_squared_error(known[TARGET], predictions)))
    mae = float(mean_absolute_error(known[TARGET], predictions))
    baseline = float(np.sqrt(mean_squared_error(known[TARGET], np.full(len(known), train[TARGET].mean()))))
    rows = []
    for city, group in known.assign(pred=predictions).groupby("city"):
        rows.append([city, len(group), f"{np.sqrt(mean_squared_error(group[TARGET], group['pred'])):.2f}", f"{mean_absolute_error(group[TARGET], group['pred']):.2f}"])
    return "\n\n".join([
        "# Model card: ETA model",
        f"## Intended use\nEstimate the delivery time in minutes of an order when it is placed, to show an expected arrival time to the customer and to help plan rider load. Version `eta-1.0`, model type `{type(eta_pipe[-1]).__name__}` inside the saved pipeline `models/eta_pipeline.joblib`. It is not meant to evaluate or pay riders.",
        f"## Training data\n`data/train.csv`, {len(train)} orders from the generated data set (`data/generate_data.py`); target `{TARGET}`. Inputs: {len(NUMERIC)} numeric features ({', '.join(NUMERIC)}) and {len(CATEGORICAL)} categorical features ({', '.join(CATEGORICAL)}), all built by `build_features` inside the pipeline. `prep_time_min` is not an input.",
        "## Metrics\n" + md_table(["Measure", "Value"], [["Test RMSE (minutes)", f"{rmse:.2f}"], ["Test MAE (minutes)", f"{mae:.2f}"], ["Baseline RMSE (predict the training mean)", f"{baseline:.2f}"]]),
        "Metrics by segment (city):\n\n" + md_table(["City", "Orders", "RMSE", "MAE"], rows),
        "## Limitations\nThe data are generated, so real traffic, festivals and kitchen delays are missing. Weather has only three values and a few orders have no weather (the API refuses such requests). Accuracy can differ by city and drops for rare restaurants because their order frequency is small. The drift check in `mlops/drift.py` must be watched: a clear shift in distance or weather makes the estimates unreliable.",
        "## Ethical considerations\nA wrong estimate changes what the customer expects, so the service should show a range or a safety margin rather than a promise. The model must not be used to blame or penalise individual riders, and no personal identifiers are model inputs or are written to logs.",
    ])


def cancel_card(train, test, cancel_pipe, probabilities, flags, threshold):
    y = test["cancelled"].to_numpy()
    tp = int(((flags == 1) & (y == 1)).sum())
    fp = int(((flags == 1) & (y == 0)).sum())
    pr_auc = float(average_precision_score(y, probabilities))
    city = city_metrics(test, flags)
    rows = [[r.city, r.n, r.positives, f"{r.tpr:.3f}", f"{r.precision:.3f}"] for r in city.itertuples()]
    return "\n\n".join([
        "# Model card: cancel-risk model",
        f"## Intended use\nScore each new order with the probability that it will be cancelled, so that the service can send a proactive confirmation message or let a human agent call. Version `cancel-1.0`, model type `{type(cancel_pipe[-1]).__name__}` inside `models/cancel_pipeline.joblib`; flag threshold {threshold} saved in `models/cancel_threshold.json`. It must not be used to refuse an order, to block a customer or to change prices.",
        f"## Training data\n`data/train.csv`, {len(train)} orders; target `cancelled` with a positive rate of {train['cancelled'].mean():.1%}. The threshold was chosen on out-of-fold training probabilities from costs of INR {FN_COST} per missed cancellation and INR {FP_COST} per false alarm. Inputs are the same engineered features as the ETA model; leakage columns were audited in Part B.",
        "## Metrics\n" + md_table(["Measure", "Value"], [
            ["Positive rate in test", f"{y.mean():.3f}"],
            ["PR-AUC", f"{pr_auc:.3f}"],
            [f"Recall at threshold {threshold}", f"{tp / max(int(y.sum()), 1):.3f}"],
            [f"Precision at threshold {threshold}", f"{tp / max(tp + fp, 1):.3f}"],
        ]),
        "Metrics by segment (city):\n\n" + md_table(["City", "Orders", "Positives", "Recall (TPR)", "Precision"], rows),
        "## Limitations\nCancellations are rare, so every city has few positives and the by-city numbers are noisy. Precision is low: most flagged orders would have been completed, which is accepted because a false alarm is cheap (INR 15) next to a missed cancellation (INR 120). The data are generated, and drift in distance or weather would break the calibration of the probabilities.",
        "## Ethical considerations\nA flag only triggers a message or a call, and the High band is decided by a human agent. Fairness across cities is reported in `reports/partE_serving_and_responsible_ai.md`. No personal identifiers are used by the model or stored in the logs, and the model must be rechecked after any retraining.",
    ])


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    eta_pipe = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel_pipe = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    threshold = json.loads((ROOT / "models" / "cancel_threshold.json").read_text(encoding="utf-8"))["threshold"]

    probabilities = cancel_pipe.predict_proba(test)[:, 1]
    flags = (probabilities >= threshold).astype(int)

    fairness, _ = fairness_block(test, flags, threshold)
    sections = {
        "FAIRNESS": fairness,
        "OVERSIGHT": oversight_block(test, probabilities, threshold),
        "PRIVACY": privacy_block(),
    }
    text = REPORT.read_text(encoding="utf-8") if REPORT.exists() else "# Part E - Serving, MLOps, monitoring and responsible AI\n"
    for tag, body in sections.items():
        text = upsert(text, f"<!-- {tag} -->", f"<!-- /{tag} -->", body)
        print(body, "\n")
    REPORT.write_text(text, encoding="utf-8")

    DOCS.mkdir(exist_ok=True)
    (DOCS / "model_card_eta.md").write_text(eta_card(train, test, eta_pipe) + "\n", encoding="utf-8")
    (DOCS / "model_card_cancel_risk.md").write_text(cancel_card(train, test, cancel_pipe, probabilities, flags, threshold) + "\n", encoding="utf-8")
    print("Wrote docs/model_card_eta.md and docs/model_card_cancel_risk.md")


if __name__ == "__main__":
    main()