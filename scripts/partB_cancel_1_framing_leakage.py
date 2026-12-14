import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score

from src.features import get_freq_counts, load_train_test, make_pipeline
from src.report import write_from_marker

PATH = "reports/partB_cancel_risk.md"
MARKER = "<!-- CANCEL FRAMING -->"
LABEL = "cancelled"

train, test = load_train_test()
freq_counts = get_freq_counts(train)
X_train, y_train = train.drop(columns=[LABEL]), train[LABEL]
X_test, y_test = test.drop(columns=[LABEL]), test[LABEL]

counts = pd.DataFrame(
    {
        "set": ["train", "test"],
        "orders": [len(y_train), len(y_test)],
        "cancelled = 1 (positive)": [int(y_train.sum()), int(y_test.sum())],
        "not cancelled = 0": [int((y_train == 0).sum()), int((y_test == 0).sum())],
        "positive rate": [round(y_train.mean(), 4), round(y_test.mean(), 4)],
    }
)

dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_train), 1)), y_train)
dummy_acc = accuracy_score(y_test, dummy.predict(np.zeros((len(y_test), 1))))
no_skill_ap = average_precision_score(y_test, np.full(len(y_test), 0.5))

diagnostics = pd.DataFrame(
    {
        "item": [
            "accuracy of a 'never cancelled' classifier (test set)",
            "precision-recall AUC of a no-skill classifier (test set)",
        ],
        "value": [f"{dummy_acc:.4f}", f"{no_skill_ap:.4f}"],
    }
)


def fit_auc(extra):
    pipe = make_pipeline(LogisticRegression(max_iter=2000), freq_counts, linear=True, extra_numeric=extra)
    pipe.fit(X_train, y_train)
    return roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])


leaky_auc = fit_auc(["refund_issued", "delivery_time_min"])
clean_auc = fit_auc([])

leak_table = pd.DataFrame(
    {
        "logistic regression": ["with refund_issued and delivery_time_min (leaky)", "leak-free feature set"],
        "ROC-AUC on the test set (reporting figure)": [round(leaky_auc, 4), round(clean_auc, 4)],
    }
)
refund_table = pd.crosstab(train["cancelled"], train["refund_issued"]).rename(
    index={0: "not cancelled", 1: "cancelled"}, columns={0: "no refund", 1: "refund issued"}
)

print(counts.to_string(index=False))
print(diagnostics.to_string(index=False))
print(leak_table.to_string(index=False))
print(refund_table)

reasons = {
    "refund_issued": "recorded after the order outcome/refund step, so it is unavailable at order placement time",
    "delivery_time_min": "actual delivery duration is only known after delivery finishes, not when the order is placed",
    "cancelled": "target label indicating whether the order was cancelled",
    "prep_time_min": "excluded because actual kitchen prep time is only known after preparation finishes, not when the order is placed",
    "rider_load": "kept because active rider assignment load is known at order/dispatch time and relates to operational strain",
}
used = {
    "refund_issued": "no",
    "delivery_time_min": "no",
    "cancelled": "no (it is the target)",
    "prep_time_min": "no",
    "rider_load": "yes",
}
empty = [c for c, r in reasons.items() if not r.strip()]
if empty:
    print("Reason still empty for:", empty)
register = pd.DataFrame(
    [{"column": c, "used as feature": used[c], "reason": reasons[c]} for c in reasons]
)

note_framing = (
    "With only about 6.5% cancelled orders, accuracy looks high (about 93.4%) just by predicting 'not cancelled' for everything, "
    "and ROC-AUC can look optimistic because the huge majority of negative orders keeps the false-positive rate small. "
    "Precision-recall AUC is preferred because it focuses directly on how well the model catches rare cancellations "
    "without drowning in true negatives."
)

note_leakage = (
    "refund_issued (recorded after the order outcome) and delivery_time_min (the actual duration, known only after delivery) "
    "are not known when an order is placed. "
    f"Every one of the {int(y_train.sum())} cancelled training orders has a refund, so refund_issued almost spells out the answer, "
    f"and ROC-AUC jumps from {clean_auc:.3f} to {leaky_auc:.3f} when the two columns are added. "
    "I added them together, so I cannot say how much each one contributes, but such a model would look nearly perfect in testing "
    "and still be unusable for order-time risk scoring."
)
sections = [
    "# Part B, Stage 2 - Cancellation-risk classifier",
    "## Task 9: framing and imbalance diagnostics\n\n"
    "Positive class: an order with cancelled = 1. A cancellation that is not flagged (false negative) costs INR 120 "
    "(a wasted rider dispatch); a flag on an order that would have been completed (false positive) costs INR 15 "
    "(a proactive confirmation call).\n\n"
    + counts.to_markdown(index=False) + "\n\n" + diagnostics.to_markdown(index=False) + "\n\n" + note_framing,
    "## Task 10: leakage audit with evidence\n\n"
    "A plain logistic regression was trained once with refund_issued and delivery_time_min as extra features, "
    "and once with the leak-free feature set used from here on.\n\n"
    + leak_table.to_markdown(index=False)
    + "\n\nRefunds by cancellation status in the training set:\n\n" + refund_table.to_markdown()
    + "\n\n" + note_leakage
    + "\n\n### Leakage register additions\n\n"
    "All exclusions of the Stage 1 register (order_id, customer_id, restaurant_id, order_ts) still apply.\n\n"
    + register.to_markdown(index=False),
]
write_from_marker(MARKER, sections, PATH)