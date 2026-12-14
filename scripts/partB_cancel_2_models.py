import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.features import get_freq_counts, load_train_test, make_pipeline
from src.report import write_from_marker

PATH = "reports/partB_cancel_risk.md"
MARKER = "<!-- CANCEL MODELS -->"
LABEL = "cancelled"

train, test = load_train_test()
freq_counts = get_freq_counts(train)
X_train, y_train = train.drop(columns=[LABEL]), train[LABEL].to_numpy()
X_test, y_test = test.drop(columns=[LABEL]), test[LABEL].to_numpy()


def metrics_from_cm(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    p_hand = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r_hand = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_hand = (2 * p_hand * r_hand / (p_hand + r_hand)) if (p_hand + r_hand) > 0 else 0.0

    p_lib = precision_score(y_true, y_pred, zero_division=0)
    r_lib = recall_score(y_true, y_pred, zero_division=0)
    f1_lib = f1_score(y_true, y_pred, zero_division=0)

    assert abs(p_hand - p_lib) < 1e-9, f"Precision mismatch: {p_hand} vs {p_lib}"
    assert abs(r_hand - r_lib) < 1e-9, f"Recall mismatch: {r_hand} vs {r_lib}"
    assert abs(f1_hand - f1_lib) < 1e-9, f"F1 mismatch: {f1_hand} vs {f1_lib}"
    return (tn, fp, fn, tp), p_lib, r_lib, f1_lib


# --- Task 11: Logistic Regression (default vs class_weight="balanced") ---
lr_default = make_pipeline(LogisticRegression(max_iter=2000, random_state=42), freq_counts, linear=True)
lr_default.fit(X_train, y_train)
prob_def = lr_default.predict_proba(X_test)[:, 1]
pred_def = (prob_def >= 0.5).astype(int)
cm_def, p_def, r_def, f1_def = metrics_from_cm(y_test, pred_def)

lr_bal = make_pipeline(
    LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    freq_counts,
    linear=True,
)
lr_bal.fit(X_train, y_train)
prob_bal = lr_bal.predict_proba(X_test)[:, 1]
pred_bal = (prob_bal >= 0.5).astype(int)
cm_bal, p_bal, r_bal, f1_bal = metrics_from_cm(y_test, pred_bal)

sample_5 = pd.DataFrame(
    {
        "order_id": test["order_id"].iloc[:5].values,
        "true_cancelled": y_test[:5],
        "prob_class1": np.round(prob_def[:5], 4),
        "pred_at_0.5": pred_def[:5],
    }
)

lr_summary = pd.DataFrame(
    {
        "model": ["LogisticRegression (default)", "LogisticRegression (class_weight='balanced')"],
        "TN, FP, FN, TP": [str(cm_def), str(cm_bal)],
        "precision": [round(p_def, 4), round(p_bal, 4)],
        "recall": [round(r_def, 4), round(r_bal, 4)],
        "F1": [round(f1_def, 4), round(f1_bal, 4)],
    }
)
print("Task 11 hand-verified assertions passed.")
print(lr_summary.to_string(index=False))
print(sample_5.to_string(index=False))

# --- Task 12: Stratified 5-fold CV across 5 approaches ---
pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

smote_clf = ImbPipeline(
    steps=[
        ("smote", SMOTE(random_state=42)),
        ("clf", LogisticRegression(max_iter=2000, random_state=42)),
    ]
)

approaches = {
    "a) LogReg (default)": make_pipeline(LogisticRegression(max_iter=2000, random_state=42), freq_counts, linear=True),
    "b) LogReg (balanced)": make_pipeline(
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42), freq_counts, linear=True
    ),
    "c) LogReg + SMOTE (in-fold)": make_pipeline(smote_clf, freq_counts, linear=True),
    "d) RandomForest (balanced)": make_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        ),
        freq_counts,
        linear=False,
    ),
    "e) XGBoost (scale_pos_weight)": make_pipeline(
        XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        ),
        freq_counts,
        linear=False,
    ),
}

cv_rows = []
for label, base_pipe in approaches.items():
    precs, recs, f1s, prs, rocs = [], [], [], [], []
    for tr_idx, va_idx in skf.split(X_train, y_train):
        m = clone(base_pipe)
        m.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        probs = m.predict_proba(X_train.iloc[va_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)
        precs.append(precision_score(y_train[va_idx], preds, zero_division=0))
        recs.append(recall_score(y_train[va_idx], preds, zero_division=0))
        f1s.append(f1_score(y_train[va_idx], preds, zero_division=0))
        prs.append(average_precision_score(y_train[va_idx], probs))
        rocs.append(roc_auc_score(y_train[va_idx], probs))

    cv_rows.append(
        {
            "approach": label,
            "precision_mean": round(float(np.mean(precs)), 4),
            "recall_mean": round(float(np.mean(recs)), 4),
            "f1_mean": round(float(np.mean(f1s)), 4),
            "pr_auc_mean": round(float(np.mean(prs)), 4),
            "pr_auc_std": round(float(np.std(prs, ddof=1)), 4),
            "roc_auc_mean": round(float(np.mean(rocs)), 4),
        }
    )

cv_table = pd.DataFrame(cv_rows)
ranked = cv_table.sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
best_row = ranked.iloc[0]
second_row = ranked.iloc[1]
gap = float(best_row["pr_auc_mean"] - second_row["pr_auc_mean"])
near_tie = gap < float(best_row["pr_auc_std"])

print("\nTask 12 CV comparison:\n", cv_table.to_string(index=False))
print(
    f"Best by PR-AUC: {best_row['approach']} ({best_row['pr_auc_mean']:.4f} +/- {best_row['pr_auc_std']:.4f}) | Near-tie: {near_tie}"
)

note_lr = (
    "A predicted probability estimates how likely an order is to cancel, whereas the class prediction at threshold 0.5 converts that probability "
    "into a binary 0 or 1 label. Because cancellations are rare (~6.5%), few orders reach 0.5 under default logistic regression, giving high precision "
    "(0.6500) but very low recall (0.0828); setting class_weight='balanced' increases the penalty for missed positives, raising recall to 0.7261 and F1 to "
    "0.2664 at the expense of more false positives (precision 0.1631)."
)

tie_text = (
    f"The difference between {best_row['approach']} ({best_row['pr_auc_mean']:.4f} +/- {best_row['pr_auc_std']:.4f}) and "
    f"{second_row['approach']} ({second_row['pr_auc_mean']:.4f} +/- {second_row['pr_auc_std']:.4f}) is {gap:.4f}, which is less than one "
    f"fold standard deviation ({best_row['pr_auc_std']:.4f}), making this a near-tie—yet we still select {best_row['approach']} by the stated highest-mean-PR-AUC rule."
    if near_tie
    else f"{best_row['approach']} leads {second_row['approach']} by {gap:.4f} PR-AUC (exceeding its fold standard deviation of {best_row['pr_auc_std']:.4f})."
)

note_cv = (
    f"SMOTE runs strictly inside each training fold via imblearn.pipeline.Pipeline so synthetic minority examples never leak into the validation fold "
    f"and inflate validation scores. {tie_text}"
)

sections = [
    "## Task 11: logistic regression (default vs. class-weighted)\n\n"
    + lr_summary.to_markdown(index=False)
    + "\n\nFive test orders (predicted probability vs. 0.5 threshold class prediction):\n\n"
    + sample_5.to_markdown(index=False)
    + "\n\n"
    + note_lr,
    "## Task 12: stratified 5-fold cross-validation across five approaches\n\n"
    + cv_table.to_markdown(index=False)
    + "\n\n"
    + note_cv,
]
write_from_marker(MARKER, sections, PATH)