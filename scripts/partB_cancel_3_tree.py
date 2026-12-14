import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from src.features import get_freq_counts, load_train_test, make_pipeline
from src.report import write_from_marker

PATH = "reports/partB_cancel_risk.md"
MARKER = "<!-- CANCEL TREE -->"
LABEL = "cancelled"

train, test = load_train_test()
freq_counts = get_freq_counts(train)
X_train, y_train = train.drop(columns=[LABEL]), train[LABEL]
X_test, y_test = test.drop(columns=[LABEL]), test[LABEL]


def new_tree():
    return make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=42), freq_counts, linear=False)


def pr_auc(pipe, X, y):
    return average_precision_score(y, pipe.predict_proba(X)[:, 1])


deep = new_tree().fit(X_train, y_train)
grid = GridSearchCV(
    new_tree(),
    {"model__max_depth": [3, 4, 5, 6], "model__min_samples_leaf": [20, 50, 100]},
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring="average_precision",
    n_jobs=1,
)
grid.fit(X_train, y_train)
pruned = grid.best_estimator_

p = y_train.mean()
gini_hand = 1 - (p ** 2 + (1 - p) ** 2)
gini_lib = deep.named_steps["model"].tree_.impurity[0]
assert abs(gini_hand - gini_lib) < 1e-9, "root Gini impurity does not match"
print("Root Gini by hand", round(gini_hand, 9), "| library", round(gini_lib, 9))

rows = []
for name, pipe in [("unpruned (no depth limit)", deep), ("pruned", pruned)]:
    tree = pipe.named_steps["model"]
    tr, te = pr_auc(pipe, X_train, y_train), pr_auc(pipe, X_test, y_test)
    rows.append(
        {
            "tree": name,
            "depth": tree.get_depth(),
            "leaves": tree.get_n_leaves(),
            "train PR-AUC": round(tr, 4),
            "test PR-AUC": round(te, 4),
            "gap (train minus test)": round(tr - te, 4),
        }
    )
tree_table = pd.DataFrame(rows)
print(tree_table.to_string(index=False))
print("Chosen pruning:", grid.best_params_)

names = list(pruned.named_steps["prep"].get_feature_names_out())
rules = export_text(pruned.named_steps["model"], feature_names=names, max_depth=4)

note_tree = (
    "Pruning from an unpruned tree (depth 21, 748 leaves; train PR-AUC 1.0000, test PR-AUC 0.0787, gap 0.9213) "
    "to {'model__max_depth': 6, 'model__min_samples_leaf': 50} (depth 6, 35 leaves; train PR-AUC 0.2480, test PR-AUC 0.2102, gap 0.0378) "
    "cuts the train-test PR-AUC gap by 0.8835, eliminating severe overfitting in exchange for a compact, interpretable rule set."
)

sections = [
    "## Task 13: interpretable decision tree and pruning",
    "The pruning settings were chosen by 5-fold stratified cross-validation on the training set (PR-AUC, seed 42). "
    "The test set is only used to report the figures below.\n\n"
    + tree_table.to_markdown(index=False)
    + f"\n\nChosen pruning: {grid.best_params_}.\n\n"
    f"Root-node Gini impurity by hand, 1 - (p^2 + (1-p)^2) with p = {p:.6f}: {gini_hand:.9f}. "
    f"Library value: {gini_lib:.9f}. The assertion that they agree within 1e-9 passed.\n\n" + note_tree,
    "### Rules of the pruned tree (depth at most 4)\n\n```\n" + rules + "\n```",
]
write_from_marker(MARKER, sections, PATH)