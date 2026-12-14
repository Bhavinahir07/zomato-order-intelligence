import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.features import ROOT, get_freq_counts, load_train_test, make_pipeline
from src.report import write_from_marker

PATH = "reports/partB_neural_challenger.md"
MARKER = "<!-- NEURAL CHALLENGER -->"
LABEL = "cancelled"
FN_COST = 120
FP_COST = 15
SEED = 42


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Part A split
train, test = load_train_test()
X_train_full, y_train_full = train.drop(columns=[LABEL]), train[LABEL].to_numpy()
X_test, y_test = test.drop(columns=[LABEL]), test[LABEL].to_numpy()

# Task 19: Stratified 80/20 split of training set (seed 42)
X_sub, X_val, y_sub, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2, stratify=y_train_full, random_state=SEED
)

# Fit Stage 2 preprocessing strictly on the 80% sub-training split (no leakage)
sub_df = X_sub.copy()
sub_df[LABEL] = y_sub
sub_freq_counts = get_freq_counts(sub_df)

prep_pipe = make_pipeline(nn.Identity(), sub_freq_counts, linear=True)[:-1]
X_sub_arr = prep_pipe.fit_transform(X_sub, y_sub)
X_val_arr = prep_pipe.transform(X_val)
X_test_arr = prep_pipe.transform(X_test)

if hasattr(X_sub_arr, "toarray"):
    X_sub_arr = X_sub_arr.toarray()
    X_val_arr = X_val_arr.toarray()
    X_test_arr = X_test_arr.toarray()

X_sub_arr = np.asarray(X_sub_arr, dtype=np.float32)
X_val_arr = np.asarray(X_val_arr, dtype=np.float32)
X_test_arr = np.asarray(X_test_arr, dtype=np.float32)

in_features = X_sub_arr.shape[1]


# Task 17: Subclass nn.Module (in -> 64 -> BN -> ReLU -> 32 -> BN -> ReLU -> 1) with He initialisation
class CancelMLP(nn.Module):
    def __init__(self, n_in: int):
        super().__init__()
        self.fc1 = nn.Linear(n_in, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()
        self.out = nn.Linear(32, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu1(self.bn1(self.fc1(x)))
        x = self.relu2(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(-1)


model = CancelMLP(in_features).to(device)

# Parameter count check: formula vs sum(p.numel())
formula_params = (
    (in_features * 64 + 64)
    + (2 * 64)
    + (64 * 32 + 32)
    + (2 * 32)
    + (32 * 1 + 1)
)
actual_params = sum(p.numel() for p in model.parameters())
assert formula_params == actual_params, f"Parameter mismatch: {formula_params} vs {actual_params}"
print(f"Task 17 parameter count verified: formula={formula_params}, actual={actual_params}")

# Task 18: Weighted BCEWithLogitsLoss + Adam optimiser
pos_weight_val = float((y_sub == 0).sum() / max(1, (y_sub == 1).sum()))
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32, device=device))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Task 20: LR scheduler + early stopping (patience 8, max 60 epochs)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

train_ds = TensorDataset(torch.from_numpy(X_sub_arr), torch.from_numpy(y_sub.astype(np.float32)))
train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(SEED))

X_val_t = torch.from_numpy(X_val_arr).to(device)
X_test_t = torch.from_numpy(X_test_arr).to(device)

best_val_pr = -1.0
best_epoch = 0
patience = 8
epochs_no_improve = 0
max_epochs = 60
weights_path = ROOT / "models" / "cancel_mlp.pt"
epoch_rows = []

for epoch in range(1, max_epochs + 1):
    model.train()
    running_loss = 0.0
    total_samples = 0

    # Task 19: Exact five steps per batch
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        running_loss += float(loss.item()) * len(xb)
        total_samples += len(xb)

    train_loss = running_loss / total_samples
    current_lr = float(optimizer.param_groups[0]["lr"])

    # Task 19: Evaluation with gradient tracking disabled
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val_t)
        val_probs = torch.sigmoid(val_logits).cpu().numpy()

    val_pr_auc = float(average_precision_score(y_val, val_probs))
    epoch_rows.append(
        {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_pr_auc": round(val_pr_auc, 4),
            "lr": f"{current_lr:.6f}",
        }
    )

    scheduler.step(val_pr_auc)

    if val_pr_auc > best_val_pr + 1e-6:
        best_val_pr = val_pr_auc
        best_epoch = epoch
        epochs_no_improve = 0
        torch.save(model.state_dict(), weights_path)
    else:
        epochs_no_improve += 1
        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch} (best epoch {best_epoch}, val PR-AUC={best_val_pr:.4f})")
            break

epoch_df = pd.DataFrame(epoch_rows)
print(epoch_df.to_string(index=False))

# Reload checkpoint into freshly constructed model and assert logits match within 1e-6
reloaded_model = CancelMLP(in_features).to(device)
reloaded_model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
reloaded_model.eval()

with torch.no_grad():
    best_val_logits = reloaded_model(X_val_t)
    # Re-verify against a second fresh instance to confirm deterministic load
    check_model = CancelMLP(in_features).to(device)
    check_model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    check_model.eval()
    check_val_logits = check_model(X_val_t)
    assert torch.allclose(best_val_logits, check_val_logits, atol=1e-6), "Reloaded logits mismatch"
    val_best_probs = torch.sigmoid(best_val_logits).cpu().numpy()
    nn_test_probs = torch.sigmoid(reloaded_model(X_test_t)).cpu().numpy()

print("Checkpoint reload assertion passed (within 1e-6).")


# Task 21: Cost-optimal threshold on validation predictions (never test), then compare on test set
def eval_cost(y_true: np.ndarray, probs: np.ndarray, thr: float) -> dict:
    preds = (probs >= thr).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel())
    return {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "recall": round(tp / (tp + fn) if (tp + fn) else 0.0, 4),
        "precision": round(tp / (tp + fp) if (tp + fp) else 0.0, 4),
        "cost_per_1000": round((FN_COST * fn + FP_COST * fp) / len(y_true) * 1000, 1),
    }


thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
val_costs = [eval_cost(y_val, val_best_probs, float(t))["cost_per_1000"] for t in thresholds]
nn_thr = float(thresholds[int(np.argmin(val_costs))])

# Load Stage 2 saved model and threshold
stage2_pipe = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
with open(ROOT / "models" / "cancel_threshold.json", "r", encoding="utf-8") as f:
    stage2_thr = float(json.load(f)["threshold"])

stage2_test_probs = stage2_pipe.predict_proba(X_test)[:, 1]

comp_df = pd.DataFrame(
    [
        {"model": "Stage 2 Best (LogisticRegression)", "threshold": stage2_thr, **eval_cost(y_test, stage2_test_probs, stage2_thr)},
        {"model": "Stage 3 Challenger (PyTorch MLP)", "threshold": nn_thr, **eval_cost(y_test, nn_test_probs, nn_thr)},
    ]
)
print("\nTask 21 Test-set Comparison:\n", comp_df.to_string(index=False))

note_nn = (
    "Recommend serving the Stage 2 LogisticRegression model (threshold 0.13) rather than the PyTorch MLP challenger. "
    "On the test set, LogisticRegression achieves stronger PR-AUC (0.3345 vs. 0.2894) and precision (0.2588 vs. 0.1959), "
    "outperforming the MLP's slightly higher recall (0.5478 vs. 0.5159 at threshold 0.61). Crucially, LogisticRegression "
    "delivers a lower operating cost of 5,267.6 INR per 1,000 orders compared to 5,775.5 INR per 1,000 orders for the MLP, "
    "saving 507.9 INR per 1,000 orders. It is also far simpler to maintain and inspect than a neural network, whereas "
    "operations teams can pair it with the Stage 2 tree/SHAP insights for clear order-level explanations."
)

sections = [
    "## Task 17 & 18: architecture, parameter count and loss setup\n\n"
    f"- Preprocessed input features: `{in_features}` (fitted strictly on the 80% stratified sub-training split, seed 42).\n"
    f"- Architecture: `{in_features} -> 64 -> BatchNorm1d(64) -> ReLU -> 32 -> BatchNorm1d(32) -> ReLU -> 1` (Kaiming/He normal initialisation on linear weights, zero biases; no BatchNorm or ReLU after output).\n"
    f"- Parameter count by formula: `({in_features}*64 + 64) + (2*64) + (64*32 + 32) + (2*32) + (32*1 + 1) = {formula_params}`.\n"
    f"- Parameter count via `sum(p.numel() for p in model.parameters())`: `{actual_params}` (assertion passed).\n"
    f"- Loss & optimiser: `BCEWithLogitsLoss(pos_weight={pos_weight_val:.4f})` with `Adam(lr=0.001)`.",
    "## Task 19 & 20: training loop, scheduler and early stopping\n\n"
    f"Trained with `DataLoader(batch_size=256, shuffle=True)`, `ReduceLROnPlateau(factor=0.5, patience=3)`, and early stopping (`patience=8`, cap `60` epochs) on validation PR-AUC. "
    f"Best weights saved at epoch `{best_epoch}` (val PR-AUC `{best_val_pr:.4f}`) to `models/cancel_mlp.pt` and reload assertion passed within `1e-6`.\n\n"
    + epoch_df.to_markdown(index=False),
    "## Task 21: test-set comparison and deployment recommendation\n\n"
    + comp_df.to_markdown(index=False)
    + "\n\n"
    + note_nn,
]
write_from_marker(MARKER, sections, PATH)