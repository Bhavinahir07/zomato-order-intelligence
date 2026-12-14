# Part B, Stage 3 — Neural-network challenger in PyTorch

<!-- NEURAL CHALLENGER -->

## Task 17 & 18: architecture, parameter count and loss setup

- Preprocessed input features: `30` (fitted strictly on the 80% stratified sub-training split, seed 42).
- Architecture: `30 -> 64 -> BatchNorm1d(64) -> ReLU -> 32 -> BatchNorm1d(32) -> ReLU -> 1` (Kaiming/He normal initialisation on linear weights, zero biases; no BatchNorm or ReLU after output).
- Parameter count by formula: `(30*64 + 64) + (2*64) + (64*32 + 32) + (2*32) + (32*1 + 1) = 4289`.
- Parameter count via `sum(p.numel() for p in model.parameters())`: `4289` (assertion passed).
- Loss & optimiser: `BCEWithLogitsLoss(pos_weight=14.2774)` with `Adam(lr=0.001)`.

## Task 19 & 20: training loop, scheduler and early stopping

Trained with `DataLoader(batch_size=256, shuffle=True)`, `ReduceLROnPlateau(factor=0.5, patience=3)`, and early stopping (`patience=8`, cap `60` epochs) on validation PR-AUC. Best weights saved at epoch `7` (val PR-AUC `0.2699`) to `models/cancel_mlp.pt` and reload assertion passed within `1e-6`.

|   epoch |   train_loss |   val_pr_auc |     lr |
|--------:|-------------:|-------------:|-------:|
|       1 |       1.2303 |       0.2062 | 0.001  |
|       2 |       1.1237 |       0.2387 | 0.001  |
|       3 |       1.0753 |       0.2462 | 0.001  |
|       4 |       1.0525 |       0.255  | 0.001  |
|       5 |       1.0283 |       0.2601 | 0.001  |
|       6 |       1.01   |       0.2643 | 0.001  |
|       7 |       0.9887 |       0.2699 | 0.001  |
|       8 |       0.9759 |       0.2651 | 0.001  |
|       9 |       0.9585 |       0.2651 | 0.001  |
|      10 |       0.947  |       0.2629 | 0.001  |
|      11 |       0.9395 |       0.2619 | 0.001  |
|      12 |       0.921  |       0.2602 | 0.0005 |
|      13 |       0.9093 |       0.2639 | 0.0005 |
|      14 |       0.9099 |       0.257  | 0.0005 |
|      15 |       0.9001 |       0.2563 | 0.0005 |

## Task 21: test-set comparison and deployment recommendation

| model                             |   threshold |   pr_auc |   recall |   precision |   cost_per_1000 |
|:----------------------------------|------------:|---------:|---------:|------------:|----------------:|
| Stage 2 Best (LogisticRegression) |        0.13 |   0.3345 |   0.5159 |      0.2588 |          5267.6 |
| Stage 3 Challenger (PyTorch MLP)  |        0.61 |   0.2894 |   0.5478 |      0.1959 |          5775.5 |

Recommend serving the Stage 2 LogisticRegression model (threshold 0.13) rather than the PyTorch MLP challenger. On the test set, LogisticRegression achieves stronger PR-AUC (0.3345 vs. 0.2894) and precision (0.2588 vs. 0.1959), outperforming the MLP's slightly higher recall (0.5478 vs. 0.5159 at threshold 0.61). Crucially, LogisticRegression delivers a lower operating cost of 5,267.6 INR per 1,000 orders compared to 5,775.5 INR per 1,000 orders for the MLP, saving 507.9 INR per 1,000 orders. It is also far simpler to maintain and inspect than a neural network, whereas operations teams can pair it with the Stage 2 tree/SHAP insights for clear order-level explanations.
