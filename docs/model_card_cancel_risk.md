# Model card: cancel-risk model

## Intended use
Score each new order with the probability that it will be cancelled, so that the service can send a proactive confirmation message or let a human agent call. Version `cancel-1.0`, model type `LogisticRegression` inside `models/cancel_pipeline.joblib`; flag threshold 0.13 saved in `models/cancel_threshold.json`. It must not be used to refuse an order, to block a customer or to change prices.

## Training data
`data/train.csv`, 9568 orders; target `cancelled` with a positive rate of 6.5%. The threshold was chosen on out-of-fold training probabilities from costs of INR 120 per missed cancellation and INR 15 per false alarm. Inputs are the same engineered features as the ETA model; leakage columns were audited in Part B.

## Metrics
| Measure | Value |
|---|---|
| Positive rate in test | 0.066 |
| PR-AUC | 0.334 |
| Recall at threshold 0.13 | 0.516 |
| Precision at threshold 0.13 | 0.259 |

Metrics by segment (city):

| City | Orders | Positives | Recall (TPR) | Precision |
|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.424 | 0.212 |
| Delhi | 450 | 25 | 0.440 | 0.224 |
| Hyderabad | 426 | 29 | 0.621 | 0.333 |
| Mumbai | 525 | 29 | 0.621 | 0.207 |
| Pune | 473 | 41 | 0.488 | 0.351 |

## Limitations
Cancellations are rare, so every city has few positives and the by-city numbers are noisy. Precision is low: most flagged orders would have been completed, which is accepted because a false alarm is cheap (INR 15) next to a missed cancellation (INR 120). The data are generated, and drift in distance or weather would break the calibration of the probabilities.

## Ethical considerations
A flag only triggers a message or a call, and the High band is decided by a human agent. Fairness across cities is reported in `reports/partE_serving_and_responsible_ai.md`. No personal identifiers are used by the model or stored in the logs, and the model must be rechecked after any retraining.
