# Part D Task 1 — Triage Results (100 Sampled Tickets, seed=42)

- **Zero-Shot:** Accuracy = `86.00%`, Invalid Rate = `0.00%`, Time = `1915.4s`

- **Few-Shot:** Accuracy = `89.00%`, Invalid Rate = `0.00%`, Time = `3034.7s`

### Zero-Shot Confusion Matrix
| Actual \ Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---|---|---|---|---|---|
| **account** | 11 | 2 | 0 | 0 | 0 | 0 |
| **delivery_delay** | 0 | 18 | 0 | 0 | 0 | 0 |
| **food_quality** | 0 | 0 | 10 | 0 | 0 | 5 |
| **payment_failure** | 0 | 0 | 0 | 23 | 0 | 0 |
| **refund** | 0 | 0 | 0 | 0 | 13 | 0 |
| **wrong_item** | 0 | 7 | 0 | 0 | 0 | 11 |

### Few-Shot Confusion Matrix
| Actual \ Predicted | account | delivery_delay | food_quality | payment_failure | refund | wrong_item |
|---|---|---|---|---|---|---|
| **account** | 12 | 1 | 0 | 0 | 0 | 0 |
| **delivery_delay** | 0 | 18 | 0 | 0 | 0 | 0 |
| **food_quality** | 0 | 1 | 10 | 0 | 0 | 4 |
| **payment_failure** | 0 | 0 | 0 | 23 | 0 | 0 |
| **refund** | 0 | 0 | 0 | 0 | 13 | 0 |
| **wrong_item** | 0 | 5 | 0 | 0 | 0 | 13 |