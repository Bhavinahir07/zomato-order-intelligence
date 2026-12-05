# Part A - Data audit

## Cleaning step log

| Step | Rows | Missing cells |
|---|---|---|
| 0. raw file | 12400 | 1245 |
| 1. remove duplicates | 12000 | 1200 |
| 2. standardise strings | 12000 | 1440 |
| 3. correct types | 12000 | 1440 |
| 4. remove impossible values | 11960 | 1437 |
| 5. train set after split and outlier flag | 9568 | 1148 |
| 5. test set after split and outlier flag | 2392 | 289 |
| 6. train set after imputation | 9568 | 0 |
| 6. test set after imputation | 2392 | 0 |

## Outlier flag (IQR rule, fences learned from the training set only)

Fences for order_value_inr: -589.00 to 2059.00. Flagged rows are kept.

| Set | Rows | Flagged outliers |
|---|---|---|
| train | 9568 | 124 |
| test | 2392 | 30 |

## Imputation values (learned from the training set only)

| Column | Fill value |
|---|---|
| distance_km | 3.56 |
| prep_time_min | 18.2 |
| rider_load | 2.0 |
| weather | clear |
