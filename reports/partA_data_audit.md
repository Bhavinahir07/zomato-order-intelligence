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

<!-- ANALYSIS -->

## Delivery time and cancellation by city and weather (training set)

| city      | weather    |   mean_delivery_min |   orders |   cancel_rate |
|:----------|:-----------|--------------------:|---------:|--------------:|
| Bengaluru | clear      |              51.683 |     1332 |         0.059 |
| Bengaluru | heavy_rain |              65.616 |      140 |         0.164 |
| Bengaluru | rain       |              57.988 |      420 |         0.052 |
| Delhi     | clear      |              51.388 |     1304 |         0.052 |
| Delhi     | heavy_rain |              64.714 |      149 |         0.134 |
| Delhi     | rain       |              57.213 |      409 |         0.046 |
| Hyderabad | clear      |              51.418 |     1249 |         0.057 |
| Hyderabad | heavy_rain |              65.839 |      119 |         0.118 |
| Hyderabad | rain       |              56.65  |      365 |         0.063 |
| Mumbai    | clear      |              51.495 |     1502 |         0.073 |
| Mumbai    | heavy_rain |              64.611 |      186 |         0.134 |
| Mumbai    | rain       |              58.15  |      431 |         0.074 |
| Pune      | clear      |              51.621 |     1372 |         0.051 |
| Pune      | heavy_rain |              67.694 |      162 |         0.16  |
| Pune      | rain       |              57.215 |      428 |         0.056 |

## Share of orders with delivery time above 60 minutes, by city (training set)

| city      |   pct_over_60_min |
|:----------|------------------:|
| Bengaluru |             30.29 |
| Delhi     |             30.72 |
| Hyderabad |             29.2  |
| Mumbai    |             30.11 |
| Pune      |             30.02 |

## NumPy check: mean delivery time by city (rows) and weather (columns)

|           |   clear |   rain |   heavy_rain |
|:----------|--------:|-------:|-------------:|
| Bengaluru |  51.683 | 57.988 |       65.616 |
| Delhi     |  51.388 | 57.213 |       64.714 |
| Hyderabad |  51.418 | 56.65  |       65.839 |
| Mumbai    |  51.495 | 58.15  |       64.611 |
| Pune      |  51.621 | 57.215 |       67.694 |

Maximum absolute difference to the pandas results: 1.07e-13
