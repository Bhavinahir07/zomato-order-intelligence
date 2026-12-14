# Part C — Customer segmentation, anomaly detection and restaurant recommendation

<!-- PART C INTELLIGENCE -->

## Task 22 & 23: K-means segmentation (K=2..7), profiles and PCA

|   K |    wcss |   dunn_index |
|----:|--------:|-------------:|
|   2 | 3587.04 |       0.174  |
|   3 |  900.64 |       0.3342 |
|   4 |  811.79 |       0.0108 |
|   5 |  741.75 |       0.0138 |
|   6 |  702.15 |       0.0282 |
|   7 |  667.21 |       0.0282 |

Selected `K=3` based on the WCSS drop/elbow and peak Dunn index (`0.3342`). Unscaled segment means, business names, and actions:

|   segment | business_name                       |   count |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share | recommended_action                                                                                |
|----------:|:------------------------------------|--------:|-----------------:|----------------------:|--------------:|-------------------:|:--------------------------------------------------------------------------------------------------|
|         0 | High-Ticket & Late-Night Orders     |     338 |             5.08 |                647.27 |         0.15  |              0.402 | Prioritise fast late-night rider availability and premium bundle upsells for high-value baskets.  |
|         1 | Casual / Low-Frequency Value Buyers |     842 |             3.06 |                280.62 |         0.101 |              0.054 | Send targeted second-order nudges and small-basket free-delivery perks to lift monthly frequency. |
|         2 | Deal-Driven Frequent Orders         |     620 |             9.01 |                421.31 |         0.451 |              0.097 | Cap blanket promo burn with targeted item-level offers and loyalty milestones to protect margin.  |

Components needed for >=95% variance: `3`.

| component   |   explained_variance_ratio |   cumulative_variance |
|:------------|---------------------------:|----------------------:|
| PC1         |                     0.5341 |                0.5341 |
| PC2         |                     0.4046 |                0.9387 |
| PC3         |                     0.0337 |                0.9724 |
| PC4         |                     0.0276 |                1      |

2D PCA centroids:

|   segment |     pc1 |     pc2 |
|----------:|--------:|--------:|
|         0 |  1.434  |  2.2305 |
|         1 | -1.5106 |  0.0398 |
|         2 |  1.2697 | -1.27   |

PCA captures linear variance directions and can compress non-linear cluster structure or obscure single-feature thresholds in two dimensions.

## Task 24 & 25: anomaly detection and sensitivity

| method                    |   flagged |   true_positives |   precision |   recall |     f1 |
|:--------------------------|----------:|-----------------:|------------:|---------:|-------:|
| Z-score (|z| > 3)         |       120 |              120 |      1      |    1     | 1      |
| IQR fence (1.5x IQR)      |       156 |              120 |      0.7692 |    1     | 0.8696 |
| IsolationForest (c=0.005) |        60 |               60 |      1      |    0.5   | 0.6667 |
| IsolationForest (c=0.01)  |       120 |              117 |      0.975  |    0.975 | 0.975  |
| IsolationForest (c=0.02)  |       240 |              120 |      0.5    |    1     | 0.6667 |

Deploy Isolation Forest (c=0.01) for multi-feature order anomaly screening as it balances high precision, recall, and F1 across basket size, value, distance, prep time, and rider load. Z-score (|z| > 3) can fail on strongly skewed distributions with many extreme values because large outliers inflate the sample mean and standard deviation (masking), shrinking z-scores of abnormal points; here order_value_inr is positively skewed with extreme high baskets, though injected anomalies are large enough to still trigger |z| > 3 alongside Isolation Forest.

## Task 26: item-based collaborative filtering

- Matrix sparsity: `0.9178` across `2996` users and `80` restaurants.
- 80/20 split (seed 42): global-mean baseline test RMSE `1.1751` vs. user-mean-centred item-item cosine CF test RMSE `1.0683`.
- Top-5 unrated restaurant recommendations per sample user (refit on full `interactions.csv`):
- User `1`: 71 (2.399), 58 (2.331), 56 (2.288), 46 (2.283), 6 (2.281)
- User `2`: 59 (4.239), 42 (4.198), 34 (4.151), 10 (4.096), 8 (4.094)
- User `3`: 72 (3.774), 63 (3.773), 41 (3.701), 24 (3.657), 13 (3.648)
- User `4`: 77 (3.879), 52 (3.843), 4 (3.790), 71 (3.784), 42 (3.783)
- User `5`: 8 (2.648), 68 (2.636), 70 (2.614), 4 (2.589), 5 (2.582)
