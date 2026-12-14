<!-- ETA SETUP -->

# Part B, Stage 1 - Delivery-time (ETA) regression model

## Task 1: problem framing

| item                          | value                                                                              |
|:------------------------------|:-----------------------------------------------------------------------------------|
| target                        | delivery_time_min                                                                  |
| problem type                  | regression                                                                         |
| success metric                | RMSE, in minutes                                                                   |
| baseline                      | predict the training-set mean (53.92 minutes) for every order                      |
| baseline RMSE on the test set | 14.750 minutes                                                                     |
| success criterion             | final test RMSE of at most 10.325 minutes (at least 30 percent below the baseline) |

Framing ETA as a regression task in minutes means RMSE measures how far off a typical delivery estimate is from actual delivery time, against a constant-mean baseline of 53.917 min (test RMSE 14.750 min) and a target cap of 10.325 min (at least 30% below baseline); the test set is held out and evaluated only once at the end.

## Task 2: features, pipeline and leakage register

The first step of every saved pipeline is build_features, wrapped as FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts}). The restaurant counts are computed once from the training set and use no target, so computing them on the whole training set is acceptable. Imputation, scaling and one-hot encoding are fitted on training data only. The linear models use OneHotEncoder(drop='first', handle_unknown='ignore'); tree models keep the full encoding.

| feature            | built from                                                               |
|:-------------------|:-------------------------------------------------------------------------|
| hour, is_peak      | order time; peak means 19:00 to 21:59                                    |
| hour_sin, hour_cos | hour on a 24-hour circle                                                 |
| restaurant_freq    | number of training orders of the restaurant                              |
| dist_x_rain        | distance_km times a rain-or-heavy-rain flag (interaction)                |
| distance_band      | distance_km cut at 3 km and 6 km: short, medium, long                    |
| restaurant columns | rating, avg_prep_min, price_tier and cuisine joined from restaurants.csv |

Full-rank check for the linear design matrix: 31 columns including the intercept, matrix rank 31.

### Leakage register

| column            | used as feature   | reason                                                                                                                                            |
|:------------------|:------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------|
| order_id          | no                | row identifier only; carries no generalizable signal for delivery time                                                                            |
| customer_id       | no                | identifier only; customer-level attributes are not used for ETA prediction here                                                                   |
| restaurant_id     | no                | used to join restaurant features and compute training frequency rather than kept as a raw ID                                                      |
| order_ts          | no                | raw timestamp string; converted into hour, cyclical hour features, and peak-hour indicator                                                        |
| prep_time_min     | no                | excluded because actual order kitchen time is only known after the kitchen finishes, not when the estimate is shown; avg_prep_min is used instead |
| delivery_time_min | no                | target variable (ETA); excluded from inputs to prevent target leakage                                                                             |
| cancelled         | no                | outcome of the order, known only after the order ends rather than at estimate time                                                                |
| refund_issued     | no                | recorded after order completion/outcome; excluded due to post-outcome leakage                                                                     |
| rider_load        | yes               | kept because dispatch knows active rider load before the estimate is shown and it directly impacts delivery time                                  |

<!-- ETA LINEAR -->

## Task 3: linear and distance-based models

Linear regression: 5-fold cross-validated RMSE 5.420 (standard deviation 0.168), RMSE on the ETA validation split 5.423.

Baseline categories of the one-hot encoding (drop='first'): weather: clear, city: Bengaluru, cuisine: Biryani, payment_mode: card, distance_band: long.

Three largest coefficients by absolute value:

| feature                 |   coefficient | meaning                                                            |
|:------------------------|--------------:|:-------------------------------------------------------------------|
| cat__weather_heavy_rain |        14.038 | +14.04 min compared with the baseline category clear of weather    |
| num__distance_km        |        11.254 | +11.25 min per 1 standard deviation (+4.150 min per original unit) |
| cat__weather_rain       |         5.979 | +5.98 min compared with the baseline category clear of weather     |

The three largest linear coefficients by magnitude are cat__weather_heavy_rain (+14.038 min: +14.04 min compared with the baseline category clear of weather); num__distance_km (+11.254 min: +11.25 min per 1 standard deviation (+4.150 min per original unit)); cat__weather_rain (+5.979 min: +5.98 min compared with the baseline category clear of weather). Each one-hot dummy shows the difference in minutes relative to its dropped baseline category rather than a standalone effect.

### k-nearest neighbours, 5-fold cross-validation over odd k from 3 to 31

|   k |   cv_rmse_mean |   cv_rmse_std |
|----:|---------------:|--------------:|
|   3 |          8.199 |         0.21  |
|   5 |          7.727 |         0.234 |
|   7 |          7.55  |         0.257 |
|   9 |          7.472 |         0.264 |
|  11 |          7.419 |         0.257 |
|  13 |          7.394 |         0.253 |
|  15 |          7.389 |         0.261 |
|  17 |          7.383 |         0.253 |
|  19 |          7.407 |         0.251 |
|  21 |          7.427 |         0.251 |
|  23 |          7.436 |         0.26  |
|  25 |          7.451 |         0.253 |
|  27 |          7.454 |         0.254 |
|  29 |          7.469 |         0.253 |
|  31 |          7.482 |         0.25  |

Best k: 17 (lowest mean cross-validated RMSE).

Across odd values of k from 3 to 31, k = 17 achieves the lowest 5-fold cross-validated RMSE; very small k can chase local noise, while larger k smooths over sharper local distance and weather shifts.

## Task 4: regularisation

Penalty strength chosen by 5-fold cross-validation on a logarithmic grid.

### Ridge

|     alpha |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|----------:|---------------:|--------------:|-----------:|
|    0.01   |         5.4199 |        0.1683 |     5.4231 |
|    0.0316 |         5.4199 |        0.1683 |     5.4231 |
|    0.1    |         5.4199 |        0.1683 |     5.423  |
|    0.3162 |         5.4199 |        0.1683 |     5.4229 |
|    1      |         5.4198 |        0.1683 |     5.4225 |
|    3.1623 |         5.4199 |        0.1684 |     5.4213 |
|   10      |         5.4207 |        0.1688 |     5.4184 |
|   31.6228 |         5.4292 |        0.1699 |     5.4165 |
|  100      |         5.4826 |        0.1735 |     5.4463 |
|  316.228  |         5.6626 |        0.1797 |     5.5907 |
| 1000      |         6.0199 |        0.1873 |     5.9092 |

Chosen alpha: 1.

### Lasso

|   alpha |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|--------:|---------------:|--------------:|-----------:|
|  0.0001 |         5.4198 |        0.1683 |     5.4229 |
|  0.0003 |         5.4195 |        0.1683 |     5.4226 |
|  0.001  |         5.4189 |        0.1683 |     5.4216 |
|  0.0032 |         5.4174 |        0.1682 |     5.419  |
|  0.01   |         5.4154 |        0.1685 |     5.4144 |
|  0.0316 |         5.4184 |        0.1689 |     5.4068 |
|  0.1    |         5.4606 |        0.1707 |     5.4264 |
|  0.3162 |         5.7786 |        0.1742 |     5.7112 |
|  1      |         6.4877 |        0.1658 |     6.4518 |

Chosen alpha: 0.01.

### ElasticNet (l1_ratio 0.5)

|   alpha |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|--------:|---------------:|--------------:|-----------:|
|  0.0001 |         5.4198 |        0.1683 |     5.4228 |
|  0.0003 |         5.4197 |        0.1683 |     5.4221 |
|  0.001  |         5.4194 |        0.1684 |     5.4203 |
|  0.0032 |         5.4203 |        0.1688 |     5.4164 |
|  0.01   |         5.4329 |        0.1698 |     5.4155 |
|  0.0316 |         5.5099 |        0.1742 |     5.4646 |
|  0.1    |         5.7472 |        0.1801 |     5.6657 |
|  0.3162 |         6.2327 |        0.1871 |     6.1191 |
|  1      |         7.6057 |        0.2066 |     7.4653 |

Chosen alpha: 0.001.

### Lasso zeros

At the chosen alpha Lasso sets 12 of 30 coefficients exactly to zero: num__items, num__hour, num__hour_sin, num__restaurant_freq, num__rating, cat__city_Delhi, cat__city_Mumbai, cat__city_Pune, cat__cuisine_Pizza, cat__payment_mode_cod, cat__payment_mode_wallet, cat__distance_band_short.

At alpha = 0.01, Lasso sets 12 coefficients (num__items, num__hour, num__hour_sin, num__restaurant_freq, num__rating, cat__city_Delhi, cat__city_Mumbai, cat__city_Pune, cat__cuisine_Pizza, cat__payment_mode_cod, cat__payment_mode_wallet, cat__distance_band_short) to exactly zero. For a zeroed dummy this means no difference from its baseline category, and for a zeroed numeric feature it means the other features already carry its information. Lasso uses an L1 penalty with a sharp corner at zero, which can push weak weights to exactly zero, whereas Ridge uses an L2 penalty whose push gets smaller as a weight gets smaller, so it shrinks weights toward zero but in practice never makes them exactly zero.

<!-- ETA TREES -->

## Task 5: tree ensembles

All fits below use the one ETA validation split: an 80/20 random split of the training set, seed 42.

| model                 |   cv_rmse_mean |   cv_rmse_std |   validation_rmse |   validation_r2 |
|:----------------------|---------------:|--------------:|------------------:|----------------:|
| RandomForestRegressor |         5.8482 |        0.166  |            5.7942 |          0.836  |
| XGBRegressor          |         5.5437 |        0.1816 |            5.5158 |          0.8514 |

### Random forest

200 trees, min_samples_leaf 5. Out-of-bag R2: 0.8372. R2 on the 20 percent validation split: 0.8360.

The out-of-bag R² (0.8372) and the validation-split R² (0.8360) are very close, so the forest shows no sign of overfitting and the out-of-bag score is a trustworthy preview of held-out performance.

### XGBoost

learning rate 0.05, max depth 4, early stopping with patience 50 on the validation split. Best iteration: 164 (so 165 trees). Validation RMSE 5.516. Early stopping is used only for this single fit; the cross-validated run uses a fixed number of trees.

Early stopping selected best iteration 164 (165 boosting rounds), reaching a validation RMSE of 5.516 minutes (validation R² 0.8514). Early stopping is used only for this single fit: inside cross-validation the folds have no separate validation set for it, and stopping on the held-out fold itself would make the score look better than it is, so the cross-validated run uses the fixed tree count found here.

### Five most important features of the random forest

|   rank | impurity importance       | permutation importance (drop in R2)   |
|-------:|:--------------------------|:--------------------------------------|
|      1 | num__distance_km (0.667)  | num__distance_km (1.031)              |
|      2 | num__avg_prep_min (0.129) | num__avg_prep_min (0.204)             |
|      3 | num__dist_x_rain (0.057)  | num__dist_x_rain (0.088)              |
|      4 | num__rider_load (0.030)   | num__rider_load (0.044)               |
|      5 | num__is_peak (0.024)      | num__is_peak (0.043)                  |

Top 5 by impurity: num__distance_km (0.667), num__avg_prep_min (0.129), num__dist_x_rain (0.057), num__rider_load (0.030), num__is_peak (0.024); top 5 by validation permutation drop in R²: num__distance_km (1.031), num__avg_prep_min (0.204), num__dist_x_rain (0.088), num__rider_load (0.044), num__is_peak (0.043). The two rankings can disagree because impurity reflects split gain on training data (which can favour continuous or high-cardinality features), whereas permutation importance measures the validation R² lost when a feature is shuffled. In this run both lists name the same five features in the same order.

<!-- ETA TUNING -->

## Task 6: tuning, validation protocol and the final model

Nothing was chosen with the test set. Every choice below uses 5-fold cross-validation on the training set (shuffled, seed 42) and the ETA validation split. The test set is used once, for the FINAL row of the experiment log.

ElasticNet grid search across 15 combinations reached a best 5-fold CV RMSE of 5.4173 minutes ({'alpha': 0.01, 'l1_ratio': 0.9}), while 20 sampled XGBoost configurations reached a best 5-fold CV RMSE of 5.5128 minutes ({'colsample_bytree': 0.94, 'learning_rate': 0.0563, 'max_depth': 2, 'min_child_weight': 7, 'n_estimators': 506, 'subsample': 0.8675}), comparing a regularised linear model against non-linear gradient-boosted trees without touching the test set.

### Exhaustive grid search: ElasticNet, 15 combinations

|   candidate |   alpha |   l1_ratio |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|------------:|--------:|-----------:|---------------:|--------------:|-----------:|
|           1 |  0.0003 |        0.1 |         5.4198 |        0.1684 |     5.4218 |
|           2 |  0.0003 |        0.5 |         5.4197 |        0.1683 |     5.4222 |
|           3 |  0.0003 |        0.9 |         5.4196 |        0.1683 |     5.4225 |
|           4 |  0.001  |        0.1 |         5.4201 |        0.1686 |     5.4195 |
|           5 |  0.001  |        0.5 |         5.4194 |        0.1684 |     5.4203 |
|           6 |  0.001  |        0.9 |         5.419  |        0.1683 |     5.4213 |
|           7 |  0.003  |        0.1 |         5.4238 |        0.1693 |     5.416  |
|           8 |  0.003  |        0.5 |         5.4201 |        0.1688 |     5.4166 |
|           9 |  0.003  |        0.9 |         5.4178 |        0.1683 |     5.4184 |
|          10 |  0.01   |        0.1 |         5.4556 |        0.1719 |     5.4284 |
|          11 |  0.01   |        0.5 |         5.4329 |        0.1698 |     5.4155 |
|          12 |  0.01   |        0.9 |         5.4173 |        0.1687 |     5.4125 |
|          13 |  0.03   |        0.1 |         5.5789 |        0.1774 |     5.5206 |
|          14 |  0.03   |        0.5 |         5.5035 |        0.1739 |     5.4597 |
|          15 |  0.03   |        0.9 |         5.4299 |        0.1698 |     5.4099 |

### Randomised search: XGBoost, 20 sampled configurations

|   candidate |   colsample_bytree |   learning_rate |   max_depth |   min_child_weight |   n_estimators |   subsample |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|------------:|-------------------:|----------------:|------------:|-------------------:|---------------:|------------:|---------------:|--------------:|-----------:|
|           1 |             0.7498 |          0.1785 |           4 |                  8 |            288 |      0.8387 |         5.7756 |        0.1911 |     5.7838 |
|           2 |             0.7783 |          0.0252 |           4 |                  8 |            472 |      0.8404 |         5.5428 |        0.1808 |     5.5101 |
|           3 |             0.8832 |          0.021  |           3 |                  8 |            591 |      0.9754 |         5.5251 |        0.1757 |     5.5088 |
|           4 |             0.6003 |          0.1964 |           2 |                  6 |            352 |      0.7728 |         5.5693 |        0.194  |     5.5457 |
|           5 |             0.7165 |          0.0818 |           3 |                  3 |            463 |      0.8057 |         5.5832 |        0.186  |     5.5593 |
|           6 |             0.837  |          0.0223 |           4 |                  7 |            120 |      0.7802 |         6.2179 |        0.2081 |     6.1441 |
|           7 |             0.6053 |          0.1751 |           3 |                  9 |            445 |      0.6391 |         5.7012 |        0.1908 |     5.6704 |
|           8 |             0.8737 |          0.0551 |           5 |                  8 |            530 |      0.6693 |         5.712  |        0.1721 |     5.6992 |
|           9 |             0.7564 |          0.0304 |           5 |                  2 |            489 |      0.6832 |         5.5921 |        0.1768 |     5.5536 |
|          10 |             0.8271 |          0.0215 |           3 |                  2 |            301 |      0.9579 |         5.6319 |        0.1911 |     5.5843 |
|          11 |             0.8392 |          0.1671 |           5 |                  9 |            289 |      0.7301 |         5.9467 |        0.1692 |     5.8822 |
|          12 |             0.7555 |          0.0374 |           6 |                  8 |            509 |      0.9861 |         5.6852 |        0.1794 |     5.6622 |
|          13 |             0.8428 |          0.0378 |           6 |                  1 |            444 |      0.9948 |         5.688  |        0.1582 |     5.6647 |
|          14 |             0.9089 |          0.0316 |           4 |                  3 |            180 |      0.8845 |         5.5842 |        0.1847 |     5.5345 |
|          15 |             0.9161 |          0.0807 |           3 |                  7 |            140 |      0.966  |         5.5526 |        0.1874 |     5.5237 |
|          16 |             0.94   |          0.0563 |           2 |                  7 |            506 |      0.8675 |         5.5128 |        0.1816 |     5.4949 |
|          17 |             0.8664 |          0.078  |           4 |                  3 |            548 |      0.7532 |         5.7108 |        0.1764 |     5.7088 |
|          18 |             0.9887 |          0.1412 |           6 |                  7 |            354 |      0.7024 |         6.0761 |        0.1492 |     6.0584 |
|          19 |             0.6162 |          0.1027 |           3 |                  3 |            162 |      0.9583 |         5.5422 |        0.1764 |     5.504  |
|          20 |             0.7901 |          0.0732 |           5 |                  5 |            506 |      0.8418 |         5.7627 |        0.1682 |     5.7568 |

### Final model

| item                             | value                                          |
|:---------------------------------|:-----------------------------------------------|
| chosen model                     | ElasticNet (grid search)                       |
| chosen settings                  | {'model__alpha': 0.01, 'model__l1_ratio': 0.9} |
| cross-validated RMSE (5-fold)    | 5.417                                          |
| RMSE on the ETA validation split | 5.413                                          |
| baseline test RMSE               | 14.750                                         |
| FINAL test RMSE                  | 5.576                                          |
| FINAL test MAE                   | 4.144                                          |
| FINAL test R2                    | 0.8571                                         |
| reduction against the baseline   | 62.2 percent                                   |
| 30 percent target met            | yes                                            |

Of the two tuned finalists, ElasticNet (grid search) had the lower cross-validated RMSE (5.417 min; validation split RMSE 5.413 min) and recorded a final test RMSE of 5.576 minutes (MAE 4.144 min, R² 0.8571), which meets the target of at least a 30% reduction (a 62.2% reduction against the baseline test RMSE of 14.750 minutes); test metrics were computed once on the held-out test set for this FINAL entry.

## Task 8: saved artefact

File: models/eta_pipeline.joblib, size 0.00 MB (limit 25 MB), saved with joblib compress=3.

SHA-256: 968319fd117e977d85801019b3a561de4c391db7045c336e11b17a644adbfed9

The file was reloaded and predicted five rows of data/test.csv with the same values as the in-memory model. A model file must never be loaded from an untrusted source, because loading it can run arbitrary code.

<!-- ETA RESIDUALS -->

## Task 7: residual and segment analysis

Test-set residuals (actual minus predicted): mean +0.007 min, standard deviation 5.578 min, RMSE 5.576 min.

Distance bands: short up to 3 km, medium over 3 to 6 km, long over 6 km (the same cut points as the distance_band feature). Orders with a missing distance fall in no band and are reported in their own row.

### By city

| city      |   orders |   rmse_min |   residual_mean |   residual_sd |
|:----------|---------:|-----------:|----------------:|--------------:|
| Bengaluru |      518 |      5.288 |           0.017 |         5.293 |
| Delhi     |      450 |      5.479 |           0.157 |         5.483 |
| Hyderabad |      426 |      5.42  |          -0.074 |         5.426 |
| Mumbai    |      525 |      5.423 |           0.192 |         5.424 |
| Pune      |      473 |      6.243 |          -0.282 |         6.243 |

### By distance band

| distance_band               |   orders |   rmse_min |   residual_mean |   residual_sd |
|:----------------------------|---------:|-----------:|----------------:|--------------:|
| short (up to 3.0 km)        |      950 |      4.35  |          -0.051 |         4.352 |
| medium (over 3.0 to 6.0 km) |      866 |      4.944 |          -0.071 |         4.947 |
| long (over 6.0 km)          |      485 |      5.919 |          -0.047 |         5.925 |
| distance missing            |       91 |     14.158 |           1.629 |        14.142 |

On the test set the residual mean is +0.007 min, the standard deviation is 5.578 min and the RMSE is 5.576 min. The residual standard deviation rises from 4.35 min on short trips to 5.92 min on long trips. The weakest distance segment is 'distance missing' (RMSE 14.16 min) and the weakest city is Pune (RMSE 6.24 min). In business terms, a typical delivery estimate is off by roughly 5.58 minutes, and Error spread widens with distance as residual SD rises from 4.35 min on short trips to 5.92 min on long trips, so displaying a wider ETA window or range on longer deliveries is more honest than a single fixed-width point number. As for limitations, the model is least reliable in 'distance missing' (RMSE 14.16 min, with Pune highest among cities at 6.24 min) where trip variability is harder to capture. In addition, because it relies on historical tabular features and imputed inputs, it can miss sudden real-time traffic or kitchen spikes.
