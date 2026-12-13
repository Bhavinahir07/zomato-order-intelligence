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
