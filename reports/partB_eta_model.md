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
