# Model card: ETA model

## Intended use
Estimate the delivery time in minutes of an order when it is placed, to show an expected arrival time to the customer and to help plan rider load. Version `eta-1.0`, model type `ElasticNet` inside the saved pipeline `models/eta_pipeline.joblib`. It is not meant to evaluate or pay riders.

## Training data
`data/train.csv`, 9568 orders from the generated data set (`data/generate_data.py`); target `delivery_time_min`. Inputs: 14 numeric features (distance_km, rider_load, items, order_value_inr, promo_used, hour, is_peak, hour_sin, hour_cos, restaurant_freq, dist_x_rain, rating, avg_prep_min, price_tier) and 5 categorical features (weather, city, cuisine, payment_mode, distance_band), all built by `build_features` inside the pipeline. `prep_time_min` is not an input.

## Metrics
| Measure | Value |
|---|---|
| Test RMSE (minutes) | 5.58 |
| Test MAE (minutes) | 4.14 |
| Baseline RMSE (predict the training mean) | 14.75 |

Metrics by segment (city):

| City | Orders | RMSE | MAE |
|---|---|---|---|
| Bengaluru | 518 | 5.29 | 4.11 |
| Delhi | 450 | 5.48 | 4.03 |
| Hyderabad | 426 | 5.42 | 3.85 |
| Mumbai | 525 | 5.42 | 4.09 |
| Pune | 473 | 6.24 | 4.62 |

## Limitations
The data are generated, so real traffic, festivals and kitchen delays are missing. Weather has only three values and a few orders have no weather (the API refuses such requests). Accuracy can differ by city and drops for rare restaurants because their order frequency is small. The drift check in `mlops/drift.py` must be watched: a clear shift in distance or weather makes the estimates unreliable.

## Ethical considerations
A wrong estimate changes what the customer expects, so the service should show a range or a safety margin rather than a promise. The model must not be used to blame or penalise individual riders, and no personal identifiers are model inputs or are written to logs.
