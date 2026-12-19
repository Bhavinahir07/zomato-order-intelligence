# Part E - Serving, MLOps, monitoring and responsible AI

<!-- DRIFT -->
## Drift detection

Reference: data/train.csv (9568 rows). Weather missing: 193 reference rows and 46 test rows.

### (a) Reference vs data/test.csv

| Feature | KS statistic | KS p-value | PSI | Bins used | Flag |
|---|---:|---:|---:|---:|---|
| items | 0.0080 | 0.9996 | 0.0009 | 6 | no drift |
| order_value_inr | 0.0133 | 0.8861 | 0.0018 | 10 | no drift |
| distance_km | 0.0142 | 0.8471 | 0.0025 | 10 | no drift |
| prep_time_min (not a model feature) | 0.0144 | 0.8324 | 0.0025 | 10 | no drift |
| rider_load | 0.0048 | 1 | 0.0007 | 5 | no drift |
| promo_used | 0.0080 | 0.9996 | 0.0000 | 1 | no drift |
| weather (categories incl. missing) | n/a | n/a | 0.0007 | 4 | no drift |

Shifted copy: distance_km + 4; heavy_rain raised from 184 to 598 of 2392 rows (414 rows relabelled, seed 42).

### (b) Reference vs shifted test set

| Feature | KS statistic | KS p-value | PSI | Bins used | Flag |
|---|---:|---:|---:|---:|---|
| items | 0.0080 | 0.9996 | 0.0009 | 6 | no drift |
| order_value_inr | 0.0133 | 0.8861 | 0.0018 | 10 | no drift |
| distance_km | 0.6178 | 3.409e-321 | 4.9036 | 10 | significant drift |
| prep_time_min (not a model feature) | 0.0144 | 0.8324 | 0.0025 | 10 | no drift |
| rider_load | 0.0048 | 1 | 0.0007 | 5 | no drift |
| promo_used | 0.0080 | 0.9996 | 0.0000 | 1 | no drift |
| weather (categories incl. missing) | n/a | n/a | 0.2326 | 4 | significant drift |

Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift.

Retraining rule: retrain and re-run all release gates when any model feature shows significant drift (PSI above 0.2) for two consecutive weekly checks, or when cancel-risk precision-recall AUC on newly labelled orders falls below the release-gate limit. A single monitor-level feature, or drift only in a feature the model does not use, triggers investigation but not retraining.
<!-- /DRIFT -->
