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

<!-- FAIRNESS -->
## Fairness by city (cancel-risk model)

Test set, threshold 0.13. Selection rate is the share of orders flagged; TPR is the share of real cancellations flagged; FPR is the share of completed orders flagged.

| City | Orders | Positives | Selection rate | TPR | FPR | Precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.127 | 0.424 | 0.107 | 0.212 |
| Delhi | 450 | 25 | 0.109 | 0.440 | 0.089 | 0.224 |
| Hyderabad | 426 | 29 | 0.127 | 0.621 | 0.091 | 0.333 |
| Mumbai | 525 | 29 | 0.166 | 0.621 | 0.139 | 0.207 |
| Pune | 473 | 41 | 0.121 | 0.488 | 0.086 | 0.351 |

| Measure | Value |
|---|---|
| Demographic parity difference (max - min selection rate) | 0.057 |
| Equal-opportunity difference (max - min TPR) | 0.196 |
| Selection ratio (lowest / highest selection rate) | 0.657 (below 0.80, so it is flagged) |

Interpretation: the highest selection rate is in Mumbai and the lowest in Delhi. Each city has only 25 to 41 real cancellations in the test set, so the TPR and precision figures move a lot with a few orders and the differences should not be over-read. A gap in selection rate can also come from real differences in cancellation rates between cities, not only from model bias; the TPR gap is the better test of whether cancellations are caught equally.

Mitigation: choose the flag threshold separately per city so that TPR is closer across cities. Trade-off: the cost-based threshold of the whole service is no longer optimal, more false alarms are raised in some cities (extra INR 15 calls), and the per-city thresholds themselves rest on very few positives and would be unstable.
<!-- /FAIRNESS -->

<!-- OVERSIGHT -->
## Human oversight policy

Band limits come from the Part B cost sweep: 0.13 is the cost-optimal flag threshold (a missed cancellation costs INR 120, a false alarm INR 15); 0.5 is the point where the model's own probability says a cancellation is more likely than not. Volumes are per 1,000 orders, measured on the test set. The cost of one human call (INR 45) is an assumption and should be replaced by the real figure.

| Band | Predicted probability | Action | Orders per 1,000 | Real cancellation rate in band | Action cost per 1,000 | Missed-cancellation cost per 1,000 |
|---|---|---|---|---|---|---|
| Low | below 0.13 | No action | 869 | 3.7% | INR 0 | INR 3,813 |
| Medium | 0.13 to 0.5 | Proactive confirmation message | 122 | 23.2% | INR 1,837 | INR 0 |
| High | 0.5 and above | Human support call | 8 | 65.0% | INR 376 | INR 0 |

Cost implication: the three bands together cost about INR 6,026 per 1,000 orders in actions and missed cancellations. Customers are never refused service because of a flag; the flag only triggers a message or a call, and a human agent decides in the High band.
<!-- /OVERSIGHT -->

Note: these totals differ from the Part B cost of INR 5,268 per 1,000 orders because here every flagged order is charged the cost of its action (including correctly flagged cancellations), the High band uses the assumed INR 45 call, and cancellations that still happen after an intervention are not counted.

<!-- PRIVACY -->
## Privacy: column classification

| File | Column or key | Class | Decision and reason |
|---|---|---|---|
| customers.csv | customer_id | direct identifier | never log; drop or pseudonymise - uniquely identifies a person, an order or a ticket, or links records to one |
| customers.csv | city | quasi-identifier | log only coarsened or not at all - can single out a person when combined with other columns (place, time, venue, free text) |
| customers.csv | monthly_orders | quasi-identifier | log only coarsened or not at all - part of one customer's behaviour profile; can single them out when linked |
| customers.csv | avg_order_value_inr | quasi-identifier | log only coarsened or not at all - part of one customer's behaviour profile; can single them out when linked |
| customers.csv | promo_share | quasi-identifier | log only coarsened or not at all - part of one customer's behaviour profile; can single them out when linked |
| customers.csv | late_night_share | quasi-identifier | log only coarsened or not at all - part of one customer's behaviour profile; can single them out when linked |
| restaurants.csv | restaurant_id | quasi-identifier | log only coarsened or not at all - can single out a person when combined with other columns (place, time, venue, free text) |
| restaurants.csv | cuisine | non-identifying | keep - describes the order, item or outcome, not a person |
| restaurants.csv | rating | non-identifying | keep - describes the order, item or outcome, not a person |
| restaurants.csv | avg_prep_min | non-identifying | keep - describes the order, item or outcome, not a person |
| restaurants.csv | price_tier | non-identifying | keep - describes the order, item or outcome, not a person |
| orders.csv | order_id | direct identifier | never log; drop or pseudonymise - uniquely identifies a person, an order or a ticket, or links records to one |
| orders.csv | customer_id | direct identifier | never log; drop or pseudonymise - uniquely identifies a person, an order or a ticket, or links records to one |
| orders.csv | restaurant_id | quasi-identifier | log only coarsened or not at all - can single out a person when combined with other columns (place, time, venue, free text) |
| orders.csv | order_ts | quasi-identifier | log only coarsened or not at all - can single out a person when combined with other columns (place, time, venue, free text) |
| orders.csv | city | quasi-identifier | log only coarsened or not at all - can single out a person when combined with other columns (place, time, venue, free text) |
| orders.csv | items | non-identifying | keep - describes the order, item or outcome, not a person |
| orders.csv | order_value_inr | non-identifying | keep - describes the order, item or outcome, not a person |
| orders.csv | distance_km | non-identifying | keep - describes the order, item or outcome, not a person |
| orders.csv | prep_time_min | non-identifying | keep - describes the order, item or outcome, not a person |
| orders.csv | rider_load | non-identifying | keep - describes the order, item or outcome, not a person |
| orders.csv | weather | non-identifying | keep - describes the order, item or outcome, not a person |
| orders.csv | payment_mode | non-identifying | keep - describes the order, item or outcome, not a person |
| orders.csv | promo_used | non-identifying | keep - describes the order, item or outcome, not a person |
| orders.csv | delivery_time_min | non-identifying | keep - describes the order, item or outcome, not a person |
| orders.csv | cancelled | non-identifying | keep - describes the order, item or outcome, not a person |
| orders.csv | refund_issued | non-identifying | keep - describes the order, item or outcome, not a person |
| tickets.csv | ticket_id | direct identifier | never log; drop or pseudonymise - uniquely identifies a person, an order or a ticket, or links records to one |
| tickets.csv | text | quasi-identifier | log only coarsened or not at all - can single out a person when combined with other columns (place, time, venue, free text) |
| tickets.csv | category | non-identifying | keep - describes the order, item or outcome, not a person |
| interactions.csv | user_id | direct identifier | never log; drop or pseudonymise - identifies the customer who gave the rating |
| interactions.csv | restaurant_id | quasi-identifier | log only coarsened or not at all - can single out a person when combined with other columns (place, time, venue, free text) |
| interactions.csv | rating | non-identifying | keep - describes the order, item or outcome, not a person |
| anomaly_truth.csv | order_id | direct identifier | never log; drop or pseudonymise - uniquely identifies a person, an order or a ticket, or links records to one |
| help_center.json | doc_id | non-identifying | keep - policy text or evaluation question with no personal data |
| help_center.json | text | non-identifying | keep - policy text or evaluation question with no personal data |
| golden_set.json | question | non-identifying | keep - policy text or evaluation question with no personal data |
| golden_set.json | expected_doc_id | non-identifying | keep - policy text or evaluation question with no personal data |

Pseudonymisation replaces an identifier with a code (for example a hash) while a key that can reverse it still exists, so the data stay personal data; anonymisation removes identification irreversibly so that no key exists and a person cannot be re-identified.

Decision for prediction logs: store no identifiers at all (not even pseudonymised). The log lines hold only time, model version, endpoint, prediction, confidence and latency, which is all that monitoring needs, and a pseudonym would add a re-identification risk with no benefit.
<!-- /PRIVACY -->
