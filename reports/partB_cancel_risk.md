<!-- CANCEL FRAMING -->

# Part B, Stage 2 - Cancellation-risk classifier

## Task 9: framing and imbalance diagnostics

Positive class: an order with cancelled = 1. A cancellation that is not flagged (false negative) costs INR 120 (a wasted rider dispatch); a flag on an order that would have been completed (false positive) costs INR 15 (a proactive confirmation call).

| set   |   orders |   cancelled = 1 (positive) |   not cancelled = 0 |   positive rate |
|:------|---------:|---------------------------:|--------------------:|----------------:|
| train |     9568 |                        626 |                8942 |          0.0654 |
| test  |     2392 |                        157 |                2235 |          0.0656 |

| item                                                     |   value |
|:---------------------------------------------------------|--------:|
| accuracy of a 'never cancelled' classifier (test set)    |  0.9344 |
| precision-recall AUC of a no-skill classifier (test set) |  0.0656 |

With only about 6.5% cancelled orders, accuracy looks high (about 93.4%) just by predicting 'not cancelled' for everything, and ROC-AUC can look optimistic because the huge majority of negative orders keeps the false-positive rate small. Precision-recall AUC is preferred because it focuses directly on how well the model catches rare cancellations without drowning in true negatives.

## Task 10: leakage audit with evidence

A plain logistic regression was trained once with refund_issued and delivery_time_min as extra features, and once with the leak-free feature set used from here on.

| logistic regression                              |   ROC-AUC on the test set (reporting figure) |
|:-------------------------------------------------|---------------------------------------------:|
| with refund_issued and delivery_time_min (leaky) |                                       0.9977 |
| leak-free feature set                            |                                       0.804  |

Refunds by cancellation status in the training set:

| cancelled     |   no refund |   refund issued |
|:--------------|------------:|----------------:|
| not cancelled |        8843 |              99 |
| cancelled     |           0 |             626 |

refund_issued (recorded after the order outcome) and delivery_time_min (the actual duration, known only after delivery) are not known when an order is placed. Every one of the 626 cancelled training orders has a refund, so refund_issued almost spells out the answer, and ROC-AUC jumps from 0.804 to 0.998 when the two columns are added. I added them together, so I cannot say how much each one contributes, but such a model would look nearly perfect in testing and still be unusable for order-time risk scoring.

### Leakage register additions

All exclusions of the Stage 1 register (order_id, customer_id, restaurant_id, order_ts) still apply.

| column            | used as feature       | reason                                                                                                           |
|:------------------|:----------------------|:-----------------------------------------------------------------------------------------------------------------|
| refund_issued     | no                    | recorded after the order outcome/refund step, so it is unavailable at order placement time                       |
| delivery_time_min | no                    | actual delivery duration is only known after delivery finishes, not when the order is placed                     |
| cancelled         | no (it is the target) | target label indicating whether the order was cancelled                                                          |
| prep_time_min     | no                    | excluded because actual kitchen prep time is only known after preparation finishes, not when the order is placed |
| rider_load        | yes                   | kept because active rider assignment load is known at order/dispatch time and relates to operational strain      |

<!-- CANCEL MODELS -->

## Task 11: logistic regression (default vs. class-weighted)

| model                                        | TN, FP, FN, TP       |   precision |   recall |     F1 |
|:---------------------------------------------|:---------------------|------------:|---------:|-------:|
| LogisticRegression (default)                 | (2228, 7, 144, 13)   |      0.65   |   0.0828 | 0.1469 |
| LogisticRegression (class_weight='balanced') | (1650, 585, 43, 114) |      0.1631 |   0.7261 | 0.2664 |

Five test orders (predicted probability vs. 0.5 threshold class prediction):

|   order_id |   true_cancelled |   prob_class1 |   pred_at_0.5 |
|-----------:|-----------------:|--------------:|--------------:|
|     100376 |                0 |        0.0193 |             0 |
|     105045 |                0 |        0.1986 |             0 |
|     105272 |                0 |        0.0113 |             0 |
|     104708 |                0 |        0.0073 |             0 |
|     101619 |                1 |        0.5261 |             1 |

A predicted probability estimates how likely an order is to cancel, whereas the class prediction at threshold 0.5 converts that probability into a binary 0 or 1 label. Because cancellations are rare (~6.5%), few orders reach 0.5 under default logistic regression, giving high precision (0.6500) but very low recall (0.0828); setting class_weight='balanced' increases the penalty for missed positives, raising recall to 0.7261 and F1 to 0.2664 at the expense of more false positives (precision 0.1631).

## Task 12: stratified 5-fold cross-validation across five approaches

| approach                      |   precision_mean |   recall_mean |   f1_mean |   pr_auc_mean |   pr_auc_std |   roc_auc_mean |
|:------------------------------|-----------------:|--------------:|----------:|--------------:|-------------:|---------------:|
| a) LogReg (default)           |           0.5135 |        0.0511 |    0.0925 |        0.2642 |       0.0398 |         0.7792 |
| b) LogReg (balanced)          |           0.1525 |        0.6854 |    0.2494 |        0.2525 |       0.0329 |         0.7769 |
| c) LogReg + SMOTE (in-fold)   |           0.1545 |        0.687  |    0.2522 |        0.2528 |       0.0341 |         0.7752 |
| d) RandomForest (balanced)    |           0.2356 |        0.3978 |    0.2955 |        0.2446 |       0.0416 |         0.7691 |
| e) XGBoost (scale_pos_weight) |           0.1809 |        0.5799 |    0.2758 |        0.2498 |       0.0205 |         0.7713 |

SMOTE runs strictly inside each training fold via imblearn.pipeline.Pipeline so synthetic minority examples never leak into the validation fold and inflate validation scores. The difference between a) LogReg (default) (0.2642 +/- 0.0398) and c) LogReg + SMOTE (in-fold) (0.2528 +/- 0.0341) is 0.0114, which is less than one fold standard deviation (0.0398), making this a near-tie—yet we still select a) LogReg (default) by the stated highest-mean-PR-AUC rule.

<!-- CANCEL TREE -->

## Task 13: interpretable decision tree and pruning

The pruning settings were chosen by 5-fold stratified cross-validation on the training set (PR-AUC, seed 42). The test set is only used to report the figures below.

| tree                      |   depth |   leaves |   train PR-AUC |   test PR-AUC |   gap (train minus test) |
|:--------------------------|--------:|---------:|---------------:|--------------:|-------------------------:|
| unpruned (no depth limit) |      21 |      748 |          1     |        0.0787 |                   0.9213 |
| pruned                    |       6 |       35 |          0.248 |        0.2102 |                   0.0378 |

Chosen pruning: {'model__max_depth': 6, 'model__min_samples_leaf': 50}.

Root-node Gini impurity by hand, 1 - (p^2 + (1-p)^2) with p = 0.065426: 0.122291610. Library value: 0.122291610. The assertion that they agree within 1e-9 passed.

Pruning from an unpruned tree (depth 21, 748 leaves; train PR-AUC 1.0000, test PR-AUC 0.0787, gap 0.9213) to {'model__max_depth': 6, 'model__min_samples_leaf': 50} (depth 6, 35 leaves; train PR-AUC 0.2480, test PR-AUC 0.2102, gap 0.0378) cuts the train-test PR-AUC gap by 0.8835, eliminating severe overfitting in exchange for a compact, interpretable rule set.

### Rules of the pruned tree (depth at most 4)

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- num__dist_x_rain <= 1.33
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- num__dist_x_rain >  1.33
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- num__distance_km <= 1.02
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- num__distance_km >  1.02
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- num__promo_used <= 0.44
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- num__promo_used >  0.44
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- num__distance_km <= 0.05
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- num__distance_km >  0.05
|   |   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- num__rider_load <= -0.35
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- num__rider_load >  -0.35
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- num__rider_load >  0.36
|   |   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- num__price_tier <= -0.56
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |   |--- num__price_tier >  -0.56
|   |   |   |   |   |--- truncated branch of depth 2
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- num__hour_sin <= -0.47
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__hour_sin >  -0.47
|   |   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour <= -0.76
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour >  -0.76
|   |   |   |   |--- num__items <= 0.22
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- num__items >  0.22
|   |   |   |   |   |--- class: 0

```

<!-- CANCEL THRESHOLD -->

## Task 14: threshold chosen by business cost

Expected cost = (120 x false negatives + 15 x false positives) / orders, shown per 1,000 orders in INR. Thresholds from 0.05 to 0.95 in steps of 0.01 (91 values) were swept on out-of-fold probabilities of the training set. Every fifth threshold and the chosen one are shown.

|   threshold |   TN |   FP |   FN |   TP |   cost_per_1000 |   recall |   precision |
|------------:|-----:|-----:|-----:|-----:|----------------:|---------:|------------:|
|        0.05 | 5710 | 3232 |  147 |  479 |         6910.54 |   0.7652 |      0.1291 |
|        0.1  | 7539 | 1403 |  280 |  346 |         5711.22 |   0.5527 |      0.1978 |
|        0.13 | 8012 |  930 |  338 |  288 |         5697.12 |   0.4601 |      0.2365 |
|        0.15 | 8198 |  744 |  375 |  251 |         5869.57 |   0.401  |      0.2523 |
|        0.2  | 8518 |  424 |  442 |  184 |         6208.19 |   0.2939 |      0.3026 |
|        0.25 | 8704 |  238 |  482 |  144 |         6418.27 |   0.23   |      0.377  |
|        0.3  | 8792 |  150 |  516 |  110 |         6706.73 |   0.1757 |      0.4231 |
|        0.35 | 8844 |   98 |  546 |   80 |         7001.46 |   0.1278 |      0.4494 |
|        0.4  | 8873 |   69 |  566 |   60 |         7206.84 |   0.0958 |      0.4651 |
|        0.45 | 8895 |   47 |  578 |   48 |         7322.85 |   0.0767 |      0.5053 |
|        0.5  | 8908 |   34 |  594 |   32 |         7503.14 |   0.0511 |      0.4848 |
|        0.55 | 8917 |   25 |  606 |   20 |         7639.53 |   0.0319 |      0.4444 |
|        0.6  | 8928 |   14 |  613 |   13 |         7710.08 |   0.0208 |      0.4815 |
|        0.65 | 8935 |    7 |  618 |    8 |         7761.81 |   0.0128 |      0.5333 |
|        0.7  | 8938 |    4 |  621 |    5 |         7794.73 |   0.008  |      0.5556 |
|        0.75 | 8939 |    3 |  622 |    4 |         7805.71 |   0.0064 |      0.5714 |
|        0.8  | 8941 |    1 |  623 |    3 |         7815.11 |   0.0048 |      0.75   |
|        0.85 | 8942 |    0 |  623 |    3 |         7813.55 |   0.0048 |      1      |
|        0.9  | 8942 |    0 |  625 |    1 |         7838.63 |   0.0016 |      1      |
|        0.95 | 8942 |    0 |  626 |    0 |         7851.17 |   0      |      0      |

Chosen threshold: 0.13. It is saved in models/cancel_threshold.json.

### Test-set result at the fixed threshold and at 0.5

| threshold             |   TN |   FP |   FN |   TP |   cost_per_1000 |   recall |   precision |
|:----------------------|-----:|-----:|-----:|-----:|----------------:|---------:|------------:|
| 0.13 (chosen by cost) | 2003 |  232 |   76 |   81 |         5267.56 |   0.5159 |      0.2588 |
| 0.50 (default)        | 2228 |    7 |  144 |   13 |         7267.98 |   0.0828 |      0.65   |

For reference, flagging nobody would cost 7876.3 INR per 1,000 orders on the test set.

Because a missed cancellation costs INR 120 versus INR 15 for a proactive confirmation call, lowering the threshold from 0.50 to 0.13 raises test recall from 0.0828 to 0.5159 and cuts test operating cost from 7,268.0 to 5,267.6 INR per 1,000 orders (well below the 7,876.3 INR/1,000 cost of flagging nobody), accepting more false-positive calls (232 vs. 7) to prevent costly missed cancellations.

## Task 16: saved artefacts

models/cancel_pipeline.joblib (3.6 KB, under 25 MB, build_features as its first step) and models/cancel_threshold.json.

<!-- CANCEL SHAP -->

## Task 15: SHAP explanations and margin check

Base raw margin (expected value): +0.1329. Verified additivity (`base + sum(SHAP) == raw_margin` within `1e-4`) on the highest-risk, near-median, and lowest-risk test orders.

### Top 5 global features by mean |SHAP|

|   rank | feature               |   mean_abs_shap |
|-------:|:----------------------|----------------:|
|      1 | num__rider_load       |          0.4928 |
|      2 | num__order_value_inr  |          0.4415 |
|      3 | num__distance_km      |          0.4362 |
|      4 | cat__payment_mode_cod |          0.4074 |
|      5 | num__promo_used       |          0.2393 |

### Three test orders: raw margin additivity check

| profile      |   order_id |   prob_cancel |   base_margin |   sum_shap |   reconstructed_margin |   actual_margin |   abs_diff |
|:-------------|-----------:|--------------:|--------------:|-----------:|-----------------------:|----------------:|-----------:|
| highest-risk |     106784 |        0.9448 |        0.1329 |     2.7073 |                 2.8402 |          2.8402 |      1e-06 |
| near-median  |     111496 |        0.2457 |        0.1329 |    -1.2546 |                -1.1216 |         -1.1216 |      0     |
| lowest-risk  |     104266 |        0.0086 |        0.1329 |    -4.882  |                -4.7491 |         -4.7491 |      2e-06 |

### Plain-language order explanations

- **Highest-risk order (`106784`, P(cancel) = 0.9448):** Base log-odds starts at +0.133 and shifts to +2.840; `num__distance_km` pushes cancellation risk up most (+0.872), while `num__avg_prep_min` pulls risk down most (-0.115).
- **Near-median order (`111496`, P(cancel) = 0.2457):** Base log-odds starts at +0.133 and shifts to -1.122; `num__order_value_inr` pushes cancellation risk up most (+0.304), while `num__promo_used` pulls risk down most (-0.450).
- **Lowest-risk order (`104266`, P(cancel) = 0.0086):** Base log-odds starts at +0.133 and shifts to -4.749; `num__price_tier` pushes cancellation risk up most (+0.083), while `num__rider_load` pulls risk down most (-1.246).

SHAP TreeExplainer on the leak-free XGBoost classifier shows raw-margin additivity holds within 1e-4 across highest-risk (order 106784, margin +2.8402, diff 0.000001), near-median (order 111496, margin -1.1216, diff 0.000000), and lowest-risk (order 104266, margin -4.7491, diff 0.000002) test orders from base margin +0.1329. Globally, rider load (0.4928), order value (0.4415), distance (0.4362), COD payment mode (0.4074), and promo usage (0.2393) lead mean |SHAP|, giving operations clear signals to prioritise verification on high-risk orders while treating model scores as decision support rather than automatic cancellations.
