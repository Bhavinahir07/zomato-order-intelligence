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
