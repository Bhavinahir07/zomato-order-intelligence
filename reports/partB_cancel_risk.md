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
