# Part A - Data audit

## Cleaning step log

| Step | Rows | Missing cells |
|---|---|---|
| 0. raw file | 12400 | 1245 |
| 1. remove duplicates | 12000 | 1200 |
| 2. standardise strings | 12000 | 1440 |
| 3. correct types | 12000 | 1440 |
| 4. remove impossible values | 11960 | 1437 |
| 5. train set after split and outlier flag | 9568 | 1148 |
| 5. test set after split and outlier flag | 2392 | 289 |
| 6. train set after imputation | 9568 | 0 |
| 6. test set after imputation | 2392 | 0 |

## Outlier flag (IQR rule, fences learned from the training set only)

Fences for order_value_inr: -589.00 to 2059.00. Flagged rows are kept.

| Set | Rows | Flagged outliers |
|---|---|---|
| train | 9568 | 124 |
| test | 2392 | 30 |

## Imputation values (learned from the training set only)

| Column | Fill value |
|---|---|
| distance_km | 3.56 |
| prep_time_min | 18.2 |
| rider_load | 2.0 |
| weather | clear |

<!-- ANALYSIS -->

## Delivery time and cancellation by city and weather (training set)

| city      | weather    |   mean_delivery_min |   orders |   cancel_rate |
|:----------|:-----------|--------------------:|---------:|--------------:|
| Bengaluru | clear      |              51.683 |     1332 |         0.059 |
| Bengaluru | heavy_rain |              65.616 |      140 |         0.164 |
| Bengaluru | rain       |              57.988 |      420 |         0.052 |
| Delhi     | clear      |              51.388 |     1304 |         0.052 |
| Delhi     | heavy_rain |              64.714 |      149 |         0.134 |
| Delhi     | rain       |              57.213 |      409 |         0.046 |
| Hyderabad | clear      |              51.418 |     1249 |         0.057 |
| Hyderabad | heavy_rain |              65.839 |      119 |         0.118 |
| Hyderabad | rain       |              56.65  |      365 |         0.063 |
| Mumbai    | clear      |              51.495 |     1502 |         0.073 |
| Mumbai    | heavy_rain |              64.611 |      186 |         0.134 |
| Mumbai    | rain       |              58.15  |      431 |         0.074 |
| Pune      | clear      |              51.621 |     1372 |         0.051 |
| Pune      | heavy_rain |              67.694 |      162 |         0.16  |
| Pune      | rain       |              57.215 |      428 |         0.056 |

## Share of orders with delivery time above 60 minutes, by city (training set)

| city      |   pct_over_60_min |
|:----------|------------------:|
| Bengaluru |             30.29 |
| Delhi     |             30.72 |
| Hyderabad |             29.2  |
| Mumbai    |             30.11 |
| Pune      |             30.02 |

## NumPy check: mean delivery time by city (rows) and weather (columns)

|           |   clear |   rain |   heavy_rain |
|:----------|--------:|-------:|-------------:|
| Bengaluru |  51.683 | 57.988 |       65.616 |
| Delhi     |  51.388 | 57.213 |       64.714 |
| Hyderabad |  51.418 | 56.65  |       65.839 |
| Mumbai    |  51.495 | 58.15  |       64.611 |
| Pune      |  51.621 | 57.215 |       67.694 |

Maximum absolute difference to the pandas results: 1.07e-13

<!-- EDA -->

## Exploratory analysis (every statistic below uses the training set only)

### Skewness before and after a log transform

| column            |   skew_before_log |   skew_after_log |
|:------------------|------------------:|-----------------:|
| delivery_time_min |             0.717 |           -0.073 |
| order_value_inr   |            10.578 |            0.674 |

Order value has a skewness of 10.58 before the log transform and 0.67 after it, because a few very large baskets stretch the right tail. Delivery time has a skewness of 0.72 before and -0.07 after. I keep the original order values for the anomaly work in Part C, because the extreme baskets are real signals there.

### Three features most correlated with delivery_time_min

| feature       |   correlation |
|:--------------|--------------:|
| distance_km   |         0.782 |
| prep_time_min |         0.37  |
| rider_load    |         0.191 |

The three features most correlated with delivery time are distance_km (r = 0.782), prep_time_min (0.370) and rider_load (0.191). These are straight-line correlations only, so they do not prove a cause and they can miss effects of categories such as weather.

### Data-quality table

| dimension    | defect found                                                         | affected rows                        | fixed by                                                   |
|:-------------|:---------------------------------------------------------------------|:-------------------------------------|:-----------------------------------------------------------|
| accuracy     | orders with 0 items or a negative distance                           | 40                                   | cleaning step 4                                            |
| completeness | missing distance, prep time, rider load, and the text NA in weather  | 1382                                 | cleaning step 2 (NA to missing), then imputation in task 4 |
| consistency  | day-first dates, city case and spelling, order values stored as text | 2400 dates, 1438 cities, 1200 values | cleaning steps 2 and 3                                     |
| timeliness   | timestamps outside 1 Jan to 30 Apr 2026 or in the future             | 0                                    | none needed, no such rows found                            |

Consistency problems were widespread: 2400 dates were in a second format, 1438 city names were messy and 1200 order values were stored as text. 1382 orders had at least one missing input; these are filled after the split, using training-set values only, so the test set never influenced them. Only 40 rows were impossible and were removed, and 0 timestamps fell outside the 1 January to 30 April window, so timeliness needed no fix.

<!-- TESTS -->

## Hypothesis tests (training set only, significance level 0.05)

Every statistic in this report was computed on the training set. The test set was not used for any median, mode, outlier fence, skewness or test statistic.

### Test 1: clear weather vs rain

Normality check (Shapiro-Wilk, random sample of 500 rows each, seed 42):

| weather   |   sample size |   W statistic |   p-value | looks normal   |
|:----------|--------------:|--------------:|----------:|:---------------|
| clear     |           500 |        0.9658 | 2.175e-09 | False          |
| rain      |           500 |        0.9823 | 9.232e-06 | False          |

Both samples look normal: False. The comparison below therefore uses the Mann-Whitney U test on all clear and rain orders.

### Mean delivery time, clear vs rain

| field              | value                                                     |
|:-------------------|:----------------------------------------------------------|
| H0                 | mean delivery time is the same in clear and rain weather  |
| H1                 | mean delivery time differs between clear and rain weather |
| test               | Mann-Whitney U test                                       |
| statistic          | 5216525.0000                                              |
| p-value            | 3.27e-65                                                  |
| significance level | 0.05                                                      |
| outcome            | reject H0                                                 |

Because both weather samples failed normality, the Mann-Whitney U test was used instead of a t-test, and the very small p-value confirms delivery times differ between clear and rain weather; since rain adds roughly 6 minutes (about 57.5 vs. 51.5 minutes), ETA predictions should include weather.

A Type I error is a false alarm (concluding rain affects delivery time when it does not), while a Type II error is missing a real rain effect; here a Type II error hurts more because missing a rain delay produces an overly optimistic ETA for customers.

### Test 2: delivery time across the five cities

| field              | value                                                |
|:-------------------|:-----------------------------------------------------|
| H0                 | mean delivery time is the same in all five cities    |
| H1                 | at least one city has a different mean delivery time |
| test               | Kruskal-Wallis test                                  |
| statistic          | 2.9936                                               |
| p-value            | 0.5589                                               |
| significance level | 0.05                                                 |
| outcome            | fail to reject H0                                    |

With a p-value well above 0.05, there is no statistically significant evidence of a difference in delivery time across the five cities—though this shows lack of evidence rather than proof that all five cities are identical, a single shared delivery-time model is reasonable for now.

### Test 3: payment mode and cancellation (chi-square test of independence)

Observed counts:

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

Expected counts if payment mode and cancellation were independent:

| payment_mode   |      0 |     1 |
|:---------------|-------:|------:|
| card           | 1810.3 | 126.7 |
| cod            | 1701.9 | 119.1 |
| upi            | 4577.5 | 320.5 |
| wallet         |  852.3 |  59.7 |

### Chi-square result

| field              | value                                         |
|:-------------------|:----------------------------------------------|
| H0                 | payment mode and cancellation are independent |
| H1                 | payment mode and cancellation are associated  |
| test               | chi-square, 3 degrees of freedom              |
| statistic          | 182.2249                                      |
| p-value            | 2.917e-39                                     |
| significance level | 0.05                                          |
| outcome            | reject H0                                     |

Payment mode and cancellation are associated (for example, certain modes like cash on delivery differ from expected counts), making payment mode a helpful feature for the Part B cancellation model, though association alone does not prove causation because factors like distance, order value, or customer mix may also contribute.

### Test 4: 95 percent confidence interval of mean delivery time

n = 9568, mean = 53.917, standard deviation = 14.557, margin = 0.292.

95 percent confidence interval: 53.625 to 54.208 minutes.

Across repeated samples of this size (9,568 orders), about 95% of intervals constructed this way would capture the true mean—not a 95% probability that the true mean lies inside this single interval—and the large sample keeps the interval narrow at roughly half a minute wide.
