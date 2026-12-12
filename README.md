# Zomato Order Intelligence Platform

Capstone project for the AIML course (IIT Patna). It builds a delivery-time model, a cancellation-risk model, customer analytics, a support assistant and a served API on synthetic Zomato-style data. All data is synthetic and is produced by `data/generate_data.py`.

Status: Part A is finished. Parts B to E are in progress and will be added to this file as they are completed.

## Setup

Python 3.12.10 was used (the brief asks for 3.11 or 3.12). From the repository root:

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate` instead. All library versions are pinned in `requirements.txt`.

## Repository layout

```
data/          data generator, raw data, and the train and test files
src/           importable modules (cleaning.py, report.py; more are added in later parts)
scripts/       one runnable script per step (partA_*.py now; partB_* onward later)
reports/       one Markdown report per part
experiments/   experiment log (Part B)
models/        saved models (Part B)
prompts/       prompt templates (Part D)
guardrails/    input and output guards (Part D)
app/           FastAPI service (Part E)
mlops/         release gates, monitoring and drift checks (Part E)
tests/         API checks (Part E)
docs/          model cards, decisions and verification log (Part E)
```

The folders `chroma_store/` and `logs/predictions.jsonl` are listed in `.gitignore` on purpose. They are rebuilt or written when the code runs.

## How to reproduce

Run every command from the repository root. In PowerShell, first run:

```
$env:PYTHONPATH = "."
```

On Linux or macOS, put `PYTHONPATH=.` in front of each command instead.

### Data

```
python data/generate_data.py
```

Writes the eight data files into `data/` (seed 2026) and prints the raw order count of 12,400 rows with 400 exact duplicates.

### Part A: data foundation and statistical audit

Run these four scripts in this order. Each one rewrites the report `reports/partA_data_audit.md` from its own marker onward, so running them in order always gives the full report.

```
python scripts/partA_clean_and_audit.py
python scripts/partA_analysis.py
python scripts/partA_eda.py
python scripts/partA_tests.py
```

| Script | What it does and prints |
|---|---|
| partA_clean_and_audit.py | cleans the orders, splits them 80/20 with seed 42, flags outliers, imputes missing values; prints "Cleaned row count: 11960", train 9568 rows and test 2392 rows |
| partA_analysis.py | merges with restaurants and customers, builds the summary tables, repeats them with NumPy; prints "Merged rows: 9568" and a maximum difference of about 1e-13 between NumPy and pandas |
| partA_eda.py | skewness before and after a log transform, the three features most correlated with delivery time, the data-quality table |
| partA_tests.py | Shapiro-Wilk normality check, Mann-Whitney U test, Kruskal-Wallis test, chi-square test and a 95 percent confidence interval of mean delivery time (53.62 to 54.21 minutes) |

The optional script `scripts/partA_explore.py` only prints a first look at the raw orders (types, missing values, duplicates) and writes nothing.

Files written by Part A:

| File | Content |
|---|---|
| data/train.csv, data/test.csv | cleaned and split orders with the outlier flag; missing values are kept |
| data/train_imputed.csv, data/test_imputed.csv | the same files with missing values filled using training-set values only |
| reports/partA_data_audit.md | cleaning log, outlier and imputation values, summary tables, exploratory analysis, hypothesis tests |

Every median, mode, outlier fence and test statistic is learned from the training set only. The test set is never used to compute them.

## Data files

### orders.csv (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| order_id | order identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time stored as text in two formats: YYYY-MM-DD HH:MM and DD/MM/YYYY HH:MM |
| city | city name with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items in the order |
| order_value_inr | basket value in Indian rupees, some rows stored as text such as "INR 1,240" |
| distance_km | restaurant-to-customer distance |
| prep_time_min | kitchen preparation time |
| rider_load | orders already assigned to the rider |
| weather | clear, rain, heavy_rain, or the text "NA" |
| payment_mode | upi, card, cod or wallet |
| promo_used | 0 or 1 |
| delivery_time_min | target of the ETA model (Part B, Stage 1) |
| cancelled | 0 or 1, target of the cancellation-risk model (Part B, Stage 2) |
| refund_issued | 0 or 1, recorded after the order outcome |

### Other files

- restaurants.csv: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3)
- customers.csv: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behavioural segments, used in Part C)
- interactions.csv: user_id, restaurant_id, rating (1 to 5); a separate rating panel, user_id is not the customer_id of customers.csv
- tickets.csv: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account)
- help_center.json: 18 policy documents with doc_id and text
- golden_set.json: 16 questions with the expected_doc_id that answers each
- anomaly_truth.csv: order_id of the 120 orders with an injected abnormal basket; used only to score the anomaly detectors in Part C