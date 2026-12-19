# Zomato Order Intelligence Platform

Capstone project for the AIML course (IIT Patna). It builds a delivery-time model, a cancellation-risk model, customer analytics, a support assistant and a served API on synthetic Zomato-style data. All data is synthetic and is produced by `data/generate_data.py`.

Status: Parts A to E are finished. Each part has a report in `reports/`; Part E also has documents in `docs/`.

## Setup

Python 3.12.10 was used (the brief asks for 3.11 or 3.12). From the repository root:

```
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate` instead. All library versions are pinned in `requirements.txt`; torch is the CPU build (the file adds the PyTorch CPU index).

## Repository layout

```
data/          data generator, raw data, train and test files, golden questions, out-of-scope questions, human scores
src/           importable modules (cleaning.py, features.py, experiments.py, report.py)
scripts/       one runnable script per step (partA_* to partE_*)
reports/       one Markdown report per part
experiments/   experiment log (Part B) and throw-away tests
models/        saved pipelines (eta_pipeline.joblib, cancel_pipeline.joblib), cancel_threshold.json, neural challenger
prompts/       triage, RAG answer and judge prompts (Part D)
guardrails/    input_guard.py and output_guard.py (Part D)
app/           FastAPI service (main.py) and the assistant modules (llm.py, retrieval.py, rag.py, triage.py)
mlops/         release gates, monitoring, drift check and load test (Part E)
tests/         api_checks.py (Part E)
docs/          verification log, two model cards, decision records and risk register (Part E)
```

The folders `chroma_store/` and `logs/predictions.jsonl` are listed in `.gitignore` on purpose. They are rebuilt or written when the code runs.

## How to reproduce

Run every command from the repository root. In PowerShell, first run:

```
$env:PYTHONPATH = "."
```

On Linux or macOS, put `PYTHONPATH=.` in front of each command instead. Run the parts in order: Part B writes the models that Part E loads, and Part D needs the Chroma index.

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

The optional script `scripts/partA_explore.py` only prints a first look at the raw orders and writes nothing.

Files written by Part A:

| File | Content |
|---|---|
| data/train.csv, data/test.csv | cleaned and split orders with the outlier flag; missing values are kept |
| data/train_imputed.csv, data/test_imputed.csv | the same files with missing values filled using training-set values only |
| reports/partA_data_audit.md | cleaning log, outlier and imputation values, summary tables, exploratory analysis, hypothesis tests |

Every median, mode, outlier fence and test statistic is learned from the training set only. The test set is never used to compute them.

### Part B: prediction models

Delivery-time (ETA) model, then cancellation-risk model, then the neural challenger:

```
python scripts/partB_eta_1_setup.py
python scripts/partB_eta_2_linear_models.py
python scripts/partB_eta_3_trees.py
python scripts/partB_eta_4_tuning_final.py
python scripts/partB_eta_5_residuals.py
python scripts/partB_cancel_1_framing_leakage.py
python scripts/partB_cancel_2_models.py
python scripts/partB_cancel_3_tree.py
python scripts/partB_cancel_4_threshold.py
python scripts/partB_cancel_5_shap.py
python scripts/partB_neural_challenger.py
```

| Output | Content |
|---|---|
| reports/partB_eta_model.md | ETA experiments, tuning, final model and residual analysis |
| reports/partB_cancel_risk.md | cancellation framing, leakage audit, imbalance comparison, cost-based threshold, SHAP |
| reports/partB_neural_challenger.md | PyTorch challenger compared with the tabular models |
| models/eta_pipeline.joblib, models/cancel_pipeline.joblib | saved pipelines; both start with `build_features` (from `src/features.py`) |
| models/cancel_threshold.json | flag threshold 0.13, chosen by cost (missed cancellation INR 120, false alarm INR 15) |

### Part C: customer intelligence

```
python scripts/partC_customer_intelligence.py
python scripts/check_parts_b_c.py
```

The first script writes `reports/partC_customer_intelligence.md` (customer segmentation and anomaly detection scored against `anomaly_truth.csv`); the second is a consistency check of the Part B and Part C results.

### Part D: support assistant

Build the Chroma index first, then run the tasks in order:

```
python scripts/partD_build_index.py
python scripts/partD_task1_triage.py
python scripts/partD_task3_retrieval.py
python scripts/partD_task4_rag.py
python scripts/partD_task5_input_guard.py
python scripts/partD_task5_guardrails_rest.py
python scripts/partD_task6_eval.py
```

| Script | What it does and prints |
|---|---|
| partD_build_index.py | rebuilds the cosine Chroma collection from `help_center.json` (18 documents); prints the collection count 18 |
| partD_task1_triage.py | zero-shot and few-shot ticket triage on the same 100 tickets; accuracy 86 percent and 89 percent, 0 invalid outputs (about one hour on a CPU) |
| partD_task3_retrieval.py | dense, BM25, RRF (k = 60) and RRF plus cross-encoder on the 16 golden questions; Hit Rate at 3 of 81.25, 75.00, 87.50 and 87.50 percent |
| partD_task4_rag.py | grounded answers and the similarity-threshold sweep; chosen threshold 0.30 with a combined rate of 91.67 percent |
| partD_task5_input_guard.py | two-level input guard on 10 attack and 10 benign prompts with precision and recall per level |
| partD_task5_guardrails_rest.py | harmful-content policy table and output-guard table (masked emails, phones and cards, blocked links) |
| partD_task6_eval.py | judge scores on the 16 golden questions, component-wise failure table, human comparison |

For the human comparison, write your own accuracy scores (1 to 5) for questions 1, 2, 4, 5, 8, 10, 13 and 16 into `data/human_scores.json`, then run `python scripts/partD_task6_eval.py --score-only`. The report is `reports/partD_support_assistant.md`.

### Part E: serving, MLOps and responsible AI

```
python mlops/drift.py
python tests/api_checks.py
python mlops/pipeline_gates.py
python mlops/pipeline_gates.py --demo-fail
python mlops/load_test.py
python scripts/partE_responsible_ai.py
```

| Script | What it does and prints |
|---|---|
| mlops/drift.py | KS test and PSI for six numeric inputs and weather, against the test set and a shifted copy; the shifted distance_km shows PSI 4.90 (significant drift), the unshifted test set shows none above 0.2 |
| tests/api_checks.py | prints "ALL API CHECKS PASSED": API output equals the offline pipelines to 1e-9, an invalid body returns 422, an injection attempt is refused |
| mlops/pipeline_gates.py | prints RELEASE ALLOWED and exits 0; with `--demo-fail` it prints RELEASE BLOCKED with the reason and exits 1; `--min-minority` changes the minority-class limit |
| mlops/load_test.py | sends 200 requests; prints P50 14 ms, P95 30 ms, P99 45 ms and 20 log lines |
| scripts/partE_responsible_ai.py | writes the fairness, oversight and privacy blocks into `reports/partE_serving_and_responsible_ai.md` and both model cards into `docs/` |

The Part E report is `reports/partE_serving_and_responsible_ai.md`. The pasted outputs of the checks are in `docs/verification_log.md`; decisions and risks are in `docs/decisions.md`.

## How a new engineer runs the API

With the models in `models/` (they are committed to the repository):

```
uvicorn app.main:app --port 8000
```

Open `http://127.0.0.1:8000/docs` for a test page with every endpoint: `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk` and `POST /support/ask`. The models load once at start-up. Each prediction request writes one JSON line to `logs/predictions.jsonl` (no request body, no personal data). `/support/ask` needs the Chroma store (`python scripts/partD_build_index.py`) and downloads the local language model on first use.

With Docker:

```
docker build -t order-intelligence .
docker run -d -p 8000:8000 --name oi order-intelligence
curl.exe http://localhost:8000/health
```

Inside the container `/support/ask` returns the refusal text with `refused` true, because the Chroma store is not in the image.

## Free-path choices

- Language model: `Qwen/Qwen2.5-1.5B-Instruct`, run locally with greedy decoding (no paid API); it is also the judge.
- Embeddings: `all-MiniLM-L6-v2` (384 dimensions, normalised); vector store: ChromaDB with cosine distance; keyword search: `rank-bm25`; reranking: a cross-encoder from sentence-transformers.
- Serving: FastAPI with Uvicorn, models loaded from `models/`; Docker is used (python:3.12-slim, CPU build of torch).
- Models are small scikit-learn pipelines, so everything runs on a laptop CPU.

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
- oos_questions.json: 8 out-of-scope questions (near-domain and far-domain) for the threshold guard
- human_scores.json: my accuracy scores for 8 assistant answers
- anomaly_truth.csv: order_id of the 120 orders with an injected abnormal basket; used only to score the anomaly detectors in Part C