# Verification log

Run on 19 December 2026 from the repository root with `PYTHONPATH=.` set (PowerShell: `$env:PYTHONPATH="."`). Model-loading progress bars are left out of the pasted output.

## 1. API checks (`tests/api_checks.py`)

Command: `python tests\api_checks.py`, then `echo $LASTEXITCODE`.

```
OK  eta_pipeline.joblib starts with build_features
OK  cancel_pipeline.joblib starts with build_features
OK  GET / -> 200
OK  GET /health -> 200
OK  GET /info -> 200
OK  POST /predict/eta -> 200
OK  POST /predict/cancel-risk -> 200
OK  items = 0 -> 422
OK  weather = snow -> 422
OK  row 0: API ETA 49.896069 = offline 49.896069; API probability 0.019326142 = offline 0.019326142
OK  row 1: API ETA 58.919737 = offline 58.919737; API probability 0.198574256 = offline 0.198574256
OK  row 2: API ETA 57.355403 = offline 57.355403; API probability 0.011291289 = offline 0.011291289
OK  row 3: API ETA 37.609743 = offline 37.609743; API probability 0.007264877 = offline 0.007264877
OK  row 4: API ETA 58.341679 = offline 58.341679; API probability 0.526086707 = offline 0.526086707
OK  POST /support/ask (normal question) -> 200, refused=False
OK  injection attempt refused: {'input_level1': 'block', 'input_level2': None, 'retrieval': 'not_run', 'threshold': 'not_run', 'output_guard': 'unchanged'}
ALL API CHECKS PASSED
```

Exit status: `0`.

What this shows: both saved pipelines start with `build_features`; all endpoints return 200 for valid input; an invalid body returns 422; for five rows of `data/test.csv` with no missing value in any column the model uses, the API's ETA and cancel probability equal the offline pipeline's output to within 1e-9 (the test asserts this); and the injection attempt to `/support/ask` is refused by the keyword level of the input guard before any retrieval runs.

## 2. Release gates (`mlops/pipeline_gates.py`)

### Passing run

Command: `python mlops\pipeline_gates.py`

```
[PASS] data-quality gate
[PASS] model gate
[PASS] output gate
RELEASE ALLOWED
```

Exit status: `0`.

### Deliberately failing run

Command: `python mlops\pipeline_gates.py --demo-fail`. This runs the data-quality gate on a copy of the training data in which `distance_km` is the same value in every row.

```
[FAIL] data-quality gate: constant feature(s): distance_km, distance_band
[PASS] model gate
[PASS] output gate
RELEASE BLOCKED
```

Exit status: `1`. The reasons name both the constant column and the `distance_band` feature that is derived from it.

### Minority-class threshold

The 5 percent minority-share limit is a configurable parameter (`--min-minority`) because a naturally rare event, such as cancellation in a well-run service, can legitimately fall below 5 percent, and a fixed limit would then block a healthy release for the wrong reason. In this run the data passed with the default of 0.05.

## 3. Latency, metrics and prediction logs (`mlops/load_test.py`)

Command: `python mlops\load_test.py`. It sends 200 simulated requests (alternating `/predict/eta` and `/predict/cancel-risk`, rows from `data/test.csv`) through the FastAPI test client.

| Requests | P50 ms | P95 ms | P99 ms |
|---:|---:|---:|---:|
| 200 | 14.04 | 30.34 | 44.57 |

Total predictions 200, total errors 0, share of the last 100 cancel-risk predictions that were flagged: 0.13.

The P99 matters more than the average because it shows how slow the worst 1 percent of requests are, which the average hides, and those slow requests are what customers and timeouts actually notice. The first request is slower (about 159 ms) because the first prediction warms up the pipeline.

### 20 sample log lines (`logs/predictions.jsonl`)

Each line has timestamp, model version, endpoint, prediction, confidence and latency in milliseconds. No request body, personal data or key is written. For `/predict/eta` the confidence is null because the regression model gives a single estimate and no probability; for `/predict/cancel-risk` the confidence is the probability of the predicted label.

```
{"timestamp": "2026-12-19T17:14:16.281379+00:00", "model_version": "eta-1.0", "endpoint": "/predict/eta", "prediction": 49.896, "confidence": null, "latency_ms": 158.949}
{"timestamp": "2026-12-19T17:14:16.310717+00:00", "model_version": "cancel-1.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.8014, "latency_ms": 17.954}
{"timestamp": "2026-12-19T17:14:16.334134+00:00", "model_version": "eta-1.0", "endpoint": "/predict/eta", "prediction": 57.355, "confidence": null, "latency_ms": 17.344}
{"timestamp": "2026-12-19T17:14:16.359031+00:00", "model_version": "cancel-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9927, "latency_ms": 18.486}
{"timestamp": "2026-12-19T17:14:16.383889+00:00", "model_version": "eta-1.0", "endpoint": "/predict/eta", "prediction": 58.342, "confidence": null, "latency_ms": 19.73}
{"timestamp": "2026-12-19T17:14:16.416972+00:00", "model_version": "cancel-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9893, "latency_ms": 24.523}
{"timestamp": "2026-12-19T17:14:16.445766+00:00", "model_version": "eta-1.0", "endpoint": "/predict/eta", "prediction": 77.974, "confidence": null, "latency_ms": 21.109}
{"timestamp": "2026-12-19T17:14:16.471100+00:00", "model_version": "cancel-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9494, "latency_ms": 17.496}
{"timestamp": "2026-12-19T17:14:16.493489+00:00", "model_version": "eta-1.0", "endpoint": "/predict/eta", "prediction": 59.024, "confidence": null, "latency_ms": 19.573}
{"timestamp": "2026-12-19T17:14:16.515915+00:00", "model_version": "cancel-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9518, "latency_ms": 14.59}
{"timestamp": "2026-12-19T17:14:16.537971+00:00", "model_version": "eta-1.0", "endpoint": "/predict/eta", "prediction": 59.771, "confidence": null, "latency_ms": 14.624}
{"timestamp": "2026-12-19T17:14:16.558397+00:00", "model_version": "cancel-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9858, "latency_ms": 15.4}
{"timestamp": "2026-12-19T17:14:16.576652+00:00", "model_version": "eta-1.0", "endpoint": "/predict/eta", "prediction": 61.903, "confidence": null, "latency_ms": 14.149}
{"timestamp": "2026-12-19T17:14:16.596883+00:00", "model_version": "cancel-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9824, "latency_ms": 15.603}
{"timestamp": "2026-12-19T17:14:16.624545+00:00", "model_version": "eta-1.0", "endpoint": "/predict/eta", "prediction": 43.645, "confidence": null, "latency_ms": 20.788}
{"timestamp": "2026-12-19T17:14:16.641547+00:00", "model_version": "cancel-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8882, "latency_ms": 13.074}
{"timestamp": "2026-12-19T17:14:16.660756+00:00", "model_version": "eta-1.0", "endpoint": "/predict/eta", "prediction": 41.357, "confidence": null, "latency_ms": 13.842}
{"timestamp": "2026-12-19T17:14:16.711171+00:00", "model_version": "cancel-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.9187, "latency_ms": 44.513}
{"timestamp": "2026-12-19T17:14:16.763145+00:00", "model_version": "eta-1.0", "endpoint": "/predict/eta", "prediction": 61.661, "confidence": null, "latency_ms": 42.664}
{"timestamp": "2026-12-19T17:14:16.799775+00:00", "model_version": "cancel-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8848, "latency_ms": 25.083}
```

## 4. Docker

Commands:

```
docker build -t order-intelligence .
docker run -d -p 8000:8000 --name oi order-intelligence
curl.exe http://localhost:8000/health
```

Result of the `/health` call: HTTP 200, body `{"status":"ok"}`, served by uvicorn.

`/support/ask` was not called inside the container. The Chroma store is excluded by `.dockerignore`, so in the container that endpoint returns the refusal text with `refused` true until the index is rebuilt with `scripts/partD_build_index.py`.