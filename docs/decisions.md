# Decision records and risk register

## DR-1: Choose the cancel-risk threshold by business cost, not at 0.5

**Context.** Only about 6.5 percent of orders are cancelled. A cancellation that is not flagged costs INR 120 (a wasted rider dispatch); a flag on an order that would have been completed costs INR 15 (a proactive confirmation call). At the default threshold of 0.5 the model flags almost nothing (test recall 0.0828).

**Decision.** Sweep thresholds from 0.05 to 0.95 on out-of-fold training probabilities, compute the expected cost per 1,000 orders for each, and use the cheapest one: 0.13, saved in `models/cancel_threshold.json`.

**Consequence.** On the test set recall rises from 0.0828 to 0.5159 and cost falls from INR 7,268 to INR 5,268 per 1,000 orders. The price is more false alarms (232 against 7) and low precision (0.2588), so the service must keep the action cheap and never refuse an order because of a flag.

## DR-2: Put `build_features` inside both saved pipelines

**Context.** If training and serving build features in different code, the live model can silently see different inputs from the ones it learned from (training-serving skew). The restaurant frequency counts must also come from the training set, never from a request.

**Decision.** Both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib` start with `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. The API calls the saved pipeline directly and has no feature code of its own.

**Consequence.** `tests/api_checks.py` shows the API output equals the offline output to within 1e-9 on five test rows. The cost is that the API must import `src.features`, so `src/` and `data/restaurants.csv` have to be in the Docker image.

## DR-3: Use a small local model and a similarity threshold for the support assistant

**Context.** The assistant must run on free local resources and must not invent policy.

**Decision.** Use Qwen2.5-1.5B-Instruct with greedy decoding, retrieval by dense search, BM25 and reciprocal rank fusion followed by a cross-encoder, and refuse when the top dense similarity is below 0.30 (the threshold with the best combined rate in the sweep).

**Consequence.** All 16 golden questions pass the guard and 6 of 8 out-of-scope questions are refused, but the 1.5B model often gives wrong or vague answers and is also a weak judge (human and judge scores differ by 1.75 on average). A larger model or a query rewrite would be the next improvement.

## DR-4: Report retrieval failures honestly instead of tuning the data

**Context.** Two golden questions are missed because customers use different words from the policies ("delivery partner" against "rider"; the reranker demoted the correct refund policy).

**Decision.** Do not edit `help_center.json` or write the golden questions' wording into the prompt, because that would raise the score without making the system better. Document the failures and the fixes that would work (an alias list or a query rewrite).

**Consequence.** Hit Rate at 3 stays at 87.5 percent for the best retrievers, and the evaluation shows where the system really fails.

## DR-5: Store no identifiers in prediction logs

**Context.** Monitoring needs time, version, prediction, confidence and latency. Pseudonymised identifiers can still be linked back to a person.

**Decision.** Each log line has only those fields; no request body, customer, restaurant or order identifier and no key is written.

**Consequence.** A single customer's predictions cannot be traced for debugging, and for that reason the API returns the model version in every response.

## Risk register

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Input drift (distance, weather) makes both models unreliable | Medium | High | `mlops/drift.py` weekly; retrain rule in the report; release gates before any new model |
| Low precision of cancel-risk flags causes call fatigue | High | Medium | Cheap action in the Medium band; human agent only in the High band; review band limits monthly |
| Small LLM gives wrong or invented policy answers | High | High | Answer only from retrieved context, similarity-threshold guard, output guard, human check of sampled answers |
| Keyword prompt-injection check misses rephrasings | Medium | Medium | Second-level model check; keep the input guard test set growing |
| Personal data in free text (tickets, questions) | Medium | High | Output guard masks emails, phone and card numbers; logs never store the text |
| Fairness gaps between cities hidden by few positives | Medium | Medium | Report TPR and selection rate by city each release; use more data before changing thresholds |
| Chroma store or models missing in the container | Medium | Low | `/support/ask` returns the refusal text; rebuild with `scripts/partD_build_index.py` |