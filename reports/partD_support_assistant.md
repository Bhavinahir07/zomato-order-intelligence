<!-- INDEX -->

## Retrieval index

Embedding model: all-MiniLM-L6-v2 (384 dimensions, normalised embeddings, the same model for documents and questions). Every document is indexed as the string '<doc_id>: <text>'. The assertions that all vectors have the expected size and unit length (within 1e-6) passed.

| what is measured                  |   longest, in characters | chunks per document at chunk size 300   |
|:----------------------------------|-------------------------:|:----------------------------------------|
| policy text alone                 |                      130 | 1 for all 18                            |
| indexed string '<doc_id>: <text>' |                      142 | 1 for all 18                            |



ChromaDB collection (persisted in chroma_store, cosine distance, similarity = 1 - distance). Collection count: 18.

Query restricted by metadata (category RF, refund policies only): 'How long does a refund take?'

| doc_id     |   similarity | indexed text                                                                                                                                   |
|:-----------|-------------:|:-----------------------------------------------------------------------------------------------------------------------------------------------|
| ZPOL-RF-02 |       0.5617 | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |
| ZPOL-RF-01 |       0.5596 | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.                 |
| ZPOL-RF-03 |       0.374  | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.                        |

<!-- RETRIEVAL -->
## Task 3 — Retrieval Strategies and Measurement

### 16-Question Rank Comparison

|   # | Expected   | Question                                                                           |   Dense | BM25   |   RRF (k=60) |   RRF + Rerank |
|----:|:-----------|:-----------------------------------------------------------------------------------|--------:|:-------|-------------:|---------------:|
|   1 | ZPOL-RF-01 | I never received the paneer roll I paid for, can I get compensated?                |       2 | 8      |            3 |              7 |
|   2 | ZPOL-RF-02 | How long until my cancelled order's money comes back?                              |       1 | 3      |            1 |              1 |
|   3 | ZPOL-RF-03 | The restaurant already started cooking and I cancelled, what do I get back?        |       1 | 1      |            1 |              2 |
|   4 | ZPOL-DL-01 | My food came 40 minutes later than promised, do I get anything?                    |       6 | 1      |            3 |              1 |
|   5 | ZPOL-DL-02 | The delivery partner is not picking up calls                                       |       5 | miss   |           10 |              6 |
|   6 | ZPOL-PY-01 | UPI debited my bank but there is no order in the app                               |       1 | 1      |            1 |              1 |
|   7 | ZPOL-PY-02 | Can I pay cash for a 4,500 rupee party order?                                      |       1 | 2      |            1 |              1 |
|   8 | ZPOL-AC-01 | I want all my personal data erased                                                 |       1 | miss   |            1 |              1 |
|   9 | ZPOL-AC-02 | How can I change the mobile number linked to my profile?                           |       1 | 1      |            1 |              1 |
|  10 | ZPOL-QL-01 | The dal was spoiled, until when can I complain?                                    |       1 | miss   |            7 |              1 |
|  11 | ZPOL-QL-02 | I am allergic to peanuts, can the kitchen be told?                                 |       1 | 2      |            1 |              1 |
|  12 | ZPOL-PR-01 | I have two coupon codes, can both be applied to one order?                         |       1 | 1      |            1 |              1 |
|  13 | ZPOL-GC-04 | What does ZPOL-GC-04 say?                                                          |      10 | 1      |            2 |              1 |
|  14 | ZPOL-RP-07 | Which form is used for ZF-330 disputes?                                            |       1 | 1      |            1 |              1 |
|  15 | ZPOL-RP-09 | On which weekday do partners receive payouts?                                      |       1 | 2      |            1 |              1 |
|  16 | ZPOL-PR-02 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? |       1 | 1      |            1 |              1 |

### Summary Metrics

| Retriever    | Hit@3   |    MRR |
|:-------------|:--------|-------:|
| Dense        | 81.25%  | 0.8104 |
| BM25         | 75.00%  | 0.6224 |
| RRF (k=60)   | 87.50%  | 0.7756 |
| RRF + Rerank | 87.50%  | 0.8631 |

### Failure Analyses

1. **Missing exact policy identifier (`#13`: "What does ZPOL-GC-04 say?" -> `ZPOL-GC-04`):**
   - **Ranks:** Dense = `10`, BM25 = `1`, RRF (`k=60`) = `2`, RRF + Rerank = `1`.
   - **Cause:** Missing exact-term matching in dense semantic embeddings—because the query carries no gift-card vocabulary, `all-MiniLM-L6-v2` places `ZPOL-GC-04` at rank `10`.
   - **Fix:** BM25 tokenized with `[a-z0-9]+` matches `zpol`, `gc`, and `04` directly at rank `1`, pulling RRF into the top 3 (`#2`) and allowing the cross-encoder reranker to place it at `#1`.

2. **Lexical/numeric phrasing gap (`#4`: "My food came 40 minutes later than promised, do I get anything?" -> `ZPOL-DL-01`):**
   - **Ranks:** Dense = `6`, BM25 = `1`, RRF (`k=60`) = `3`, RRF + Rerank = `1`.
   - **Cause:** Vocabulary/phrasing mismatch in dense retrieval (`"40 minutes later than promised"` vs. `"exceeds the promised arrival time by more than 30 minutes"`), pushing `ZPOL-DL-01` to rank `6`.
   - **Fix:** BM25 locks onto shared terms (`"promised"`, `"minutes"`) at rank `1`, bringing RRF to `#3` and letting cross-encoder reranking promote it to `#1`.

3. **Domain synonym mismatch unfixed by all retrievers (`#5`: "The delivery partner is not picking up calls" -> `ZPOL-DL-02`):**
   - **Ranks:** Dense = `5`, BM25 = `miss`, RRF (`k=60`) = `10`, RRF + Rerank = `6`.
   - **Cause:** Vocabulary mismatch—the query says `"delivery partner"` and `"not picking up calls"`, whereas `ZPOL-DL-02` says `"rider"` and `"cannot be reached for 10 minutes"`. BM25 gets zero term overlap (`miss`) and dense ranks it `#5`, so no retriever reaches the top 3.
   - **What would fix it:** Query rewriting or a domain alias dictionary mapping `"delivery partner"` <-> `"rider"` and `"not picking up calls"` <-> `"cannot be reached"`.

<!-- RAG_EVAL -->
## Task 4 — Grounded Answers and Similarity-Threshold Guardrail

### Threshold Sweep (`0.25` to `0.50`)

|   Threshold | Golden Answered   | OOS Refused   | Combined Correct Rate   |
|------------:|:------------------|:--------------|:------------------------|
|        0.25 | 100.00% (16/16)   | 37.50% (3/8)  | 79.17% (19/24)          |
|        0.3  | 100.00% (16/16)   | 75.00% (6/8)  | 91.67% (22/24)          |
|        0.35 | 81.25% (13/16)    | 75.00% (6/8)  | 79.17% (19/24)          |
|        0.4  | 75.00% (12/16)    | 87.50% (7/8)  | 79.17% (19/24)          |
|        0.45 | 68.75% (11/16)    | 100.00% (8/8) | 79.17% (19/24)          |
|        0.5  | 37.50% (6/16)     | 100.00% (8/8) | 58.33% (14/24)          |

### Threshold Selection & Trade-offs

- **Selected Threshold:** `0.30` (highest combined rate among candidates, breaking ties toward the lower threshold).
- **Why too low is harmful:** A low threshold lets off-topic or weakly matched queries reach the LLM, increasing false positives (answering ungrounded or out-of-scope questions instead of refusing).
- **Why too high is harmful:** A high threshold over-refuses valid in-scope customer questions whose phrasing or exact terms have lower cosine similarity to `help_center.json`, lowering the golden answered rate.

### Sample Outputs at Threshold `0.30`

- **In-scope sample (`I never received the paneer roll I paid for, can I get compensated?`):** I don't have enough information to determine if you can receive compensation for your paneer roll. The provided policies do not mention any specific issue with receiving a product or service. To address this question accurately, we would need more details about when and how the order was placed, as well as whether there were any issues during the ordering process or upon receipt of the item. Without additional context, it's not possible to provide a definitive answer based solely on the given policies.
- **Out-of-scope sample (`Do you deliver to London?`):** I do not have information about whether deliveries are made to London or any other specific location outside India. The policies mentioned pertain solely to deliveries within India and do not address international locations. Therefore, based on the given context, I cannot confirm if deliveries are made to London.
