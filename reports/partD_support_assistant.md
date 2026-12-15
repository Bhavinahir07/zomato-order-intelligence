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
