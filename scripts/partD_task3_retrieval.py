import json
from pathlib import Path
import pandas as pd

from app.retrieval import bm25_search, dense_search, rerank_search, rrf_search

REPORT_PATH = Path("reports/partD_support_assistant.md")
MARKER = "<!-- RETRIEVAL -->"

FAILURE_ANALYSES = """### Failure Analyses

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
"""


def get_rank(hits: list[dict], expected_id: str) -> int | str:
    for idx, h in enumerate(hits, start=1):
        if h["doc_id"] == expected_id:
            return idx
    return "miss"


def hit_at_k(ranks: list[int | str], k: int = 3) -> float:
    return sum(1 for r in ranks if isinstance(r, int) and r <= k) / len(ranks)


def mrr(ranks: list[int | str]) -> float:
    return sum((1.0 / r) if isinstance(r, int) else 0.0 for r in ranks) / len(ranks)


def write_section(section_md: str) -> None:
    existing = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    block = f"{MARKER}\n{section_md.strip()}\n"
    if MARKER in existing:
        head = existing.split(MARKER)[0].rstrip()
        updated = f"{head}\n\n{block}" if head else block
    else:
        updated = f"{existing.rstrip()}\n\n{block}" if existing.strip() else block
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main() -> None:
    golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))

    retrievers = {
        "Dense": lambda q: dense_search(q, k=10),
        "BM25": lambda q: bm25_search(q, k=10),
        "RRF (k=60)": lambda q: rrf_search(q, k=10, rrf_k=60),
        "RRF + Rerank": lambda q: rerank_search(q, k=10, rrf_k=60),
    }

    rows = []
    rank_lists = {name: [] for name in retrievers}

    for i, item in enumerate(golden, start=1):
        q = item["question"]
        exp = item["expected_doc_id"]
        row = {"#": i, "Expected": exp, "Question": q}
        for name, fn in retrievers.items():
            r = get_rank(fn(q), exp)
            rank_lists[name].append(r)
            row[name] = r
        rows.append(row)

    rank_table = pd.DataFrame(rows).to_markdown(index=False)
    summary_rows = [
        {
            "Retriever": name,
            "Hit@3": f"{hit_at_k(rank_lists[name], 3):.2%}",
            "MRR": f"{mrr(rank_lists[name]):.4f}",
        }
        for name in retrievers
    ]
    summary_table = pd.DataFrame(summary_rows).to_markdown(index=False)

    print(rank_table)
    print("\n" + summary_table)

    section_md = f"""## Task 3 — Retrieval Strategies and Measurement

### 16-Question Rank Comparison

{rank_table}

### Summary Metrics

{summary_table}

{FAILURE_ANALYSES}"""
    write_section(section_md)
    print(f"\nUpdated {REPORT_PATH} under {MARKER}")


if __name__ == "__main__":
    main()