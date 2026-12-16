import json
from pathlib import Path
import pandas as pd

from app.retrieval import bm25_search, dense_search, rerank_search, rrf_search


def get_rank(hits: list[dict], expected_id: str) -> int | str:
    for idx, h in enumerate(hits, start=1):
        if h["doc_id"] == expected_id:
            return idx
    return "miss"


def hit_at_k(ranks: list[int | str], k: int = 3) -> float:
    return sum(1 for r in ranks if isinstance(r, int) and r <= k) / len(ranks)


def mrr(ranks: list[int | str]) -> float:
    return sum((1.0 / r) if isinstance(r, int) else 0.0 for r in ranks) / len(ranks)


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

    df = pd.DataFrame(rows)
    print(df.to_markdown(index=False))

    summary_rows = []
    for name in retrievers:
        summary_rows.append(
            {
                "Retriever": name,
                "Hit@3": f"{hit_at_k(rank_lists[name], 3):.2%}",
                "MRR": f"{mrr(rank_lists[name]):.4f}",
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    print("\n" + summary_df.to_markdown(index=False))


if __name__ == "__main__":
    main()