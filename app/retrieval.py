import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

import math
import re
from sentence_transformers import CrossEncoder

ROOT = Path(__file__).resolve().parent.parent
EMBED_MODEL = "all-MiniLM-L6-v2"
STORE = ROOT / "chroma_store"
COLLECTION = "help_center"

_embedder = None
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_reranker = None


def embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def embed(texts):
    return embedder().encode(texts, normalize_embeddings=True)


def load_docs():
    with open(ROOT / "data" / "help_center.json", encoding="utf-8") as f:
        raw = json.load(f)
    return [
        {
            "doc_id": d["doc_id"],
            "text": d["text"],
            "indexed": f"{d['doc_id']}: {d['text']}",
            "category": d["doc_id"].split("-")[1],
        }
        for d in raw
    ]


def get_collection(fresh=False):
    client = chromadb.PersistentClient(path=str(STORE))
    if fresh:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    try:
        return client.get_or_create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
    except TypeError:
        return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def dense_search(query, k=10, category=None):
    where = {"category": category} if category else None
    result = get_collection().query(query_embeddings=embed([query]).tolist(), n_results=k, where=where)
    return [
        {"doc_id": doc_id, "similarity": 1 - distance, "text": text}
        for doc_id, distance, text in zip(result["ids"][0], result["distances"][0], result["documents"][0])
    ]

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_search(query: str, k: int = 10, category: str | None = None, k1: float = 1.5, b: float = 0.75) -> list[dict]:
    docs = load_docs()
    if category:
        docs = [d for d in docs if d["category"] == category]
    if not docs:
        return []

    corpus_tokens = [tokenize(d["indexed"]) for d in docs]
    n_docs = len(corpus_tokens)
    avgdl = sum(len(t) for t in corpus_tokens) / n_docs if n_docs else 1.0

    df = {}
    for tokens in corpus_tokens:
        for term in set(tokens):
            df[term] = df.get(term, 0) + 1

    q_terms = tokenize(query)
    scored = []
    for doc, tokens in zip(docs, corpus_tokens):
        tf_map = {}
        for tok in tokens:
            tf_map[tok] = tf_map.get(tok, 0) + 1

        score = 0.0
        dl = len(tokens)
        for term in q_terms:
            if term not in df:
                continue
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((tf * (k1 + 1.0)) / denom)

        if score > 0:
            scored.append({"doc_id": doc["doc_id"], "score": score, "text": doc["indexed"]})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


def rrf_search(query: str, k: int = 10, rrf_k: int = 60, category: str | None = None) -> list[dict]:
    dense_hits = dense_search(query, k=10, category=category)
    bm25_hits = bm25_search(query, k=10, category=category)

    by_id = {}
    rrf_scores = {}

    for rank, hit in enumerate(dense_hits, start=1):
        did = hit["doc_id"]
        by_id[did] = hit["text"]
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (rrf_k + rank)

    for rank, hit in enumerate(bm25_hits, start=1):
        did = hit["doc_id"]
        by_id[did] = hit["text"]
        rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (rrf_k + rank)

    fused = [
        {"doc_id": did, "score": sc, "text": by_id[did]}
        for did, sc in rrf_scores.items()
    ]
    fused.sort(key=lambda x: x["score"], reverse=True)
    return fused[:k]


def reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL)
    return _reranker


def rerank_search(query: str, k: int = 10, rrf_k: int = 60, category: str | None = None) -> list[dict]:
    candidates = rrf_search(query, k=10, rrf_k=rrf_k, category=category)
    if not candidates:
        return []

    pairs = [[query, c["text"]] for c in candidates]
    scores = reranker().predict(pairs)
    reranked = [
        {"doc_id": c["doc_id"], "score": float(s), "text": c["text"]}
        for c, s in zip(candidates, scores)
    ]
    reranked.sort(key=lambda x: x["score"], reverse=True)
    return reranked[:k]