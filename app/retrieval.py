import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
EMBED_MODEL = "all-MiniLM-L6-v2"
STORE = ROOT / "chroma_store"
COLLECTION = "help_center"

_embedder = None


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