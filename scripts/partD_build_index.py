import numpy as np
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.retrieval import EMBED_MODEL, embed, get_collection, load_docs
from src.report import write_from_marker

PATH = "reports/partD_support_assistant.md"
MARKER = "<!-- INDEX -->"

docs = load_docs()
texts = [d["indexed"] for d in docs]
vectors = embed(texts)

assert vectors.shape == (len(docs), 384), "unexpected vector size"
norms = np.linalg.norm(vectors.astype("float64"), axis=1)
assert np.abs(norms - 1).max() < 1e-6, "a vector does not have unit length"
print("Vectors:", vectors.shape, "| largest deviation of a length from 1:", float(np.abs(norms - 1).max()))

longest_text = max(len(d["text"]) for d in docs)
longest_indexed = max(len(d["indexed"]) for d in docs)
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
chunks_text = [len(splitter.split_text(d["text"])) for d in docs]
chunks_indexed = [len(splitter.split_text(d["indexed"])) for d in docs]
assert all(n == 1 for n in chunks_text + chunks_indexed), "a document was split into several chunks"
print("Longest policy text:", longest_text, "| longest indexed string:", longest_indexed, "| all 18 documents stay one chunk")

collection = get_collection(fresh=True)
collection.add(
    ids=[d["doc_id"] for d in docs],
    embeddings=vectors.tolist(),
    documents=texts,
    metadatas=[{"category": d["category"]} for d in docs],
)
count = collection.count()
print("Collection count:", count)

query = "How long does a refund take?"
result = collection.query(query_embeddings=embed([query]).tolist(), n_results=3, where={"category": "RF"})
filtered = pd.DataFrame(
    {
        "doc_id": result["ids"][0],
        "similarity": [round(1 - d, 4) for d in result["distances"][0]],
        "indexed text": result["documents"][0],
    }
)
print(filtered.to_string(index=False))

lengths = pd.DataFrame(
    {
        "what is measured": ["policy text alone", "indexed string '<doc_id>: <text>'"],
        "longest, in characters": [longest_text, longest_indexed],
        "chunks per document at chunk size 300": ["1 for all 18", "1 for all 18"],
    }
)

note_index = ""

sections = [
    "## Retrieval index",
    f"Embedding model: {EMBED_MODEL} ({vectors.shape[1]} dimensions, normalised embeddings, the same model for documents and questions). "
    "Every document is indexed as the string '<doc_id>: <text>'. The assertions that all vectors have the expected size and unit length "
    "(within 1e-6) passed.\n\n"
    + lengths.to_markdown(index=False)
    + "\n\n" + note_index,
    f"ChromaDB collection (persisted in chroma_store, cosine distance, similarity = 1 - distance). Collection count: {count}.\n\n"
    f"Query restricted by metadata (category RF, refund policies only): '{query}'\n\n" + filtered.to_markdown(index=False),
]
write_from_marker(MARKER, sections, PATH)