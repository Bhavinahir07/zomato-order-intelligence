from pathlib import Path

from app.llm import generate
from app.retrieval import dense_search, rerank_search

ROOT = Path(__file__).resolve().parent.parent
PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"
REFUSAL_MESSAGE = "I don't have information about that. Please contact support."


def load_rag_prompt() -> str:
    return PROMPT_PATH.read_text(encoding="utf-8")


def top_dense_similarity(question: str) -> float:
    hits = dense_search(question, k=1)
    if not hits:
        return 0.0
    return float(hits[0]["similarity"])


def answer(
    question: str,
    k: int = 3,
    threshold: float = 0.30,
    max_new_tokens: int = 160,
) -> dict:
    top_sim = top_dense_similarity(question)
    if top_sim < threshold:
        return {
            "question": question,
            "answer": REFUSAL_MESSAGE,
            "refused": True,
            "top_dense_similarity": top_sim,
            "sources": [],
        }

    retrieved = rerank_search(question, k=10)[:k]
    context = "\n".join(f"- {item['text']}" for item in retrieved)
    prompt_template = load_rag_prompt()
    prompt = prompt_template.format(context=context, question=question)
    response = generate(prompt, max_new_tokens=max_new_tokens)

    return {
        "question": question,
        "answer": response,
        "refused": False,
        "top_dense_similarity": top_sim,
        "sources": retrieved,
    }