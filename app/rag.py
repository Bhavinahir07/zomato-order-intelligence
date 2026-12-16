from app.llm import generate
from app.retrieval import dense_search

RAG_PROMPT_TEMPLATE = """Answer the question in 1 to 2 concise sentences using ONLY the exact facts in the Policies below.
Rules:
- Cite the matching policy ID in brackets (e.g., [ZPOL-RF-01]).
- Do NOT add extra steps, tips, or details not explicitly written in the Policies.
- If none of the Policies answer the question, reply ONLY: "I don't have a specific policy covering that in our help center."

Policies:
{context}

Question: {question}
Answer (1-2 sentences, cite policy ID):"""


def answer_question(
    question: str,
    k: int = 3,
    category: str | None = None,
    min_similarity: float = 0.25,
    max_new_tokens: int = 128,
) -> dict:
    hits = dense_search(question, k=k, category=category)
    relevant = [h for h in hits if h["similarity"] >= min_similarity]

    if not relevant:
        return {
            "question": question,
            "answer": "I don't have a specific policy covering that in our help center.",
            "sources": hits,
            "grounded": False,
        }

    context = "\n".join(f"- {h['text']}" for h in relevant)
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
    answer = generate(prompt, max_new_tokens=max_new_tokens)

    return {
        "question": question,
        "answer": answer,
        "sources": relevant,
        "grounded": True,
    }