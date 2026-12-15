import json
import re
from app.llm import generate

ALLOWED_CATEGORIES = frozenset(
    {
        "delivery_delay",
        "refund",
        "wrong_item",
        "payment_failure",
        "food_quality",
        "account",
    }
)


def _extract_json_object(raw_text: str) -> dict | None:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[^{}]*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return None


def classify_ticket(text: str, prompt_template: str) -> dict:
    formatted_prompt = prompt_template.replace("{ticket_text}", str(text))
    raw_response = generate(formatted_prompt, max_new_tokens=20)
    parsed = _extract_json_object(raw_response)

    if (
        parsed is None
        or set(parsed.keys()) != {"category"}
        or not isinstance(parsed.get("category"), str)
        or parsed["category"] not in ALLOWED_CATEGORIES
    ):
        return {
            "category": None,
            "valid": False,
            "raw_response": raw_response,
        }

    return {
        "category": parsed["category"],
        "valid": True,
        "raw_response": raw_response,
    }