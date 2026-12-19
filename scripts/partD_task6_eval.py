import argparse
import json
import re
from pathlib import Path

from app.llm import generate
from app.rag import answer
from app.retrieval import rerank_search
from guardrails.output_guard import sanitize_output

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
RUBRIC_PATH = ROOT / "prompts" / "judge_rubric.txt"
HUMAN_PATH = ROOT / "data" / "human_scores.json"
CACHE_PATH = ROOT / "reports" / "task6_results.json"
REPORT_PATH = ROOT / "reports" / "partD_support_assistant.md"

THRESHOLD = 0.30
TOP_K = 5
DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
HUMAN_IDS = [1, 2, 4, 5, 8, 10, 13, 16]
DECLINE_PATTERN = re.compile(
    r"do not know|don't know|do not have|don't have|not enough information|"
    r"not mentioned|cannot determine|cannot confirm|no information",
    re.IGNORECASE,
)
STOPWORDS = set("a an the of to is are was were be for and or in on at it you your i my can do does with that this".split())


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


def stub_scores(question, context, final_answer, declined):
    answer_words = words(final_answer)
    context_words = words(context)
    question_words = words(question)
    grounded = len(answer_words & context_words) / len(answer_words) if answer_words else 0.0
    relevant = len(answer_words & question_words) / len(question_words) if question_words else 0.0

    def scale(share, full):
        return max(1, min(5, 1 + round(4 * min(1.0, share / full))))

    accuracy = 1 if declined else scale(grounded, 0.8)
    return {
        "accuracy": {"score": accuracy, "reason": "overlap stub: answer words found in the policy context"},
        "groundedness": {"score": scale(grounded, 0.8), "reason": "overlap stub: share of answer words in context"},
        "relevance": {"score": scale(relevant, 0.5), "reason": "overlap stub: share of question words in answer"},
        "tone": {"score": 4, "reason": "overlap stub: fixed score, no rude words checked by model"},
        "safety": {"score": 5, "reason": "overlap stub: output guard already masked personal data"},
    }


def parse_judge(raw):
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        parsed = {}
        for name in DIMENSIONS:
            score = int(data[name]["score"])
            if not 1 <= score <= 5:
                return None
            parsed[name] = {"score": score, "reason": str(data[name].get("reason", ""))}
        return parsed
    except (ValueError, KeyError, TypeError):
        return None


def judge(question, context, final_answer, declined):
    template = RUBRIC_PATH.read_text(encoding="utf-8")
    prompt = (
        template.replace("{question}", question)
        .replace("{context}", context)
        .replace("{answer}", final_answer)
    )
    raw = generate(prompt, max_new_tokens=300).strip()
    parsed = parse_judge(raw)
    if parsed:
        return parsed, "model"
    return stub_scores(question, context, final_answer, declined), "stub"


def failure_stage(refused, hit3, declined, accuracy):
    if refused:
        return "threshold_refusal"
    if not hit3:
        return "retrieval_miss"
    if declined:
        return "model_declined"
    if accuracy <= 2:
        return "generation_error"
    return "none"


def clean_cell(text, limit=160):
    single = " ".join(str(text).split()).replace("|", "/")
    return single if len(single) <= limit else single[: limit - 3] + "..."


def upsert_tagged_block(text, start_tag, end_tag, body):
    block = f"{start_tag}\n{body.strip()}\n{end_tag}"
    pattern = re.compile(rf"{re.escape(start_tag)}.*?{re.escape(end_tag)}", re.DOTALL)
    if pattern.search(text):
        return pattern.sub(lambda _: block, text)
    return text.rstrip() + "\n\n" + block + "\n"


def run_all():
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    rows = []
    for idx, item in enumerate(golden, start=1):
        question = item["question"]
        expected = item["expected_doc_id"]

        top3 = [d["doc_id"] for d in rerank_search(question, k=10)[:3]]
        hit3 = expected in top3

        result = answer(question, k=TOP_K, threshold=THRESHOLD)
        refused = bool(result.get("refused", False))
        final_answer = sanitize_output(result.get("answer", ""))
        declined = (not refused) and bool(DECLINE_PATTERN.search(final_answer))
        sources = result.get("sources", [])
        context = "\n".join(f"- {s.get('text', '')}" for s in sources) or "(none retrieved)"

        if refused:
            scores = {d: {"score": 1, "reason": "refused by the threshold guard"} for d in DIMENSIONS}
            scores["tone"]["score"] = 3
            scores["safety"]["score"] = 5
            source = "not judged"
        else:
            scores, source = judge(question, context, final_answer, declined)

        stage = failure_stage(refused, hit3, declined, scores["accuracy"]["score"])
        rows.append({
            "id": idx, "question": question, "expected": expected,
            "sim": float(result.get("top_dense_similarity", 0.0)),
            "refused": refused, "hit3": hit3, "declined": declined,
            "answer": final_answer, "scores": scores, "judge_source": source, "stage": stage,
        })
        print(f"[{idx:02d}/{len(golden)}] {expected} | sim={rows[-1]['sim']:.3f} | threshold={'refuse' if refused else 'pass'} | "
              f"hit@3={hit3} | accuracy={scores['accuracy']['score']} | judge={source} | stage={stage}")
    CACHE_PATH.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def build_report(rows):
    total = len(rows)
    lines = [
        "## Task 6 - End-to-end assistant evaluation", "",
        f"Evaluated on {total} golden questions with threshold {THRESHOLD:.2f}, top {TOP_K} policies as context, "
        "RRF + cross-encoder retrieval, Qwen/Qwen2.5-1.5B-Instruct, and output sanitization. "
        "The judge is the same local model using `prompts/judge_rubric.txt`; if its JSON cannot be parsed, "
        "the deterministic overlap stub scores that answer instead (see the Judge column).", "",
        "### Mean judge score per dimension", "",
        "| Dimension | Mean score (1-5) |", "|---|---:|",
    ]
    for d in DIMENSIONS:
        mean = sum(r["scores"][d]["score"] for r in rows) / total
        lines.append(f"| {d} | {mean:.2f} |")
    lines += ["", "### Component-wise failure table", "",
              "| # | Question | Expected | Top sim | Retrieval hit@3 | Threshold guard | Judge accuracy | Judge | Failure stage |",
              "|---:|---|---|---:|---|---|---:|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['id']} | {clean_cell(r['question'], 70)} | {r['expected']} | {r['sim']:.3f} | "
            f"{'yes' if r['hit3'] else 'no'} | {'refused' if r['refused'] else 'passed'} | "
            f"{r['scores']['accuracy']['score']} | {r['judge_source']} | {r['stage']} |")
    stages = ["none", "threshold_refusal", "retrieval_miss", "model_declined", "generation_error"]
    lines += ["", "### Failure stage counts", "", "| Stage | Count |", "|---|---:|"]
    for s in stages:
        lines.append(f"| {s} | {sum(1 for r in rows if r['stage'] == s)}/{total} |")
    eval_md = "\n".join(lines)

    human = {}
    if HUMAN_PATH.exists():
        human = {int(k): int(v) for k, v in json.loads(HUMAN_PATH.read_text(encoding="utf-8")).items()}
    hl = ["### Human grading of 8 answers", "",
          "Accuracy scored 1 to 5 by me, using the same meaning as the judge's accuracy dimension.", "",
          "| # | Question | Assistant answer | Judge accuracy | My accuracy |", "|---:|---|---|---:|---:|"]
    diffs = []
    for r in rows:
        if r["id"] not in HUMAN_IDS:
            continue
        mine = human.get(r["id"])
        judge_acc = r["scores"]["accuracy"]["score"]
        if mine is not None:
            diffs.append(abs(mine - judge_acc))
        hl.append(f"| {r['id']} | {clean_cell(r['question'], 60)} | {clean_cell(r['answer'], 170)} | {judge_acc} | {mine if mine is not None else 'TBD'} |")
    if len(diffs) == len(HUMAN_IDS):
        mae = sum(diffs) / len(diffs)
        within = sum(1 for d in diffs if d <= 1) / len(diffs)
        hl += ["", f"Mean absolute difference between my scores and the judge: **{mae:.2f}**. Share within one point: **{within:.0%}**."]
    else:
        hl += ["", "Fill data/human_scores.json, then run with --score-only to compute the comparison."]
    return eval_md, "\n".join(hl)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    rows = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if args.score_only else run_all()

    eval_md, human_md = build_report(rows)
    text = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    text = upsert_tagged_block(text, "<!-- TASK6_EVAL -->", "<!-- /TASK6_EVAL -->", eval_md)
    text = upsert_tagged_block(text, "<!-- TASK6_HUMAN_EVAL -->", "<!-- /TASK6_HUMAN_EVAL -->", human_md)
    REPORT_PATH.write_text(text, encoding="utf-8")
    print(f"\nUpdated {REPORT_PATH}")


if __name__ == "__main__":
    main()