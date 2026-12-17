from pathlib import Path
import time
import pandas as pd
from app.triage import ALLOWED_CATEGORIES, classify_ticket

LABELS = sorted(ALLOWED_CATEGORIES)
FEW_SHOT_TEXTS = [
    "want to delete my account please help",
    "food arrived after an hour this is the third time",
    "biryani tasted bad and smelled off please help",
    "money was deducted but order failed this is the third time",
    "how do i get a refund for cancelled order very disappointed",
    "received a different dish",
]


def compute_metrics(y_true: list[str], y_pred: list[str | None], valid_flags: list[bool]) -> dict:
    total = len(y_true)
    invalid_count = sum(1 for v in valid_flags if not v)
    invalid_rate = invalid_count / total if total else 0.0

    correct = sum(
        1 for yt, yp, v in zip(y_true, y_pred, valid_flags) if v and yp == yt
    )
    accuracy = correct / total if total else 0.0

    # 6x6 confusion matrix over ALLOWED_CATEGORIES (invalid predictions excluded from matrix cells, counted in invalid_count)
    matrix = {actual: {pred: 0 for pred in LABELS} for actual in LABELS}
    for yt, yp, v in zip(y_true, y_pred, valid_flags):
        if v and yp in matrix[yt]:
            matrix[yt][yp] += 1

    per_class = {}
    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[actual][label] for actual in LABELS if actual != label)
        fn = sum(matrix[label][pred] for pred in LABELS if pred != label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    return {
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": total,
        "invalid_count": invalid_count,
        "invalid_rate": round(invalid_rate, 4),
        "per_class": per_class,
        "confusion_matrix": matrix,
    }


def format_confusion_md(matrix: dict, title: str) -> str:
    header = "| Actual \\ Predicted | " + " | ".join(LABELS) + " |"
    sep = "|" + "---|" * (len(LABELS) + 1)
    rows = [f"### {title}", header, sep]
    for actual in LABELS:
        vals = " | ".join(str(matrix[actual][pred]) for pred in LABELS)
        rows.append(f"| **{actual}** | {vals} |")
    return "\n".join(rows)


def evaluate_prompt(eval_df: pd.DataFrame, prompt_path: Path, name: str) -> dict:
    template = prompt_path.read_text(encoding="utf-8")
    y_true = eval_df["category"].astype(str).tolist()
    y_pred = []
    valid_flags = []
    sample_failures = []

    t0 = time.time()
    for idx, row in eval_df.iterrows():
        text = str(row["text"])
        res = classify_ticket(text, template)
        y_pred.append(res["category"])
        valid_flags.append(res["valid"])
        if (not res["valid"] or res["category"] != str(row["category"])) and len(sample_failures) < 5:
            sample_failures.append(
                {
                    "ticket_id": row.get("ticket_id", idx),
                    "actual": str(row["category"]),
                    "pred": res["category"],
                    "valid": res["valid"],
                    "raw": res["raw_response"],
                }
            )
    elapsed = round(time.time() - t0, 1)

    metrics = compute_metrics(y_true, y_pred, valid_flags)
    metrics["elapsed_sec"] = elapsed
    print(f"\n=== {name} ({elapsed}s) ===")
    print(f"Accuracy: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
    print(f"Invalid output rate: {metrics['invalid_rate']:.2%} ({metrics['invalid_count']}/{metrics['total']})")
    print("\nPer-class Precision & Recall:")
    for label, stats in metrics["per_class"].items():
        print(f"  {label:<16} P={stats['precision']:.4f}  R={stats['recall']:.4f}  (TP={stats['tp']}, FP={stats['fp']}, FN={stats['fn']})")
    print("\n" + format_confusion_md(metrics["confusion_matrix"], f"{name} Confusion Matrix"))
    if sample_failures:
        print("\nSample errors/invalid outputs:")
        for err in sample_failures:
            print(" ", err)
    return metrics


def main() -> None:
    df = pd.read_csv("data/tickets.csv")
    eval_df = df.sample(100, random_state=42)
    eval_texts = set(eval_df["text"].astype(str))

    assert set(FEW_SHOT_TEXTS).isdisjoint(eval_texts), (
        "Leakage detected: one or more few-shot example texts appear in the 100 eval tickets!"
    )


    few_prompt = Path("prompts/triage_few_shot.txt").read_text(encoding="utf-8")
    assert all(t in few_prompt for t in FEW_SHOT_TEXTS), "Few-shot prompt and list differ"

    zero_shot_metrics = evaluate_prompt(eval_df, Path("prompts/triage_zero_shot.txt"), "Zero-Shot")
    few_shot_metrics = evaluate_prompt(eval_df, Path("prompts/triage_few_shot.txt"), "Few-Shot")

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_md = "\n\n".join(
        [
            "# Part D Task 1 — Triage Results (100 Sampled Tickets, seed=42)",
            f"- **Zero-Shot:** Accuracy = `{zero_shot_metrics['accuracy']:.2%}`, Invalid Rate = `{zero_shot_metrics['invalid_rate']:.2%}`, Time = `{zero_shot_metrics['elapsed_sec']}s`",
            f"- **Few-Shot:** Accuracy = `{few_shot_metrics['accuracy']:.2%}`, Invalid Rate = `{few_shot_metrics['invalid_rate']:.2%}`, Time = `{few_shot_metrics['elapsed_sec']}s`",
            format_confusion_md(zero_shot_metrics["confusion_matrix"], "Zero-Shot Confusion Matrix"),
            format_confusion_md(few_shot_metrics["confusion_matrix"], "Few-Shot Confusion Matrix"),
        ]
    )
    (out_dir / "partD_task1_results.md").write_text(summary_md, encoding="utf-8")
    print("\nSaved summary to reports/partD_task1_results.md")


if __name__ == "__main__":
    main()