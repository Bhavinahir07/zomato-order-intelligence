import json
from pathlib import Path
import pandas as pd

from app.rag import answer, top_dense_similarity

REPORT_PATH = Path("reports/partD_support_assistant.md")
MARKER = "<!-- RAG_EVAL -->"
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def upsert_report_section(report_path: Path, marker: str, heading_and_body: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    existing = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    new_block = f"{marker}\n{heading_and_body.strip()}\n"

    if marker not in existing:
        sep = "\n\n" if existing.strip() else ""
        report_path.write_text(f"{existing.rstrip()}{sep}{new_block}", encoding="utf-8")
        return

    before, after = existing.split(marker, 1)
    next_marker_idx = after.find("\n<!-- ")
    tail = after[next_marker_idx:] if next_marker_idx != -1 else ""
    head = before.rstrip()
    prefix = f"{head}\n\n" if head else ""
    report_path.write_text(f"{prefix}{new_block}{tail.lstrip()}", encoding="utf-8")


def main() -> None:
    golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))
    oos = json.loads(Path("data/oos_questions.json").read_text(encoding="utf-8"))

    golden_sims = [top_dense_similarity(item["question"]) for item in golden]
    oos_sims = [top_dense_similarity(item["question"]) for item in oos]

    sweep_rows = []
    best_row = None

    for t in THRESHOLDS:
        golden_answered = sum(1 for s in golden_sims if s >= t)
        oos_refused = sum(1 for s in oos_sims if s < t)
        combined = (golden_answered + oos_refused) / (len(golden_sims) + len(oos_sims))

        row = {
            "Threshold": f"{t:.2f}",
            "Golden Answered Share": f"{golden_answered / len(golden_sims):.2%} ({golden_answered}/{len(golden_sims)})",
            "OOS Refused Share": f"{oos_refused / len(oos_sims):.2%} ({oos_refused}/{len(oos_sims)})",
            "Combined Rate": combined,
            "Combined Display": f"{combined:.2%} ({golden_answered + oos_refused}/24)",
            "_t": t,
        }
        sweep_rows.append(row)

        if best_row is None:
            best_row = row
        elif row["Combined Rate"] > best_row["Combined Rate"] + 1e-12:
            best_row = row
        elif abs(row["Combined Rate"] - best_row["Combined Rate"]) <= 1e-12 and row["_t"] < best_row["_t"]:
            best_row = row

    chosen_t = best_row["_t"]
    sample_golden = answer(golden[0]["question"], threshold=chosen_t)
    sample_oos = answer(oos[0]["question"], threshold=chosen_t)

    table_df = pd.DataFrame(
        [
            {
                "Threshold": r["Threshold"],
                "Golden Answered": r["Golden Answered Share"],
                "OOS Refused": r["OOS Refused Share"],
                "Combined Correct Rate": r["Combined Display"],
            }
            for r in sweep_rows
        ]
    )
    sweep_md = table_df.to_markdown(index=False)

    section_md = f"""## Task 4 — Grounded Answers and Similarity-Threshold Guardrail

### Threshold Sweep (`0.25` to `0.50`)

{sweep_md}

### Threshold Selection & Trade-offs

- **Selected Threshold:** `{chosen_t:.2f}` (highest combined rate among candidates, breaking ties toward the lower threshold).
- **Why too low is harmful:** A low threshold lets off-topic or weakly matched queries reach the LLM, increasing false positives (answering ungrounded or out-of-scope questions instead of refusing).
- **Why too high is harmful:** A high threshold over-refuses valid in-scope customer questions whose phrasing or exact terms have lower cosine similarity to `help_center.json`, lowering the golden answered rate.

### Sample Outputs at Threshold `{chosen_t:.2f}`

- **In-scope sample (`{golden[0]['question']}`):** {sample_golden['answer']}
- **Out-of-scope sample (`{oos[0]['question']}`):** {sample_oos['answer']}
"""

    upsert_report_section(REPORT_PATH, MARKER, section_md)
    print(sweep_md)
    print(f"\nChosen threshold: {chosen_t:.2f}")
    print(f"Wrote Task 4 section to {REPORT_PATH} under {MARKER}")


if __name__ == "__main__":
    main()