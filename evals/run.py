"""Run the evaluation suite and print a report.

Usage (from the repo root)::

    python -m evals.run

Requires MISTRAL_API_KEY (judge + pipeline). Scores are 0.0-1.0; higher is
better. NaN means a judge call failed for that cell.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from utils.runtime import enable_utf8_output

enable_utf8_output()

from evals.clip_eval import run_clip_eval
from evals.rag_eval import run_rag_eval

DATASETS = Path(__file__).parent / "datasets"


def _mean(values) -> float:
    nums = [v for v in values if isinstance(v, float) and v == v]  # drop NaN
    return round(statistics.mean(nums), 3) if nums else float("nan")


def _avg_row(rows: list[dict], keys: list[str]) -> str:
    return "  ".join(f"{k}={_mean(r[k] for r in rows)}" for k in keys)


def main() -> None:
    transcript = (DATASETS / "sample_transcript.txt").read_text(encoding="utf-8")
    questions = json.loads((DATASETS / "rag_questions.json").read_text(encoding="utf-8"))

    print("=" * 72)
    print("RAG / CHAT EVALUATION  (faithfulness · answer_relevance · context_relevance)")
    print("=" * 72)
    rag_rows = run_rag_eval(transcript, questions)
    for r in rag_rows:
        print(
            f"[{r['type']:>12}] "
            f"F={r['faithfulness']:.2f} AR={r['answer_relevance']:.2f} CR={r['context_relevance']:.2f}"
            f"  |  {r['question']}"
        )
    print("-" * 72)
    print("AVG  " + _avg_row(rag_rows, ["faithfulness", "answer_relevance", "context_relevance"]))

    print()
    print("=" * 72)
    print("CLIP SELECTION EVALUATION  (hook_strength · completeness · standalone)")
    print("=" * 72)
    clip_rows = run_clip_eval(transcript)
    for c in clip_rows:
        print(
            f"hook={c['hook_strength']:.2f} complete={c['completeness']:.2f} "
            f"standalone={c['standalone']:.2f}  dur={c['duration']:>4}s  |  {c['title']}"
        )
    print("-" * 72)
    print("AVG  " + _avg_row(clip_rows, ["hook_strength", "completeness", "standalone"]))


if __name__ == "__main__":
    main()
