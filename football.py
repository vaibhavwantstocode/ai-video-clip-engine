"""CLI for the football shorts pipeline.

Usage::

    python football.py
    # or non-interactively:
    FB_SOURCE=<url-or-path> FB_LANGUAGE=auto python football.py

Detects the key moments in a match video (goals, saves, cards, skills) and
renders each into a branded 9:16 short with an upload-ready metadata sidecar.
Outputs land in ``outputs/football/``.
"""

import os

from dotenv import load_dotenv

from utils.runtime import configure_logging, enable_utf8_output

enable_utf8_output()
configure_logging()
load_dotenv()

from core.football.pipeline import run_football_pipeline


def print_stage(stage: str, status: str) -> None:
    print(f"[{status.upper()}] {stage}")


def main() -> None:
    source = os.getenv("FB_SOURCE") or input("Enter match video URL or local file path: ").strip()
    language = os.getenv("FB_LANGUAGE", "auto")

    result = run_football_pipeline(source, language=language, callback=print_stage)

    clips = result["clips"]
    print("\n" + "=" * 60)
    print(f"MATCH: {result['match_title']}")
    print(f"Detected {len(result['peaks'])} loud moment(s); rendered {len(clips)} short(s).")
    print("=" * 60)

    for i, clip in enumerate(clips):
        meta = result["metadata"][i] if i < len(result["metadata"]) else {}
        yt = meta.get("youtube", {}) if isinstance(meta, dict) else {}
        print(f"\n[{i:02d}] {clip.event_type.upper()} — {clip.title}")
        print(f"     {clip.start:.1f}s → {clip.end:.1f}s  (score {clip.final_score:.2f})")
        if clip.minute or clip.score_line or clip.team:
            facts = " ".join(x for x in [clip.minute, clip.score_line, clip.team] if x)
            print(f"     facts: {facts}")
        print(f"     file:  {clip.path}")
        if yt.get("title"):
            print(f"     title: {yt['title']}")
            if yt.get("hashtags"):
                print(f"     tags:  {' '.join('#' + t for t in yt['hashtags'])}")

    if not clips:
        print("\nNo shorts were produced. Try lowering FB_THRESHOLD_K for a quieter feed.")

    if result.get("errors"):
        print("\nWARNINGS")
        print("=" * 60)
        for stage, error in result["errors"].items():
            print(f"- {stage}: {error}")


if __name__ == "__main__":
    main()
