"""Benchmark the pipeline with per-stage wall-clock timings.

Usage (from the repo root)::

    python -m scripts.benchmark <youtube-url-or-local-path> [language]

Runs the pipeline twice: a COLD run, then a WARM run (transcription and
diarization served from cache). The per-stage table plus the cold-vs-warm
total is the concrete answer to "how fast do you process a video, and how does
it scale?" — the warm run shows how caching removes the dominant costs.
"""

from __future__ import annotations

import sys
import time

from dotenv import load_dotenv

load_dotenv()

from utils.runtime import configure_logging, enable_utf8_output

enable_utf8_output()
configure_logging()

from core.pipeline import run_pipeline


def _timed_run(source: str, language: str) -> tuple[list[str], dict[str, float], float]:
    starts: dict[str, float] = {}
    durations: dict[str, float] = {}
    order: list[str] = []

    def callback(stage: str, status: str) -> None:
        now = time.monotonic()
        if status == "active":
            starts[stage] = now
        elif stage in starts:
            durations[stage] = now - starts[stage]
            if stage not in order:
                order.append(stage)

    t0 = time.monotonic()
    run_pipeline(source, language, callback=callback)
    return order, durations, time.monotonic() - t0


def _report(label: str, order: list[str], durations: dict[str, float], total: float) -> None:
    print(f"\n{label}")
    print("-" * 36)
    for stage in order:
        print(f"  {stage:14}{durations[stage]:8.2f}s")
    print(f"  {'TOTAL':14}{total:8.2f}s")


def main() -> None:
    if len(sys.argv) < 2:
        print("usage: python -m scripts.benchmark <source> [language]")
        return
    source = sys.argv[1]
    language = sys.argv[2] if len(sys.argv) > 2 else "english"

    cold = _timed_run(source, language)
    _report("COLD RUN", *cold)
    warm = _timed_run(source, language)
    _report("WARM RUN (transcription + diarization cached)", *warm)

    if warm[2] > 0:
        print(f"\nCold/warm speedup: {cold[2] / warm[2]:.1f}x")


if __name__ == "__main__":
    main()
