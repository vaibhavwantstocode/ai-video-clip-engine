"""Evaluate clip-moment selection quality against the clip rubric.

Runs the real ``detect_moments`` over a transcript and scores each candidate on
hook strength, completeness, and standalone clarity. Plain-text fixtures are
turned into a timestamped ``Transcript`` first (sentence segments with synthetic
timing) since detection operates on segments; the rubric judges the text, so the
synthetic timing does not affect scores.
"""

from __future__ import annotations

import re

from core.moments import detect_moments
from core.transcript import Transcript, TranscriptSegment
from evals.metrics import completeness, hook_strength, standalone

_WORDS_PER_SECOND = 2.5


def text_to_transcript(text: str) -> Transcript:
    """Build a sentence-segmented Transcript with synthetic timestamps."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    segments: list[TranscriptSegment] = []
    clock = 0.0
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        duration = max(1.5, len(sentence.split()) / _WORDS_PER_SECOND)
        segments.append(TranscriptSegment(clock, clock + duration, sentence))
        clock += duration
    return Transcript(segments)


def run_clip_eval(transcript_text: str) -> list[dict]:
    transcript = text_to_transcript(transcript_text)
    moments = detect_moments(transcript)

    rows: list[dict] = []
    for moment in moments:
        rows.append(
            {
                "title": moment.title,
                "duration": round(moment.duration, 1),
                "model_score": round(moment.score, 2),
                "hook_strength": hook_strength(moment.title, moment.text).score,
                "completeness": completeness(moment.text).score,
                "standalone": standalone(moment.text).score,
            }
        )
    return rows
