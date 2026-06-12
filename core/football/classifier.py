"""Tier-2 brain: confirm and classify each candidate from its commentary.

A loud window is only a *candidate* — the crowd also roars at a near miss, a
contentious offside, or just a great tackle. This agent reads the transcribed
commentary over each window and decides:

- **is it a real highlight** (otherwise the peak is a false alarm, dropped),
- **what kind** (goal / save / near_miss / card / foul / skill / celebration),
- a **punchy hook title**, a **confidence**, and — only when the commentary
  explicitly says so — the **team / player / minute / score** (never guessed).

Design note: the clip's *time boundaries* are NOT decided here. They come from
the deterministic audio window (buildup → celebration) in
:mod:`core.football.audio_events`. The LLM cannot see the video, so letting it
invent timestamps would be guesswork; it does only what commentary supports —
classification. Detection stays grounded in the signal.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel, Field

from core.football.commentary import WindowTranscript, keyword_hits
from core.football.events import EVENT_TYPES, EventCandidate
from utils.retrying import invoke_chain

logger = logging.getLogger(__name__)

# Classification calls are network-bound; run a few concurrently.
CLASSIFY_WORKERS = int(os.getenv("FB_CLASSIFY_WORKERS", "4"))
# Below this many commentary characters we can't classify reliably, so we keep
# the moment on audio evidence alone rather than risk dropping a real goal.
MIN_COMMENTARY_CHARS = int(os.getenv("FB_MIN_COMMENTARY_CHARS", "12"))


def get_llm() -> ChatMistralAI:
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.2,  # classification wants determinism, not flair
    )


class _EventOut(BaseModel):
    is_event: bool = Field(description="True if this is a genuine football highlight worth clipping")
    event_type: str = Field(description="one of: " + ", ".join(EVENT_TYPES))
    title: str = Field(description="punchy hook headline for the short, max ~8 words")
    confidence: float = Field(description="confidence this classification is correct, 0 to 1")
    team: Optional[str] = Field(default=None, description="team involved, ONLY if explicitly said")
    player: Optional[str] = Field(default=None, description="player involved, ONLY if explicitly said")
    minute: Optional[str] = Field(default=None, description="match minute e.g. \"78'\", ONLY if said")
    score_line: Optional[str] = Field(default=None, description="score e.g. \"2-1\", ONLY if said")


_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You classify short football match moments for a highlights channel. "
            "Each moment was flagged by a spike in crowd/commentator loudness, so "
            "something happened — but it may not be highlight-worthy (a loud groan "
            "at a miss, a noisy throw-in). Read the commentary and decide.\n"
            "- Set is_event=false for non-highlights (set event_type='other').\n"
            "- event_type MUST be one of: " + ", ".join(EVENT_TYPES) + ".\n"
            "- Write a specific, exciting title (e.g. 'Last-minute screamer!' not "
            "'A goal'). Avoid clickbait that the clip can't back up.\n"
            "- Fill team/player/minute/score_line ONLY if the commentary states "
            "them explicitly. If unsure, leave them null. NEVER guess a score.\n"
            "- confidence reflects how sure you are, from 0 to 1.",
        ),
        (
            "human",
            "Window length: {duration:.0f}s. Keyword hints (may be empty): {hints}.\n"
            "Commentary:\n{commentary}",
        ),
    ]
)


def _apply(candidate: EventCandidate, out: _EventOut, commentary: str) -> EventCandidate:
    """Write classifier output back onto the candidate (validated/clamped)."""
    etype = out.event_type if out.event_type in EVENT_TYPES else "other"
    candidate.is_event = bool(out.is_event)
    candidate.event_type = etype
    candidate.title = (out.title or "").strip()
    candidate.confidence = max(0.0, min(1.0, float(out.confidence)))
    candidate.team = (out.team or None)
    candidate.player = (out.player or None)
    candidate.minute = (out.minute or None)
    candidate.score_line = (out.score_line or None)
    candidate.commentary = commentary
    return candidate


def _fallback(candidate: EventCandidate, commentary: str) -> EventCandidate:
    """Keep a moment on audio evidence alone when commentary is too thin to read.

    We do not drop it (it might be a real goal with garbled audio); we mark it a
    generic 'big moment' with energy-derived confidence so ranking can still use
    it, just below clearly-classified events.
    """
    candidate.is_event = True
    candidate.event_type = "other"
    candidate.title = "Big moment"
    candidate.confidence = round(0.4 * candidate.energy, 3)
    candidate.commentary = commentary
    return candidate


def _classify_one(candidate: EventCandidate, transcript: WindowTranscript) -> EventCandidate:
    commentary = (transcript.text or "").strip()
    if len(commentary) < MIN_COMMENTARY_CHARS:
        return _fallback(candidate, commentary)

    chain = _PROMPT | get_llm().with_structured_output(_EventOut)
    try:
        out: _EventOut = invoke_chain(
            chain,
            {
                "duration": candidate.duration,
                "hints": ", ".join(keyword_hits(commentary)) or "none",
                "commentary": commentary,
            },
        )
    except Exception as exc:  # a single bad call must not sink the batch
        logger.info("Classifier failed for window @%.0fs: %s", candidate.peak_time, exc)
        return _fallback(candidate, commentary)
    return _apply(candidate, out, commentary)


def classify_events(
    candidates: list[EventCandidate], transcripts: list[WindowTranscript]
) -> list[EventCandidate]:
    """Classify each candidate from its (index-aligned) commentary window.

    Returns the candidates enriched in place. Calls run concurrently since each
    is an independent network round-trip.
    """
    if not candidates:
        return []
    if len(candidates) != len(transcripts):
        raise ValueError("candidates and transcripts must be index-aligned")

    pairs = list(zip(candidates, transcripts))
    workers = max(1, min(CLASSIFY_WORKERS, len(pairs)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        classified = list(pool.map(lambda pc: _classify_one(*pc), pairs))

    kept = sum(c.is_event for c in classified)
    logger.info("Classifier confirmed %d/%d candidate(s) as highlights.", kept, len(classified))
    return classified
