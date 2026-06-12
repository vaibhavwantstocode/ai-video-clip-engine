"""Football event data model, score fusion, de-duplication, and ranking.

This is the pure, deterministic core of the football brain — no I/O, no LLM, no
ffmpeg — so it is fully unit-tested. Two dataclasses flow through the pipeline:

- :class:`AudioPeak` — a candidate time window from Tier-1 audio-energy
  detection (no idea *what* happened yet, only that something loud did).
- :class:`EventCandidate` — a peak enriched by the Tier-2 classifier with an
  event type, hook title, confidence, and (best-effort) team/player/score.

The ranking helpers fuse the audio-energy signal, the classifier confidence,
and a per-event-type priority (a goal outranks a throw-in) into one comparable
score, then drop overlapping duplicates and keep the best N.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from core.football import config

# Canonical event types the classifier may assign. Ordered roughly by how
# clip-worthy they are; ``other`` is the catch-all for "loud but not a moment".
EVENT_TYPES = (
    "goal",
    "save",
    "near_miss",
    "card",
    "foul",
    "skill",
    "celebration",
    "other",
)

# How clip-worthy each event type is (0..1), used as one term of the final
# score so that, all else equal, a goal beats a foul.
EVENT_PRIORITY: dict[str, float] = {
    "goal": 1.0,
    "save": 0.8,
    "near_miss": 0.75,
    "skill": 0.6,
    "card": 0.6,
    "celebration": 0.5,
    "foul": 0.45,
    "other": 0.2,
}


@dataclass
class AudioPeak:
    """A candidate moment window from audio-energy detection.

    ``start``/``end`` already include the buildup/celebration padding; the
    ``energy`` is normalised to 0..1 across the match so it is comparable
    between candidates and usable directly as a ranking term.
    """

    start: float
    end: float
    peak_time: float
    energy: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class EventCandidate:
    """A peak enriched by the classifier into a typed, titled clip candidate."""

    # --- time window (seconds, absolute in the match) ---
    start: float
    end: float
    peak_time: float = 0.0

    # --- Tier-1 audio signal ---
    energy: float = 0.0  # 0..1 normalised peak energy

    # --- Tier-2 classification (filled by the agent) ---
    is_event: bool = True          # False => false peak, dropped before ranking
    event_type: str = "other"
    title: str = ""                # hook / headline for the short
    confidence: float = 0.0        # 0..1 classifier confidence
    team: str | None = None        # best-effort, only if commentary states it
    player: str | None = None
    minute: str | None = None      # e.g. "78'"
    score_line: str | None = None  # e.g. "2-1" (best effort; never fabricated)
    commentary: str = ""           # transcribed commentary over the window
    words: list = field(default_factory=list)  # commentary Words (optional captions)

    # --- ranking ---
    final_score: float = 0.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @classmethod
    def from_peak(cls, peak: AudioPeak) -> "EventCandidate":
        """Seed an (unclassified) candidate from a raw audio peak."""
        return cls(start=peak.start, end=peak.end, peak_time=peak.peak_time, energy=peak.energy)


def fuse_score(candidate: EventCandidate) -> float:
    """Combine energy, classifier confidence, and event-type priority into 0..1.

    Weights come from :mod:`core.football.config`. The result is only meaningful
    relative to other candidates' scores (used purely for ranking).
    """
    priority = EVENT_PRIORITY.get(candidate.event_type, EVENT_PRIORITY["other"])
    return (
        config.W_ENERGY * _clamp01(candidate.energy)
        + config.W_CONFIDENCE * _clamp01(candidate.confidence)
        + config.W_PRIORITY * priority
    )


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _overlap_fraction(a: EventCandidate, b: EventCandidate) -> float:
    """Overlap of two windows as a fraction of the shorter window's duration."""
    overlap = max(0.0, min(a.end, b.end) - max(a.start, b.start))
    shorter = min(a.duration, b.duration)
    return overlap / shorter if shorter > 0 else 0.0


def dedupe(candidates: list[EventCandidate]) -> list[EventCandidate]:
    """Drop near-duplicate windows, keeping the higher-scored one.

    Overlapping audio peaks (e.g. a goal whose roar and celebration register as
    two bumps) should collapse to a single clip.
    """
    kept: list[EventCandidate] = []
    for cand in sorted(candidates, key=lambda c: c.final_score, reverse=True):
        if any(_overlap_fraction(cand, k) > config.DEDUPE_OVERLAP for k in kept):
            continue
        kept.append(cand)
    return kept


def rank_candidates(
    candidates: list[EventCandidate], top_n: int | None = None
) -> list[EventCandidate]:
    """Score, drop false peaks and duplicates, and return the best ``top_n``.

    The full pipeline: keep only confirmed events, compute each ``final_score``,
    de-duplicate overlapping windows, sort best-first, and truncate.
    """
    confirmed = [c for c in candidates if c.is_event]
    for cand in confirmed:
        cand.final_score = fuse_score(cand)

    ranked = sorted(dedupe(confirmed), key=lambda c: c.final_score, reverse=True)
    limit = config.TOP_N if top_n is None else top_n
    return ranked[: max(0, limit)]
