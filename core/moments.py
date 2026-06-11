"""Chapter and clip-moment detection over a diarized, timestamped transcript.

This is the heart of turning a recording into something *clippable*. Two
products come out of the transcript here:

- **Chapters** — coarse topical sections (title + time range), for navigation.
- **Moments** — short, self-contained, quotable spans that make good clips,
  each with a hook title, the speaker, a one-line reason, and a 0-1 score.

Detection is LLM-assisted (the judgement of "is this a good clip?" is not
deterministic), but the candidate timestamps are always snapped back to real
transcript-segment boundaries so downstream rendering has valid cut points.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel, Field

from core.transcript import Transcript, TranscriptSegment
from utils.retrying import invoke_chain


@dataclass
class Chapter:
    """A coarse topical section of the recording."""

    start: float
    end: float
    title: str
    summary: str = ""


@dataclass
class MomentCandidate:
    """A short, clip-worthy span of the recording."""

    start: float
    end: float
    title: str           # the hook / headline for the clip
    reason: str = ""     # why it is clip-worthy
    score: float = 0.0   # 0-1 clippability score (stage 1)
    speaker: str | None = None
    text: str = ""
    critic_score: float = 0.0                       # stage-2 critic total (0-40)
    critic_breakdown: dict = field(default_factory=dict)  # per-criterion scores
    critic_notes: str = ""                          # critic's justification

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def format_segments_for_llm(segments: list[TranscriptSegment]) -> str:
    """Render segments as timestamped, speaker-labelled lines for the LLM.

    Example line: ``[12.3-15.8] Speaker 1: ...text...``. The explicit numeric
    timestamps let the model return real start/end times we can snap to.
    """
    lines = []
    for seg in segments:
        speaker = f"{seg.speaker}: " if seg.speaker else ""
        lines.append(f"[{seg.start:.1f}-{seg.end:.1f}] {speaker}{seg.text}")
    return "\n".join(lines)


def format_sentences_for_llm(sentences) -> str:
    """Render sentences as a numbered list for the LLM to select index ranges."""
    return "\n".join(f"[{i}] {s.text}" for i, s in enumerate(sentences))


# --- LLM-backed detection -------------------------------------------------

def get_llm() -> ChatMistralAI:
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.3,
    )


class _ChapterOut(BaseModel):
    start: float = Field(description="chapter start time in seconds")
    title: str = Field(description="short chapter title (max ~8 words)")
    summary: str = Field(default="", description="one-sentence summary")


class _ChaptersOut(BaseModel):
    chapters: list[_ChapterOut]


class _MomentOut(BaseModel):
    start_index: int = Field(description="index of the FIRST sentence of the clip")
    end_index: int = Field(description="index of the LAST sentence of the clip (inclusive)")
    title: str = Field(description="catchy hook headline for the clip")
    reason: str = Field(default="", description="one line on why it is clip-worthy")
    score: float = Field(default=0.0, description="clippability score from 0 to 1")


class _MomentsOut(BaseModel):
    moments: list[_MomentOut]


def _target_moment_count(duration: float) -> int:
    """Aim for roughly one moment per 90s, bounded to a sensible range."""
    return max(3, min(12, round(duration / 90))) if duration else 5


# Clips shorter than this read as out-of-context fragments; grow them by adding
# whole following sentences until they reach this length.
MIN_MOMENT_SECONDS = float(os.getenv("CLIP_MIN_SECONDS", "12"))
# Breathing room added around the chosen sentence boundaries before cutting:
# a little lead-in before the speaker starts, and a tail so the last word/
# consonant is not clipped.
PAD_START = float(os.getenv("CLIP_PAD_START", "0.4"))
PAD_END = float(os.getenv("CLIP_PAD_END", "0.6"))


def detect_chapters(transcript: Transcript) -> list[Chapter]:
    """Segment the transcript into topical chapters via the LLM.

    Returns an empty list when there are no timestamped segments to work with.
    """
    segments = transcript.segments
    if not segments:
        return []

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You divide a timestamped transcript into a few coherent topical "
                "chapters. Each chapter has the start time (in seconds, taken from "
                "the transcript) of where the topic begins, a short title, and a "
                "one-sentence summary. Return chapters in chronological order.",
            ),
            ("human", "Transcript:\n{transcript}"),
        ]
    )
    chain = prompt | get_llm().with_structured_output(_ChaptersOut)
    result: _ChaptersOut = invoke_chain(chain, {"transcript": format_segments_for_llm(segments)})

    ordered = sorted(result.chapters, key=lambda c: c.start)
    transcript_end = segments[-1].end
    chapters: list[Chapter] = []
    for i, ch in enumerate(ordered):
        end = ordered[i + 1].start if i + 1 < len(ordered) else transcript_end
        start = max(0.0, min(ch.start, transcript_end))
        chapters.append(Chapter(start=start, end=max(start, end), title=ch.title.strip(), summary=ch.summary.strip()))
    return chapters


# Long transcripts are scanned in overlapping sentence windows so the LLM never
# sees more than it can handle, and no clip-worthy moment is missed at a seam.
WINDOW_SENTENCES = int(os.getenv("CLIP_WINDOW_SENTENCES", "80"))
WINDOW_OVERLAP = int(os.getenv("CLIP_WINDOW_OVERLAP", "15"))
CANDIDATES_PER_WINDOW = int(os.getenv("CLIP_CANDIDATES_PER_WINDOW", "3"))
# Window LLM calls are network-bound, so run them concurrently on long videos.
WINDOW_WORKERS = int(os.getenv("CLIP_WINDOW_WORKERS", "4"))

_MOMENTS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You find the most engaging, clip-worthy moments in a transcript "
            "split into numbered sentences, for short-form video "
            "(Reels/Shorts/TikTok).\n"
            "A great moment:\n"
            "- OPENS on a hook in its first sentence (a curiosity gap, a bold "
            "or surprising claim, or a sharp question);\n"
            "- is a COMPLETE, self-contained thought understandable on its own;\n"
            "- ENDS on a clear payoff, punchline, or resolution.\n"
            "Select each moment as a RANGE OF SENTENCE INDICES: the index of "
            "the first sentence and the index of the last sentence (inclusive). "
            "Choose the first so the clip opens on the hook and the last so it "
            "ends on the payoff. Aim for spans worth roughly 15-60 seconds.\n"
            "Give a catchy hook title, a one-line reason it will retain "
            "viewers, and a clippability score from 0 to 1. Return at most "
            "{target} moments, best first.",
        ),
        ("human", "Numbered sentences:\n{sentences}"),
    ]
)


def _sentence_windows(n: int) -> list[tuple[int, int]]:
    """Overlapping [start, end) sentence-index windows covering 0..n."""
    if n <= WINDOW_SENTENCES:
        return [(0, n)]
    step = max(1, WINDOW_SENTENCES - WINDOW_OVERLAP)
    windows = []
    start = 0
    while start < n:
        windows.append((start, min(start + WINDOW_SENTENCES, n)))
        if start + WINDOW_SENTENCES >= n:
            break
        start += step
    return windows


def _extract_window(sentences, lo: int, hi: int, target: int, duration: float) -> list[MomentCandidate]:
    """Run candidate extraction over one window; map local indices to global."""
    window = sentences[lo:hi]
    chain = _MOMENTS_PROMPT | get_llm().with_structured_output(_MomentsOut)
    result: _MomentsOut = invoke_chain(
        chain, {"sentences": format_sentences_for_llm(window), "target": target}
    )
    candidates = []
    span = len(window)
    for raw in result.moments:
        raw.start_index = lo + max(0, min(raw.start_index, span - 1))
        raw.end_index = lo + max(0, min(raw.end_index, span - 1))
        candidates.append(_to_candidate(raw, sentences, duration))
    return candidates


def _dedupe(candidates: list[MomentCandidate]) -> list[MomentCandidate]:
    """Drop near-duplicate spans from overlapping windows, keeping higher scores."""
    kept: list[MomentCandidate] = []
    for cand in sorted(candidates, key=lambda m: m.score, reverse=True):
        overlaps = any(
            max(0.0, min(cand.end, k.end) - max(cand.start, k.start))
            > 0.5 * min(cand.duration, k.duration)
            for k in kept
        )
        if not overlaps:
            kept.append(cand)
    return kept


def detect_moments(transcript: Transcript) -> list[MomentCandidate]:
    """Identify ranked, clip-worthy moments as sentence-bounded spans.

    The LLM selects start/end SENTENCE INDICES (never raw timestamps), so clips
    cut on sentence boundaries. Long transcripts are scanned in overlapping
    sentence windows (so the model never overflows and no moment is missed),
    then candidates are de-duplicated and ranked.
    """
    sentences = transcript.sentences
    if not sentences:
        return []

    windows = _sentence_windows(len(sentences))
    duration = transcript.duration
    per_window = CANDIDATES_PER_WINDOW if len(windows) > 1 else _target_moment_count(duration)

    if len(windows) == 1:
        candidates = _extract_window(sentences, *windows[0], per_window, duration)
    else:
        with ThreadPoolExecutor(max_workers=min(WINDOW_WORKERS, len(windows))) as pool:
            batches = pool.map(
                lambda w: _extract_window(sentences, w[0], w[1], per_window, duration), windows
            )
        candidates = [c for batch in batches for c in batch]

    moments = _dedupe(candidates)
    moments.sort(key=lambda mc: mc.score, reverse=True)
    return moments


def _to_candidate(raw: "_MomentOut", sentences, transcript_duration: float) -> MomentCandidate:
    """Turn an LLM sentence-index range into a padded, min-length clip span."""
    n = len(sentences)
    start_i = max(0, min(raw.start_index, n - 1))
    end_i = max(start_i, min(raw.end_index, n - 1))

    # Grow forward by whole sentences until the span is long enough.
    while sentences[end_i].end - sentences[start_i].start < MIN_MOMENT_SECONDS and end_i < n - 1:
        end_i += 1

    start = max(0.0, sentences[start_i].start - PAD_START)
    end = min(transcript_duration or sentences[end_i].end, sentences[end_i].end + PAD_END)
    text = " ".join(s.text for s in sentences[start_i : end_i + 1]).strip()
    return MomentCandidate(
        start=start,
        end=end,
        title=raw.title.strip(),
        reason=raw.reason.strip(),
        score=max(0.0, min(1.0, raw.score)),
        speaker=sentences[start_i].speaker,
        text=text,
    )
