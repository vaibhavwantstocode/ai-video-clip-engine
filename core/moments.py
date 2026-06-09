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
from dataclasses import dataclass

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
    score: float = 0.0   # 0-1 clippability score
    speaker: str | None = None
    text: str = ""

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


def snap_to_segments(
    start: float,
    end: float,
    segments: list[TranscriptSegment],
) -> tuple[float, float]:
    """Snap a desired (start, end) to the nearest real segment boundaries.

    Guarantees ``start < end`` by falling back to the enclosing segments if the
    model returns a degenerate or inverted range.
    """
    if not segments:
        return start, end

    starts = [s.start for s in segments]
    ends = [s.end for s in segments]

    snapped_start = min(starts, key=lambda v: abs(v - start))
    snapped_end = min(ends, key=lambda v: abs(v - end))

    if snapped_end <= snapped_start:
        # Degenerate: widen to the segment that best contains the start.
        idx = starts.index(snapped_start)
        snapped_end = ends[idx]
    return snapped_start, snapped_end


def text_for_span(segments: list[TranscriptSegment], start: float, end: float) -> str:
    """Concatenate the text of all segments overlapping ``[start, end]``."""
    parts = [
        seg.text.strip()
        for seg in segments
        if seg.end > start and seg.start < end and seg.text.strip()
    ]
    return " ".join(parts)


def dominant_speaker(segments: list[TranscriptSegment], start: float, end: float) -> str | None:
    """Return the speaker talking the most within ``[start, end]``, if any."""
    talk_time: dict[str, float] = {}
    for seg in segments:
        if seg.speaker and seg.end > start and seg.start < end:
            overlap = min(seg.end, end) - max(seg.start, start)
            if overlap > 0:
                talk_time[seg.speaker] = talk_time.get(seg.speaker, 0.0) + overlap
    if not talk_time:
        return None
    return max(talk_time, key=talk_time.get)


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
    start: float = Field(description="moment start time in seconds")
    end: float = Field(description="moment end time in seconds")
    title: str = Field(description="catchy hook headline for the clip")
    reason: str = Field(default="", description="one line on why it is clip-worthy")
    score: float = Field(default=0.0, description="clippability score from 0 to 1")


class _MomentsOut(BaseModel):
    moments: list[_MomentOut]


def _target_moment_count(duration: float) -> int:
    """Aim for roughly one moment per 90s, bounded to a sensible range."""
    return max(3, min(12, round(duration / 90))) if duration else 5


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


def detect_moments(transcript: Transcript) -> list[MomentCandidate]:
    """Identify ranked, clip-worthy moments via the LLM.

    Candidate timestamps are snapped to real segment boundaries and enriched
    with the dominant speaker and the underlying transcript text.
    """
    segments = transcript.segments
    if not segments:
        return []

    target = _target_moment_count(transcript.duration)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You find the most clip-worthy moments in a timestamped transcript "
                "for short-form video (Reels/Shorts/TikTok). A great moment is "
                "self-contained, punchy or quotable, and understandable on its own. "
                "For each, give start and end times in seconds (taken from the "
                "transcript), a catchy hook title, a one-line reason, and a "
                "clippability score from 0 to 1. Return at most {target} moments, "
                "best first. Prefer 15-60 second moments.",
            ),
            ("human", "Transcript:\n{transcript}"),
        ]
    )
    chain = prompt | get_llm().with_structured_output(_MomentsOut)
    result: _MomentsOut = invoke_chain(
        chain, {"transcript": format_segments_for_llm(segments), "target": target}
    )

    moments: list[MomentCandidate] = []
    for m in result.moments:
        start, end = snap_to_segments(m.start, m.end, segments)
        moments.append(
            MomentCandidate(
                start=start,
                end=end,
                title=m.title.strip(),
                reason=m.reason.strip(),
                score=max(0.0, min(1.0, m.score)),
                speaker=dominant_speaker(segments, start, end),
                text=text_for_span(segments, start, end),
            )
        )
    moments.sort(key=lambda mc: mc.score, reverse=True)
    return moments
