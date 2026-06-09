"""Timestamped transcript model.

The rest of the pipeline (summarizer, extractor, RAG) treats a transcript as a
plain string. To add timestamps without rewriting any of that, `Transcript` is a
`str` subclass: it behaves exactly like the flat transcript text everywhere a
string is expected, while also exposing `.segments` for timestamp-aware features
such as clipping, chapters, and cited Q&A.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass
class TranscriptSegment:
    """A contiguous span of speech with absolute timestamps (in seconds)."""

    start: float
    end: float
    text: str
    speaker: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class SegmentChunk:
    """A group of consecutive segments treated as one retrieval/clip unit."""

    text: str
    start: float
    end: float
    segment_indices: list[int] = field(default_factory=list)
    speakers: list[str] = field(default_factory=list)


class Transcript(str):
    """A ``str`` carrying its timestamped segments on ``.segments``.

    ``str(transcript)`` and every string operation use the joined plain text,
    so existing string-based code keeps working unchanged.
    """

    segments: list[TranscriptSegment]

    def __new__(cls, segments: Iterable[TranscriptSegment]):
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
        obj = super().__new__(cls, text)
        obj.segments = segments
        return obj

    @classmethod
    def from_text(cls, text: str) -> "Transcript":
        """Build a transcript with no timestamp information (fallback path)."""
        obj = super().__new__(cls, text or "")
        obj.segments = []
        return obj

    @property
    def duration(self) -> float:
        return self.segments[-1].end if self.segments else 0.0


def format_timestamp(seconds: float) -> str:
    """Format seconds as ``M:SS`` (or ``H:MM:SS`` past an hour)."""
    seconds = max(0, int(round(seconds)))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def chunk_segments(
    segments: list[TranscriptSegment],
    max_chars: int = 500,
) -> list[SegmentChunk]:
    """Group consecutive segments into ~``max_chars`` chunks, preserving the
    start/end timestamp and speakers spanned by each chunk."""
    chunks: list[SegmentChunk] = []
    buf: list[str] = []
    buf_indices: list[int] = []
    buf_speakers: list[str] = []
    buf_start: float | None = None
    buf_end: float = 0.0

    def flush() -> None:
        nonlocal buf, buf_indices, buf_speakers, buf_start, buf_end
        if not buf:
            return
        chunks.append(
            SegmentChunk(
                text=" ".join(buf).strip(),
                start=buf_start or 0.0,
                end=buf_end,
                segment_indices=buf_indices,
                speakers=list(dict.fromkeys(buf_speakers)),
            )
        )
        buf, buf_indices, buf_speakers, buf_start, buf_end = [], [], [], None, 0.0

    for i, seg in enumerate(segments):
        text = seg.text.strip()
        if not text:
            continue
        if buf_start is None:
            buf_start = seg.start
        buf.append(text)
        buf_indices.append(i)
        if seg.speaker:
            buf_speakers.append(seg.speaker)
        buf_end = seg.end

        if sum(len(t) for t in buf) >= max_chars:
            flush()

    flush()
    return chunks
