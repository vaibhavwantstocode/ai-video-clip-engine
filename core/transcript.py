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

_SENTENCE_ENDINGS = (".", "!", "?", "。", "！", "？", "…")


@dataclass
class Word:
    """A single spoken word with its own timestamps (seconds)."""

    start: float
    end: float
    text: str


@dataclass
class Sentence:
    """A grammatically closed sentence with word-accurate start/end times.

    These are the natural cut boundaries for clips — cutting on sentence edges
    (not raw Whisper segments) avoids chopping words mid-thought.
    """

    start: float
    end: float
    text: str
    speaker: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class TranscriptSegment:
    """A contiguous span of speech with absolute timestamps (in seconds)."""

    start: float
    end: float
    text: str
    speaker: str | None = None
    words: list[Word] = field(default_factory=list)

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
    words: list[Word]
    sentences: list[Sentence]

    def __new__(cls, segments: Iterable[TranscriptSegment]):
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments if s.text.strip()).strip()
        obj = super().__new__(cls, text)
        obj.segments = segments
        obj.words = [w for seg in segments for w in (seg.words or [])]
        obj.sentences = build_sentences(obj.words, segments)
        return obj

    @classmethod
    def from_text(cls, text: str) -> "Transcript":
        """Build a transcript with no timestamp information (fallback path)."""
        obj = super().__new__(cls, text or "")
        obj.segments = []
        obj.words = []
        obj.sentences = []
        return obj

    @property
    def duration(self) -> float:
        return self.segments[-1].end if self.segments else 0.0


def _sentence_from_words(words: list[Word], speaker: str | None = None) -> Sentence:
    text = " ".join(w.text.strip() for w in words if w.text.strip()).strip()
    return Sentence(start=words[0].start, end=words[-1].end, text=text, speaker=speaker)


def _speaker_at(segments: list[TranscriptSegment], start: float, end: float) -> str | None:
    """Speaker of the segment overlapping [start, end] the most (if labelled)."""
    best, best_overlap = None, 0.0
    for seg in segments:
        if not seg.speaker:
            continue
        overlap = min(seg.end, end) - max(seg.start, start)
        if overlap > best_overlap:
            best, best_overlap = seg.speaker, overlap
    return best


def build_sentences(
    words: list[Word],
    segments: list[TranscriptSegment] | None = None,
    max_pause: float = 0.7,
) -> list[Sentence]:
    """Group words into sentences.

    A sentence boundary is either terminal punctuation (``. ! ?``) or a pause
    longer than ``max_pause`` between consecutive words — the pause rule catches
    boundaries that weaker ASR models fail to punctuate. Falls back to one
    sentence per segment when word timestamps are unavailable.
    """
    segments = segments or []
    if not words:
        return [
            Sentence(seg.start, seg.end, seg.text.strip(), seg.speaker)
            for seg in segments
            if seg.text.strip()
        ]

    sentences: list[Sentence] = []
    buffer: list[Word] = []

    def flush() -> None:
        if buffer:
            speaker = _speaker_at(segments, buffer[0].start, buffer[-1].end)
            sentences.append(_sentence_from_words(buffer, speaker))
            buffer.clear()

    for word in words:
        if buffer and (word.start - buffer[-1].end) > max_pause:
            flush()  # long silence -> sentence break
        buffer.append(word)
        if word.text.strip().endswith(_SENTENCE_ENDINGS):
            flush()
    flush()
    return sentences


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
