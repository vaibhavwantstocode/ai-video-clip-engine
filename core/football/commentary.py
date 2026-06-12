"""Tier-2 input: transcribe the commentary over candidate windows only.

Transcribing a full 90-minute match is slow and wasteful when only a handful of
seconds matter. Tier-1 (:mod:`core.football.audio_events`) has already narrowed
the match to a few loud windows, so here we load the audio once and run Whisper
on just those slices — directly reusing the model singleton from
:mod:`core.transcriber`.

The commentary text is what lets the classifier tell *what* happened ("…and it's
a GOAL!" vs. "…dangerous tackle, the referee reaches for his pocket"), and the
lightweight keyword helper gives it an extra hint plus a cheap secondary signal.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from core.football.audio_events import load_wav_mono
from core.transcript import Word

logger = logging.getLogger(__name__)

# faster-whisper expects float32 mono PCM at this rate; convert_to_wav emits it.
WHISPER_SAMPLE_RATE = 16000

# Local language-hint map (kept here so the football path stays decoupled from
# the meeting transcriber's internals). None = auto-detect, safest for code-
# switched commentary.
_LANGUAGE_HINTS = {"english": "en", "hinglish": None, "hindi": "hi", "auto": None}

# Commentary cues per event type, used only as a hint to the classifier and as a
# cheap secondary signal. Deliberately small and multilingual-ish; the LLM does
# the real disambiguation.
EVENT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "goal": ("goal", "gol", "scores", "nets", "back of the net", "golazo"),
    "save": ("save", "saved", "denied", "keeper", "parried"),
    "near_miss": ("wide", "off the post", "crossbar", "so close", "inches"),
    "card": ("yellow card", "red card", "booked", "sent off", "penalty"),
    "foul": ("foul", "tackle", "free kick", "handball", "offside"),
    "skill": ("brilliant", "skill", "nutmeg", "stepover", "what a run"),
}


@dataclass
class WindowTranscript:
    """Commentary transcribed over a single candidate window (absolute times)."""

    start: float
    end: float
    text: str = ""
    words: list[Word] = field(default_factory=list)


def keyword_hits(text: str) -> list[str]:
    """Return the event types whose commentary cues appear in ``text``."""
    lowered = text.lower()
    return [etype for etype, cues in EVENT_KEYWORDS.items() if any(c in lowered for c in cues)]


def _resolve_hint(language: str) -> str | None:
    return _LANGUAGE_HINTS.get((language or "").lower(), None)


def transcribe_windows(
    wav_path: str, windows: list[tuple[float, float]], language: str = "english"
) -> list[WindowTranscript]:
    """Transcribe commentary over each ``(start, end)`` window (seconds).

    Loads the WAV once and feeds Whisper a numpy slice per window so cost scales
    with the *candidate* seconds, not the match length. Word timings are offset
    back to absolute match time so they line up with the source video.
    """
    if not windows:
        return []

    from core.transcriber import load_model  # lazy: avoids loading Whisper on import

    samples, sample_rate = load_wav_mono(wav_path)
    if sample_rate != WHISPER_SAMPLE_RATE:
        logger.warning(
            "Expected %d Hz audio for Whisper, got %d Hz; results may degrade.",
            WHISPER_SAMPLE_RATE,
            sample_rate,
        )
    model = load_model()
    hint = _resolve_hint(language)

    results: list[WindowTranscript] = []
    for start, end in windows:
        lo, hi = int(max(0.0, start) * sample_rate), int(end * sample_rate)
        clip = samples[lo:hi]
        if clip.size == 0:
            results.append(WindowTranscript(start=start, end=end))
            continue

        segments, _ = model.transcribe(
            clip.astype(np.float32),
            language=hint,
            task="transcribe",
            vad_filter=False,  # window is already tight; VAD can drop shouted speech
            word_timestamps=True,
        )

        texts: list[str] = []
        words: list[Word] = []
        for seg in segments:
            seg_text = (seg.text or "").strip()
            if seg_text:
                texts.append(seg_text)
            for w in seg.words or []:
                if w.start is None or w.end is None or not (w.word or "").strip():
                    continue
                words.append(Word(start=float(w.start) + start, end=float(w.end) + start, text=w.word))

        results.append(
            WindowTranscript(start=start, end=end, text=" ".join(texts).strip(), words=words)
        )

    logger.info("Transcribed commentary over %d candidate window(s).", len(results))
    return results
