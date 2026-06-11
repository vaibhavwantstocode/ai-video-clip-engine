"""Content-addressed cache for the expensive, deterministic pipeline stages.

Transcription and diarization are the slowest steps (roughly real-time on CPU)
and are *deterministic* for a given audio file + model. Caching their results
keyed by the audio's content hash makes re-processing the same source nearly
instant — the difference between a cold and warm run in the benchmark, and a big
real-world cost saver.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from core.transcript import Transcript, TranscriptSegment, Word

CACHE_DIR = Path(os.getenv("CACHE_DIR", ".cache"))
_TRANSCRIPTS = CACHE_DIR / "transcripts"
_DIARIZATION = CACHE_DIR / "diarization"


def file_sha256(path: str) -> str:
    """Streaming SHA-256 of a file (handles multi-GB audio cheaply)."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --- transcript cache -----------------------------------------------------

def transcript_key(wav_path: str, model: str, language: str) -> str:
    return f"{file_sha256(wav_path)}-{model}-{language}"


def load_transcript(key: str) -> Transcript | None:
    path = _TRANSCRIPTS / f"{key}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        segments = [
            TranscriptSegment(
                start=s["start"],
                end=s["end"],
                text=s["text"],
                speaker=s.get("speaker"),
                words=[Word(w["start"], w["end"], w["text"]) for w in s.get("words", [])],
            )
            for s in data["segments"]
        ]
        return Transcript(segments)
    except Exception:
        return None


def save_transcript(key: str, transcript: Transcript) -> None:
    _TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
    data = {
        "segments": [
            {
                "start": s.start,
                "end": s.end,
                "text": s.text,
                "speaker": s.speaker,
                "words": [{"start": w.start, "end": w.end, "text": w.text} for w in (s.words or [])],
            }
            for s in transcript.segments
        ]
    }
    (_TRANSCRIPTS / f"{key}.json").write_text(json.dumps(data), encoding="utf-8")


# --- diarization cache ----------------------------------------------------

def load_turns(audio_hash: str) -> list[tuple[float, float, str]] | None:
    path = _DIARIZATION / f"{audio_hash}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [(float(s), float(e), str(spk)) for s, e, spk in data]
    except Exception:
        return None


def save_turns(audio_hash: str, turns: list[tuple[float, float, str]]) -> None:
    _DIARIZATION.mkdir(parents=True, exist_ok=True)
    (_DIARIZATION / f"{audio_hash}.json").write_text(json.dumps(turns), encoding="utf-8")
