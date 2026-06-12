"""Client for the isolated speaker-diarization service.

pyannote.audio needs an older, conflicting torch build, so it lives in its own
virtual environment under ``services/diarization`` and is invoked here as a
subprocess. This module deliberately imports **no** torch/pyannote — it only
shells out to the worker and maps the returned speaker turns onto transcript
segments.

Diarization is optional: if the worker venv or ``HF_TOKEN`` is missing,
:func:`diarization_available` returns ``False`` and callers skip it.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from pathlib import Path

from core.transcript import Transcript, TranscriptSegment

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SERVICE_DIR = _REPO_ROOT / "services" / "diarization"
_WORKER = _SERVICE_DIR / "worker.py"

# Diarization of long audio is slow on CPU; allow a generous, overridable cap.
_TIMEOUT_SECONDS = int(os.getenv("DIARIZATION_TIMEOUT", "3600"))


def _hf_token() -> str | None:
    return os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")


def _worker_python() -> Path | None:
    """Locate the isolated venv's interpreter (or an override)."""
    override = os.getenv("DIARIZATION_PYTHON")
    if override:
        path = Path(override)
        return path if path.exists() else None

    for candidate in (
        _SERVICE_DIR / ".venv" / "Scripts" / "python.exe",  # Windows
        _SERVICE_DIR / ".venv" / "bin" / "python",          # POSIX
    ):
        if candidate.exists():
            return candidate
    return None


def diarization_available() -> bool:
    """True only if a token, the worker script, and its venv are all present."""
    return bool(_hf_token()) and _WORKER.exists() and _worker_python() is not None


def diarize(wav_path: str) -> list[tuple[float, float, str]]:
    """Run the worker subprocess and return ``(start, end, speaker)`` turns (cached)."""
    from core.cache import file_sha256, load_turns, save_turns

    audio_hash = file_sha256(wav_path)
    cached = load_turns(audio_hash)
    if cached is not None:
        logger.info("Using cached diarization (skipping pyannote).")
        return cached

    python = _worker_python()
    if python is None:
        raise RuntimeError(
            "Diarization venv not found. See services/diarization/README.md."
        )

    proc = subprocess.run(
        [str(python), str(_WORKER), wav_path],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT_SECONDS,
        env=os.environ.copy(),
    )

    stdout = (proc.stdout or "").strip()
    if not stdout:
        tail = (proc.stderr or "")[-500:]
        raise RuntimeError(f"Diarization worker produced no output. stderr tail: {tail}")

    try:
        payload = json.loads(stdout.splitlines()[-1])
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Could not parse diarization output ({exc}); got: {stdout[:200]}")

    if "error" in payload:
        raise RuntimeError(payload["error"])

    turns = [(float(s), float(e), str(spk)) for s, e, spk in payload.get("turns", [])]
    save_turns(audio_hash, turns)
    return turns


def _best_overlap_speaker(
    seg: TranscriptSegment,
    turns: list[tuple[float, float, str]],
) -> str | None:
    """Return the raw speaker label whose turn overlaps ``seg`` the most."""
    best_label: str | None = None
    best_overlap = 0.0
    for start, end, speaker in turns:
        overlap = min(seg.end, end) - max(seg.start, start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = speaker
    return best_label


def assign_speakers(
    transcript: Transcript,
    turns: list[tuple[float, float, str]],
) -> Transcript:
    """Return a new Transcript with a friendly speaker label on each segment."""
    if not turns or not transcript.segments:
        return transcript

    friendly: dict[str, str] = {}

    def label_for(raw: str | None) -> str | None:
        if raw is None:
            return None
        if raw not in friendly:
            friendly[raw] = f"Speaker {len(friendly) + 1}"
        return friendly[raw]

    relabelled = [
        TranscriptSegment(
            start=seg.start,
            end=seg.end,
            text=seg.text,
            speaker=label_for(_best_overlap_speaker(seg, turns)),
            words=seg.words,
        )
        for seg in transcript.segments
    ]
    return Transcript(relabelled)
