"""Graph nodes wrapping each football-pipeline step.

Same shape as :mod:`core.nodes`: every node takes the current
:class:`~core.football.state.FootballState` and returns a *partial* update dict.

- **Hard** nodes (``ingest``, ``audio_events``): a failure means the run cannot
  continue, so they set ``fatal`` and the graph short-circuits.
- **Optional** nodes (``commentary``, ``classify``, ``rank``, ``render``,
  ``metadata``): failures are recorded in ``errors`` and the run continues with
  whatever it has (possibly zero clips).

Finding *no* loud moments is not an error — it just yields an empty pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from core.football import audio_events as audio
from core.football.classifier import classify_events
from core.football.commentary import transcribe_windows
from core.football.events import EventCandidate, rank_candidates
from core.football.metadata import write_metadata
from core.football.renderer import render_clips
from core.football.state import FootballState
from utils.audio_processor import process_input


def _notify(state: FootballState, stage: str, status: str) -> dict:
    """Fire the progress callback (if any) and return a stages-log update."""
    callback = state.get("callback")
    if callback:
        callback(stage, status)
    return {"stages": [(stage, status)]}


def _run_optional(state: FootballState, stage: str, fn: Callable[[], object]):
    """Run an optional stage, returning ``(value, error_message_or_None)``."""
    _notify(state, stage, "active")
    try:
        value = fn()
    except Exception as exc:  # optional stage: degrade gracefully
        _notify(state, stage, "failed")
        return None, str(exc)
    _notify(state, stage, "done")
    return value, None


def ingest_node(state: FootballState) -> dict:
    """Acquire the match video and its analysis WAV (hard stage)."""
    updates = _notify(state, "ingest", "active")
    try:
        media_path, audio_path = process_input(state["source"])
    except Exception as exc:
        return {**updates, **_notify(state, "ingest", "failed"), "fatal": f"ingest: {exc}"}
    return {
        **updates,
        **_notify(state, "ingest", "done"),
        "media_path": media_path,
        "audio_path": audio_path,
        "match_title": Path(media_path).stem.replace("_", " ").strip(),
    }


def audio_events_node(state: FootballState) -> dict:
    """Tier-1: detect loud candidate moments by audio energy (hard stage)."""
    updates = _notify(state, "audio_events", "active")
    try:
        peaks = audio.detect_peaks_in_file(state["audio_path"])
    except Exception as exc:
        return {**updates, **_notify(state, "audio_events", "failed"), "fatal": f"audio_events: {exc}"}
    return {**updates, **_notify(state, "audio_events", "done"), "peaks": peaks}


def commentary_node(state: FootballState) -> dict:
    """Tier-2 input: transcribe commentary over the candidate windows.

    Seeds an :class:`EventCandidate` per peak with its commentary text/words
    attached, ready for the classifier.
    """
    peaks = state.get("peaks") or []
    if not peaks:
        return _notify(state, "commentary", "skipped")

    def build() -> list[EventCandidate]:
        windows = [(p.start, p.end) for p in peaks]
        transcripts = transcribe_windows(state["audio_path"], windows, state.get("language", "english"))
        candidates = []
        for peak, tr in zip(peaks, transcripts):
            cand = EventCandidate.from_peak(peak)
            cand.commentary = tr.text
            cand.words = tr.words
            candidates.append(cand)
        return candidates

    value, error = _run_optional(state, "commentary", build)
    if error:
        return {"candidates": [], "errors": {"commentary": error}}
    return {"candidates": value}


def classify_node(state: FootballState) -> dict:
    """Tier-2: confirm/type each candidate from its commentary (optional)."""
    candidates = state.get("candidates") or []
    if not candidates:
        return _notify(state, "classify", "skipped")
    value, error = _run_optional(state, "classify", lambda: classify_events(candidates))
    if error:
        return {"errors": {"classify": error}}  # keep unclassified candidates
    return {"candidates": value}


def rank_node(state: FootballState) -> dict:
    """Fuse signals, drop false peaks/duplicates, keep the best N (optional)."""
    candidates = state.get("candidates") or []
    if not candidates:
        return _notify(state, "rank", "skipped")
    value, error = _run_optional(state, "rank", lambda: rank_candidates(candidates))
    if error:
        return {"errors": {"rank": error}}
    return {"candidates": value}


def render_node(state: FootballState) -> dict:
    """Render the ranked moments into branded 9:16 shorts (optional)."""
    media = state.get("media_path")
    candidates = state.get("candidates") or []
    if not media or not candidates:
        return _notify(state, "render", "skipped")
    value, error = _run_optional(state, "render", lambda: render_clips(media, candidates))
    if error:
        return {"clips": [], "errors": {"render": error}}
    return {"clips": value}


def metadata_node(state: FootballState) -> dict:
    """Write an upload-ready metadata sidecar per clip (optional)."""
    clips = state.get("clips") or []
    if not clips:
        return _notify(state, "metadata", "skipped")
    value, error = _run_optional(
        state, "metadata", lambda: write_metadata(clips, state.get("match_title", ""))
    )
    if error:
        return {"metadata": [], "errors": {"metadata": error}}
    return {"metadata": value}
