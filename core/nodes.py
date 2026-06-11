"""Graph nodes wrapping each ingestion step.

Every node takes the current :class:`~core.state.PipelineState` and returns a
*partial* update dict. Nodes come in two flavours:

- **Hard** nodes (``ingest``, ``transcribe``): a failure means the run cannot
  continue, so they record a ``fatal`` message and the graph short-circuits.
- **Optional** nodes (``title``, ``summary``, ``extract``, ``index``): a failure
  is recorded in ``errors`` and a fallback value is substituted, so a partial
  run still returns useful output — matching the original pipeline's behaviour.
"""

from __future__ import annotations

from typing import Callable

from core.clipper import render_clips
from core.critic import critique_moments
from core.diarizer import assign_speakers, diarization_available, diarize
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.moments import detect_chapters, detect_moments
from core.rag_engine import build_rag_chain
from core.state import PipelineState
from core.summarizer import generate_title, summarize
from core.transcriber import transcribe_all
from utils.audio_processor import process_input


# Fallback values for optional stages (kept identical to the original pipeline).
TITLE_FALLBACK = "Untitled Meeting"
SUMMARY_FALLBACK = "Summary unavailable. The transcript is still available for review."
ACTION_ITEMS_FALLBACK = "Action item extraction unavailable."
DECISIONS_FALLBACK = "Decision extraction unavailable."
QUESTIONS_FALLBACK = "Open question extraction unavailable."


def _notify(state: PipelineState, stage: str, status: str) -> dict:
    """Fire the progress callback (if any) and return a stages-log update."""
    callback = state.get("callback")
    if callback:
        callback(stage, status)
    return {"stages": [(stage, status)]}


def _run_optional(state: PipelineState, stage: str, fn: Callable[[], object]):
    """Run an optional stage, returning ``(value, error_message_or_None)``."""
    _notify(state, stage, "active")
    try:
        value = fn()
    except Exception as exc:  # optional stage: degrade gracefully
        _notify(state, stage, "failed")
        return None, str(exc)
    _notify(state, stage, "done")
    return value, None


def ingest_node(state: PipelineState) -> dict:
    """Acquire the source video and derive the transcription WAV (hard stage)."""
    updates = _notify(state, "audio", "active")
    try:
        media_path, audio_path = process_input(state["source"])
    except Exception as exc:
        return {**updates, **_notify(state, "audio", "failed"), "audio_path": None, "fatal": f"audio: {exc}"}
    return {
        **updates,
        **_notify(state, "audio", "done"),
        "media_path": media_path,
        "audio_path": audio_path,
    }


def transcribe_node(state: PipelineState) -> dict:
    """Transcribe the audio into a timestamped Transcript (hard stage)."""
    updates = _notify(state, "transcript", "active")
    try:
        transcript = transcribe_all(state["audio_path"], state.get("language", "english"))
        if not str(transcript).strip():
            raise RuntimeError("Transcription completed, but the transcript is empty.")
    except Exception as exc:
        return {
            **updates,
            **_notify(state, "transcript", "failed"),
            "transcript": None,
            "fatal": f"transcript: {exc}",
        }
    return {**updates, **_notify(state, "transcript", "done"), "transcript": transcript}


def diarize_node(state: PipelineState) -> dict:
    """Attach speaker labels to the transcript via the isolated service.

    Optional: if diarization is not configured the stage is skipped (not an
    error) and the transcript passes through unchanged.
    """
    if not diarization_available():
        return _notify(state, "diarize", "skipped")

    transcript = state["transcript"]
    value, error = _run_optional(
        state, "diarize", lambda: assign_speakers(transcript, diarize(state["audio_path"]))
    )
    if error:
        return {"errors": {"diarize": error}}
    return {"transcript": value}


def title_node(state: PipelineState) -> dict:
    value, error = _run_optional(state, "title", lambda: generate_title(state["transcript"]))
    if error:
        return {"title": TITLE_FALLBACK, "errors": {"title": error}}
    return {"title": value}


def summary_node(state: PipelineState) -> dict:
    value, error = _run_optional(state, "summary", lambda: summarize(state["transcript"]))
    if error:
        return {"summary": SUMMARY_FALLBACK, "errors": {"summary": error}}
    return {"summary": value}


def extract_node(state: PipelineState) -> dict:
    transcript = state["transcript"]

    def extract_all() -> tuple[str, str, str]:
        return (
            extract_action_items(transcript),
            extract_key_decisions(transcript),
            extract_questions(transcript),
        )

    value, error = _run_optional(state, "extract", extract_all)
    if error:
        return {
            "action_items": ACTION_ITEMS_FALLBACK,
            "key_decisions": DECISIONS_FALLBACK,
            "open_questions": QUESTIONS_FALLBACK,
            "errors": {"extract": error},
        }
    action_items, key_decisions, open_questions = value
    return {
        "action_items": action_items,
        "key_decisions": key_decisions,
        "open_questions": open_questions,
    }


def chapters_node(state: PipelineState) -> dict:
    """Detect topical chapters (optional stage)."""
    value, error = _run_optional(state, "chapters", lambda: detect_chapters(state["transcript"]))
    if error:
        return {"chapters": [], "errors": {"chapters": error}}
    return {"chapters": value}


def moments_node(state: PipelineState) -> dict:
    """Detect ranked, clip-worthy moments (optional stage)."""
    value, error = _run_optional(state, "moments", lambda: detect_moments(state["transcript"]))
    if error:
        return {"moments": [], "errors": {"moments": error}}
    return {"moments": value}


def critique_node(state: PipelineState) -> dict:
    """Stage-2 critic: score candidates and drop weak ones (optional stage)."""
    moments = state.get("moments") or []
    if not moments:
        return _notify(state, "critique", "skipped")
    value, error = _run_optional(state, "critique", lambda: critique_moments(moments))
    if error:
        return {"errors": {"critique": error}}  # keep stage-1 moments on failure
    return {"moments": value}


def render_node(state: PipelineState) -> dict:
    """Render the top moments into shareable clip files (optional stage)."""
    media = state.get("media_path")
    moments = state.get("moments") or []
    if not media or not moments:
        return _notify(state, "render", "skipped")

    transcript = state.get("transcript")
    segments = transcript.segments if transcript is not None else []
    value, error = _run_optional(state, "render", lambda: render_clips(media, moments, segments))
    if error:
        return {"clips": [], "errors": {"render": error}}
    return {"clips": value}


def index_node(state: PipelineState) -> dict:
    """Build the RAG retrieval chain over the transcript (optional stage)."""
    value, error = _run_optional(
        state,
        "rag",
        lambda: build_rag_chain(
            state["transcript"],
            session_id=state["session_id"],
            source=state.get("source", ""),
            summary=state.get("summary", ""),
            chapters=state.get("chapters"),
            moments=state.get("moments"),
        ),
    )
    if error:
        return {"rag_chain": None, "errors": {"rag": error}}
    return {"rag_chain": value}
