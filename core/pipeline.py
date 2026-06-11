"""Public pipeline entry point.

This is a thin, backward-compatible facade over the LangGraph ingestion graph
(see :mod:`core.graph`). It builds the initial state, invokes the graph, cleans
up audio artifacts, and adapts the final state back into the dict shape that
``app.py``, ``main.py``, and ``test.py`` already consume — so the move to a
graph backbone is invisible to callers.
"""

from typing import Callable

from core.graph import get_graph
from core.state import PipelineState
from core.vector_store import new_session_id
from utils.audio_processor import cleanup_audio_artifacts
from utils.validation import validate_pipeline_request


# Kept for backward compatibility; the progress callback signature is (stage, state).
PipelineCallback = Callable[[str, str], None]


def run_pipeline(source: str, language: str = "english", callback: PipelineCallback | None = None) -> dict:
    """Run ingestion end-to-end and return the analysis result.

    Raises ``RuntimeError`` if a hard stage (audio acquisition or transcription)
    fails; optional-stage failures are reported in the returned ``errors`` map.
    """
    source, language = validate_pipeline_request(source, language)
    session_id = new_session_id()

    initial: PipelineState = {
        "source": source,
        "language": language,
        "session_id": session_id,
        "callback": callback,
        "errors": {},
        "stages": [],
    }

    final = get_graph().invoke(initial)
    cleanup_paths = [final.get("media_path"), final.get("audio_path")]

    try:
        if final.get("fatal"):
            raise RuntimeError(final["fatal"])
        return {
            "session_id": session_id,
            "source": source,
            "title": final.get("title", "Untitled Meeting"),
            "transcript": final.get("transcript"),
            "summary": final.get("summary"),
            "action_items": final.get("action_items"),
            "key_decisions": final.get("key_decisions"),
            "open_questions": final.get("open_questions"),
            "chapters": final.get("chapters", []),
            "moments": final.get("moments", []),
            "clips": final.get("clips", []),
            "rag_chain": final.get("rag_chain"),
            "errors": final.get("errors", {}),
        }
    finally:
        cleanup_audio_artifacts(cleanup_paths)
