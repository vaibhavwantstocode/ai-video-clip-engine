"""The typed state contract that flows through the ingestion graph.

`PipelineState` is the single source of truth passed between LangGraph nodes.
Each node receives the current state and returns a *partial* update, which
LangGraph merges in. Two fields use custom reducers so that updates accumulate
instead of overwriting:

- ``errors``  — per-stage failures from optional steps are merged together.
- ``stages``  — an ordered log of stage/state transitions for observability.
"""

from __future__ import annotations

from typing import Annotated, Any, Callable, Optional, TypedDict

from core.transcript import Transcript


# Reserved key used by hard-failure stages (audio acquisition, transcription)
# to short-circuit the graph. The facade raises when this is set.
FATAL_KEY = "fatal"


def merge_errors(existing: dict[str, str] | None, update: dict[str, str] | None) -> dict[str, str]:
    """Reducer: merge per-stage error maps so failures accumulate."""
    return {**(existing or {}), **(update or {})}


def append_stages(
    existing: list[tuple[str, str]] | None,
    update: list[tuple[str, str]] | None,
) -> list[tuple[str, str]]:
    """Reducer: append stage transition records in order."""
    return [*(existing or []), *(update or [])]


# Type alias documenting the progress-callback signature: (stage, state).
StageCallback = Callable[[str, str], None]


class PipelineState(TypedDict, total=False):
    """State shared across all ingestion-graph nodes.

    ``total=False`` because nodes populate fields incrementally; every field is
    therefore optional at the type level and accessed with ``.get(...)``.
    """

    # --- Inputs (set once at invocation) ---
    source: str
    language: str
    session_id: str
    callback: Optional[StageCallback]

    # --- Artifacts produced by nodes ---
    media_path: Optional[str]
    audio_path: Optional[str]
    transcript: Optional[Transcript]
    title: str
    summary: str
    action_items: str
    key_decisions: str
    open_questions: str
    chapters: list[Any]
    moments: list[Any]
    clips: list[Any]
    rag_chain: Optional[Any]

    # --- Bookkeeping (accumulated via reducers) ---
    errors: Annotated[dict[str, str], merge_errors]
    stages: Annotated[list[tuple[str, str]], append_stages]
    fatal: Optional[str]
