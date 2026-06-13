"""The typed state contract that flows through the football graph.

Mirrors :mod:`core.state` (same reducer pattern for ``errors`` and ``stages``)
but carries football-specific artifacts. It is kept deliberately separate from
the meeting ``PipelineState`` so the two pipelines stay decoupled — neither can
accidentally depend on the other's fields.
"""

from __future__ import annotations

from typing import Annotated, Any, Callable, Optional, TypedDict

# Reserved key used by hard-failure stages (audio acquisition, peak detection)
# to short-circuit the graph; the facade raises when this is set.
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


# Progress-callback signature: (stage, state).
StageCallback = Callable[[str, str], None]


class FootballState(TypedDict, total=False):
    """State shared across all football-graph nodes.

    ``total=False`` because nodes populate fields incrementally; every field is
    optional at the type level and accessed with ``.get(...)``.
    """

    # --- Inputs (set once at invocation) ---
    source: str
    language: str
    callback: Optional[StageCallback]

    # --- Artifacts produced by nodes ---
    media_path: Optional[str]
    audio_path: Optional[str]
    match_title: str               # title of the source video (for metadata)
    peaks: list[Any]               # list[AudioPeak] from Tier-1 detection
    candidates: list[Any]          # list[EventCandidate] after classify/rank
    clips: list[Any]               # list[FootballClip] after render
    metadata: list[Any]            # list[dict] upload-ready sidecar payloads

    # --- Bookkeeping (accumulated via reducers) ---
    errors: Annotated[dict[str, str], merge_errors]
    stages: Annotated[list[tuple[str, str]], append_stages]
    fatal: Optional[str]
