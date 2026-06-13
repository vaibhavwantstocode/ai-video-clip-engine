"""Assembly of the football ingestion state graph.

Flow::

    START
      └─► ingest ──(fatal?)──► END
                  └─────────► audio_events ──(fatal?)──► END
                                            └─────────► commentary ─► classify
                                                         └─► rank ─► render ─► metadata ──► END

``ingest`` and ``audio_events`` are hard stages: a fatal message routes straight
to the end. The remaining stages degrade gracefully (no loud moments, or a
failed optional stage, simply yields fewer or zero clips).
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from core.football.nodes import (
    audio_events_node,
    classify_node,
    commentary_node,
    ingest_node,
    metadata_node,
    rank_node,
    render_node,
)
from core.football.state import FootballState


def _continue_unless_fatal(next_node: str):
    """Build a router that goes to ``next_node`` unless a fatal error is set."""

    def route(state: FootballState) -> str:
        return END if state.get("fatal") else next_node

    return route


def build_graph():
    """Build and compile the football `StateGraph`."""
    graph = StateGraph(FootballState)

    graph.add_node("ingest", ingest_node)
    graph.add_node("audio_events", audio_events_node)
    graph.add_node("commentary", commentary_node)
    graph.add_node("classify", classify_node)
    graph.add_node("rank", rank_node)
    graph.add_node("render", render_node)
    graph.add_node("metadata", metadata_node)

    graph.add_edge(START, "ingest")
    graph.add_conditional_edges("ingest", _continue_unless_fatal("audio_events"), [END, "audio_events"])
    graph.add_conditional_edges("audio_events", _continue_unless_fatal("commentary"), [END, "commentary"])
    graph.add_edge("commentary", "classify")
    graph.add_edge("classify", "rank")
    graph.add_edge("rank", "render")
    graph.add_edge("render", "metadata")
    graph.add_edge("metadata", END)

    return graph.compile()


@lru_cache(maxsize=1)
def get_graph():
    """Return a process-wide compiled football graph."""
    return build_graph()
