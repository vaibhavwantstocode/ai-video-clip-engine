"""Assembly of the ingestion state graph.

Flow::

    START
      └─► ingest ──(fatal?)──► END
                  └─────────► transcribe ──(fatal?)──► END
                                          └─────────► title
                                                       └─► summary
                                                            └─► extract
                                                                 └─► index ──► END

``ingest`` and ``transcribe`` are hard stages: if either records a ``fatal``
message the graph routes straight to the end, skipping the optional analysis
stages. The optional stages always run in sequence and degrade gracefully.
"""

from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from core.nodes import (
    extract_node,
    index_node,
    ingest_node,
    summary_node,
    title_node,
    transcribe_node,
)
from core.state import PipelineState


def _continue_unless_fatal(next_node: str):
    """Build a router that goes to ``next_node`` unless a fatal error is set."""

    def route(state: PipelineState) -> str:
        return END if state.get("fatal") else next_node

    return route


def build_graph():
    """Build and compile the ingestion `StateGraph`."""
    graph = StateGraph(PipelineState)

    graph.add_node("ingest", ingest_node)
    graph.add_node("transcribe", transcribe_node)
    graph.add_node("title", title_node)
    graph.add_node("summary", summary_node)
    graph.add_node("extract", extract_node)
    graph.add_node("index", index_node)

    graph.add_edge(START, "ingest")
    graph.add_conditional_edges("ingest", _continue_unless_fatal("transcribe"), [END, "transcribe"])
    graph.add_conditional_edges("transcribe", _continue_unless_fatal("title"), [END, "title"])
    graph.add_edge("title", "summary")
    graph.add_edge("summary", "extract")
    graph.add_edge("extract", "index")
    graph.add_edge("index", END)

    return graph.compile()


@lru_cache(maxsize=1)
def get_graph():
    """Return a process-wide compiled graph (compilation is reusable)."""
    return build_graph()
