# Architecture

## Product

A **podcast-first, language-agnostic clip & intelligence engine**. One input
(YouTube/URL or local file) is turned, with near-zero user effort, into a
speaker-labelled, timestamped transcript, auto-detected chapters, and a set of
ranked, shareable clips with hooks and clickable timestamps. Grounded Q&A and
(later) cross-video search are additional capabilities exposed on top of the
same indexed data — they are not "the product".

## Orchestration backbone: a typed LangGraph state graph

All ingestion work runs through a single LangGraph `StateGraph`. A typed
`PipelineState` object flows through the nodes; each node returns a partial
update that LangGraph merges into the state.

```
ingest ─► transcribe ─► diarize ─► chapters ─► moments ─► render ─► index
 det.       det.          det.        LLM         LLM        det.      det.
```

(Nodes in parentheses arrive in later milestones.)

### Isolated diarization service

`diarize` is special: pyannote.audio needs an older, conflicting `torch` build,
so it runs in its **own virtual environment** under `services/diarization` and
is invoked as a subprocess (JSON over stdout). The main app imports no
torch/pyannote for diarization — see [core/diarizer.py](../core/diarizer.py) and
[services/diarization/README.md](../services/diarization/README.md). Diarization
is optional: with no token/service configured the node is skipped and the rest
of the pipeline is unaffected.

### Deterministic nodes vs. agentic nodes

The guiding principle: **use an LLM agent only where the decision is genuinely
open-ended.** Downloading audio, running Whisper, cutting a clip with ffmpeg, or
embedding text are deterministic — there is one correct way to do each, so they
are plain, individually testable nodes. Wrapping them in an autonomous reasoning
loop would only add cost, latency, and non-determinism.

LLM reasoning is therefore isolated to:

- **`curate_clips`** — given candidate moments, decide which become clips, set
  their boundaries, and generate titles/hooks/captions.
- **chat routing** (`core/qa_router.py`) — an LLM classifies each chat question
  as *local* (answer from a few retrieved chunks) or *global* (themes, "list all
  X", "10 teachings"), routing the latter to a whole-transcript map-reduce so
  aggregation/synthesis questions actually work.
- **`research_agent`** (cross-video, later) — plan multi-step retrieval over the
  knowledge graph to answer questions spanning many videos.

This separation is the design's main engineering claim: the system is agentic
where it benefits from reasoning and deterministic everywhere else.

## State contract

`PipelineState` (see [core/state.py](../core/state.py)) is the single source of
truth passed between nodes. Errors from *optional* stages are accumulated in a
merged `errors` map so a partial failure (e.g. summary generation) never aborts
the whole run; *hard* failures (audio acquisition, empty transcript) short-circuit
to the end and surface as a raised error from the public API.

## Public API stability

`core/pipeline.py::run_pipeline()` remains the public entry point and returns the
same dict shape it always has. It is now a thin facade that builds the graph,
invokes it, and adapts the final state back to that dict — so `app.py`,
`main.py`, and `test.py` are unaffected by the move to LangGraph.

## Module map

| Module | Responsibility |
| --- | --- |
| `core/state.py` | Typed `PipelineState` contract |
| `core/nodes.py` | Graph nodes wrapping each pipeline step |
| `core/graph.py` | Assembles the `StateGraph` (nodes, edges, routing) |
| `core/pipeline.py` | Backward-compatible facade over the graph |
| `core/transcript.py` | Timestamped `Transcript` / segment model |
| `core/transcriber.py` | Local faster-whisper transcription |
| `core/diarizer.py` | Client for the isolated diarization service + speaker assignment |
| `core/moments.py` | LLM-backed chapter and clip-moment detection |
| `core/clipper.py` | ffmpeg render: cut moments into vertical captioned clips |
| `core/cache.py` | Content-hash cache for transcription/diarization (see [scaling.md](scaling.md)) |
| `core/qa_router.py` | Chat routing: local retrieval vs whole-transcript map-reduce |
| `services/diarization/` | Isolated pyannote worker (own venv) |
| `core/vector_store.py` | Chroma index with timestamped chunk metadata |
| `core/rag_engine.py` | Reranked, grounded Q&A with cited timestamps |
| `utils/` | Audio acquisition, ffmpeg, retries, validation |

## Roadmap

| Milestone | Adds |
| --- | --- |
| M0 | Migrate the existing linear pipeline onto the LangGraph backbone, at parity ✅ |
| M1 | Speaker diarization node (local pyannote, isolated service) ✅ |
| M2 | Chapter detection + clip-moment (hook) detection nodes ✅ |
| M3a | ffmpeg `render` node: vertical 9:16 captioned clips ✅ |
| M3b–d | Speaker-tracked reframe, caption styling, `curate_clips` agent |
| M4 | Cross-video knowledge graph + `research_agent` |
