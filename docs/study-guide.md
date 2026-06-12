# AI Video Assistant — Complete Study Guide

> Read this top to bottom and you can explain the entire project — the product
> thesis, the end-to-end flow, every subsystem, every design decision (and the
> ones rejected), the hard bugs, the system design, and the interview answers.

---

## 0. How to use this document

- **§1–§3** give you the pitch and the mental model. Memorise these.
- **§4** is the spine: the pipeline stage by stage. If you only learn one thing, learn this flow.
- **§5** is the deep dive — one subsystem at a time, each with a *Design Decision* box (Decision / Why / Alternatives / Trade-off).
- **§6** is the war stories (dependency hell) — these are gold in interviews.
- **§7–§9** are system design, tech-stack rationale, and a prepared Q&A bank.

---

## 1. What the project is

An **AI engine that turns a long video/podcast into short, shareable, captioned vertical clips**, plus a transcript-intelligence layer (summary, chapters, speaker-labelled transcript, and grounded chat).

**Product thesis (why it's not "just another clipper"):** generic English clipping is a saturated, well-funded market (OpusClip, Vizard, Submagic). The defensible angle is **local-first + language-agnostic + transcript-intelligence depth**, with **clip *quality*** (which moment, where it cuts, how it's captioned) as the real differentiator — not the plumbing. The build deliberately optimises for being a **production-grade, explainable engineering project** rather than trying to out-market incumbents.

**One-line resume version:**
> Built a local-first, language-agnostic **podcast-to-Shorts engine**: a LangGraph pipeline that transcribes (word-level), diarizes, detects clip-worthy moments with a **two-stage LLM critic**, and renders vertical captioned clips — with an **LLM-as-judge eval suite**, **content-hash caching** (3× faster re-runs), an **async FastAPI** backend, Docker, and tests.

---

## 2. The 30-second whiteboard pitch

"A user submits a YouTube URL or file. A **LangGraph** state graph runs the job: download → **faster-whisper** transcription with word timestamps → **pyannote** speaker diarization (in an isolated service) → group words into **sentences** → detect candidate **moments** over sliding windows → a **critic agent** scores and filters them → **ffmpeg** renders vertical 9:16 clips with kinetic captions → index the transcript for **RAG chat**. The deterministic steps are plain graph nodes; LLM reasoning is isolated to where judgement matters (moment selection, the critic, query routing). Quality is measured by an **LLM-as-judge eval suite**; long videos are handled with **caching + windowing**; it's deployable via an **async FastAPI** API and Docker."

---

## 3. High-level architecture

```
                         ┌──────────────── PipelineState (typed) ───────────────┐
                         │ source · media_path · audio_path · transcript ·      │
                         │ chapters · moments · clips · summary · rag_chain ·   │
                         │ errors · stages                                      │
                         └──────────────────────────────────────────────────────┘

 ingest → transcribe → diarize → title → summary → extract → chapters → moments → critique → render → index
  det.      det.        det.*      LLM      LLM       LLM       LLM        LLM       AGENT     det.     det.

  * diarize runs in an ISOLATED venv (subprocess) because pyannote needs a conflicting torch build.

 Entry points (all over the same pipeline):
   • api.py      — async FastAPI (POST /jobs → poll) — the production path
   • app.py      — Streamlit UI (runs inline) — local/dev
   • main.py     — CLI
   • scripts/benchmark.py — per-stage timing
```

**Guiding principle:** *use an LLM agent only where the decision is genuinely open-ended.* Downloading audio, cutting a clip, embedding text are deterministic — plain, testable nodes. Judgement ("is this a good clip?", "is this question global?") is where LLMs live. This is the project's central engineering claim.

---

## 4. The end-to-end flow (the spine)

Each stage is a node in `core/graph.py`. Every node takes the state and returns a partial update; LangGraph merges it. `ingest` and `transcribe` are **hard** stages (failure aborts); the rest are **optional** (degrade gracefully).

| # | Stage | File | Input → Output | One-line purpose |
|---|---|---|---|---|
| 1 | **ingest** | `utils/audio_processor.py` | source → `(media_path, audio_wav)` | Download video once; extract a 16 kHz mono WAV |
| 2 | **transcribe** | `core/transcriber.py` | wav → `Transcript` (segments + words) | Local faster-whisper, word-level timestamps, cached |
| 3 | **diarize** | `core/diarizer.py` → isolated worker | wav + transcript → speaker-labelled transcript | "Who spoke when" (optional) |
| 4 | **title/summary/extract** | `core/summarizer.py`, `extractor.py` | transcript → text | Title, bullet summary, action items/decisions/questions |
| 5 | **chapters** | `core/moments.py` | transcript → `[Chapter]` | Topical sections with timestamps |
| 6 | **moments** | `core/moments.py` | sentences → `[MomentCandidate]` | Candidate clip-worthy spans (sliding-window) |
| 7 | **critique** | `core/critic.py` | candidates → filtered candidates | Score 4 criteria, reject below threshold |
| 8 | **render** | `core/clipper.py` | media + moments → `[Clip]` | ffmpeg 9:16 vertical + kinetic captions |
| 9 | **index** | `core/vector_store.py`, `rag_engine.py` | transcript → retrieval chain | Embed chunks (with timestamps) for chat |

Then `core/pipeline.py::run_pipeline()` adapts the final state into a stable result dict consumed by the UI/API/CLI. **The public API never changed across all of these features** — that backward-compatibility is itself a design goal.

---

## 5. Subsystem deep dives

### 5.1 Orchestration — LangGraph state graph

`core/graph.py` builds a `StateGraph`. Nodes are added, edges wired, and two **conditional** edges implement fatal-error short-circuiting: if `ingest` or `transcribe` set `state["fatal"]`, routing jumps to `END`.

> **Design Decision — why LangGraph, not one big function or one autonomous agent?**
> - **Decision:** a typed state graph with deterministic nodes + a few agentic nodes.
> - **Why:** observability (each node is inspectable/testable), resumability, and a clean separation of deterministic vs. reasoning work.
> - **Alternatives rejected:** (a) a linear function pipeline — no structure for branching/retries; (b) a single autonomous LLM agent deciding every step — flaky, slow, and expensive for deterministic media work, and hard to defend ("the agent can skip a step").
> - **Trade-off:** a framework dependency + a learning curve, paid back by structure and the honest "agentic where it helps" story.

### 5.2 State & error model

`core/state.py` defines `PipelineState` (a `TypedDict`, `total=False` so fields fill incrementally). Two fields use **reducers** so updates accumulate instead of overwrite:
- `errors`: `merge_errors` merges per-stage failure maps.
- `stages`: `append_stages` keeps an ordered transition log (used for the progress callback).

**Hard vs optional stages** (`core/nodes.py`): hard stages set `fatal` and the graph ends; optional stages catch their own exceptions, record `errors[stage]`, and substitute a fallback — so a failed summary never kills the run. This is why the product is robust to partial failure.

### 5.3 Transcription

`core/transcriber.py` uses **faster-whisper** (CTranslate2 backend).
- `word_timestamps=True` + `vad_filter=True`.
- **Device auto-detect:** CUDA + `float16` if a GPU is present, else CPU + `int8`.
- Language hint: `english→en`, `hinglish→auto-detect` (forcing a single language hurts code-switched speech).

> **Design Decision — faster-whisper, local, no paid API.**
> - **Why:** free, self-hostable, ~4× faster than `openai-whisper` on CPU, and it returns word timestamps (which everything downstream needs).
> - **Alternatives rejected:** Sarvam/OpenAI hosted STT (cost + privacy + a hard dependency); `openai-whisper` (slower, no easy word timings path here).
> - **Trade-off:** quality varies by language; large models are slow on CPU — mitigated by caching (§5.11) and the GPU path.

### 5.4 The `Transcript` data model — the cleverest small decision

`core/transcript.py`: `Transcript` **subclasses `str`**. `str(transcript)` is the joined plain text, so every existing string-based consumer (summarizer, extractor, RAG splitter) keeps working unchanged — while `.segments`, `.words`, and `.sentences` carry the timestamped structure for clipping/captions/citations.

> **Design Decision — `Transcript(str)` subclass.**
> - **Why:** add timestamps to the whole pipeline **without rewriting** the string-based code. Backward compatibility for free.
> - **Alternatives rejected:** a separate object passed everywhere (touch every call site) or a side-channel dict (ugly, error-prone).
> - **Trade-off:** subclassing `str` is slightly unusual; documented heavily to avoid surprise.

`Word(start,end,text)`, `Sentence(start,end,text,speaker)`, `TranscriptSegment(...,words=[])`.

### 5.5 Sentence segmentation — the fix for "clips cut mid-sentence"

`build_sentences(words)` groups words into sentences on **two** signals:
1. terminal punctuation (`. ! ?`), and
2. a **pause > 0.7 s** between consecutive words.

> **Why the pause rule:** Whisper's punctuation is unreliable on weaker models, so punctuation-only splitting merges sentences. Pause detection recovers boundaries the ASR failed to punctuate. Falls back to one sentence per segment when no word timings exist.

This is the data foundation that makes clean clip cuts possible (§5.8).

### 5.6 Diarization — the isolated-service war story (your strongest design story)

**Problem:** pyannote.audio needs an **older torch** than the rest of the app (see §6). You cannot have two torch versions in one process.

**Solution:** diarization runs in its **own virtual environment** (`services/diarization/.venv`) and is invoked as a **subprocess** (`services/diarization/worker.py`) that returns JSON speaker turns on stdout. `core/diarizer.py` is a thin client that imports **no** torch/pyannote — it shells out, parses JSON, and maps turns onto transcript segments by **maximum time overlap**, relabelling to friendly `Speaker 1/2…`.

> **Design Decision — isolate a conflicting dependency as a subprocess service.**
> - **Why:** keep the main app on its modern stack; never let pyannote's deps poison it. Diarization is also independently scalable/optional.
> - **Alternatives rejected:** one shared environment (impossible — version conflict); forcing everything onto the old torch (cripples the rest).
> - **Trade-off:** a second venv + subprocess IPC + JSON contract. Worth it; it's also a textbook "decouple incompatible components" answer.
> - **Production note:** in Docker the subprocess-venv model becomes a separate **service/container**; the app already treats diarization as optional, so it degrades gracefully when absent.

### 5.7 Chapters

`detect_chapters` (LLM, structured output) splits the timestamped transcript into a few topical chapters (start time + title + one-line summary); chapter `end` = next chapter's `start`.

### 5.8 Moment detection — sentence indices + sliding windows

`detect_moments` (`core/moments.py`) is the heart of clip selection. Key decisions:

1. **The LLM selects sentence INDEX ranges, not raw timestamps.** The transcript is presented as a numbered sentence list; the model returns `start_index`/`end_index`. We look up the sentence boundaries → clips always cut on full sentences.
2. **Padding:** `start − 0.4 s` (lead-in), `end + 0.6 s` (so the last consonant isn't clipped).
3. **Minimum length:** short picks are grown by whole following sentences to ≥ 12 s.
4. **Sliding windows for long videos:** a 2-hour transcript exceeds the LLM context window, so it's scanned in **overlapping sentence windows** (80 sentences, 15 overlap); candidates from all windows are **de-duplicated** by time overlap.
5. **Parallelism:** window LLM calls are network-bound, so they run on a **thread pool**.

> **Design Decision — index-based selection + windowing.**
> - **Why:** indices guarantee clean boundaries (no mid-word cuts); windowing makes detection scale to any length and never miss a moment at a seam.
> - **Alternatives rejected:** asking for raw seconds then snapping to Whisper segments (segments cut mid-sentence → the original bug); single-pass over the whole transcript (overflows on long videos).

### 5.9 The two-stage critic — the fix for "no hooks / generic clips"

`core/critic.py` adds **Stage 2** to selection. Stage 1 (`detect_moments`) proposes candidates; the **critic** is a separate strict-editor prompt that scores each candidate **1–10** on four criteria — **hook, completeness, payoff, standalone** — and **rejects anything below a cumulative threshold** (default 28/40), keeping the best.

> **Design Decision — separate proposer and critic (two-stage).**
> - **Why:** one prompt that both finds and judges tends to grab the most dramatic paragraph regardless of structure. A separate, harsh critic enforces hook/payoff discipline. **The four criteria deliberately mirror the offline eval rubric (§5.12)** — "good clip" means the same thing at selection time and at evaluation time.
> - **Alternatives rejected:** single-prompt selection (weaker hooks, measured at 0.63 in eval); hard rules only (can't judge "is this a hook?").
> - **Trade-off:** more LLM calls; mitigated because candidates are few and the win in quality is large.

### 5.10 Clip rendering — ffmpeg + ASS captions (the caption-bug story)

`core/clipper.py` renders each top moment:
- **Cut:** `ffmpeg -ss <start> -i <media> -t <dur> … -async 1` (re-encode, audio kept in sync).
- **9:16 vertical with blurred background:** `split` the frame → one copy scaled-to-cover + `boxblur` (background), one scaled-to-fit (foreground), `overlay` centred. No face is ever cropped.
- **Kinetic captions:** built from **word timestamps** into an **`.ass`** subtitle file — 2–3 word chunks, the **currently-spoken word highlighted yellow**, the rest white, bold, positioned to clear the platform UI.

> **Design Decision / Bug — why `.ass` with explicit `PlayResX/Y`.**
> - **The bug:** burning an `.srt` with `force_style` makes ffmpeg assume a **384×288** script canvas, so on a 1080×1920 frame `Fontsize` rendered ~6× too large and `MarginV` put captions at the **top**. (I diagnosed this by **rendering a frame and looking at it.**)
> - **The fix:** generate a full `.ass` file declaring `PlayResX: 1080 / PlayResY: 1920`, so font size and margin are in real output pixels.
> - **Windows subtlety:** the `subtitles` filter's path escaping is painful on Windows, so ffmpeg runs with `cwd` = output dir and the filter sees only a bare filename.

> **Design Decision — keep the source video.** Ingest downloads the full video once (not audio-only) and derives the WAV from it, so the same file is used for transcription *and* clip cutting. `convert_to_wav` uses **ffmpeg directly** (not pydub) because pydub needs a separate `ffprobe` binary that isn't bundled.

### 5.11 RAG chat — retrieval + query routing

- `core/vector_store.py`: transcript is chunked into ~500-char **segment chunks carrying real `start_time`/`end_time`/`speakers`** metadata; embedded with `all-MiniLM-L6-v2` into **Chroma**, in a **session-isolated** directory.
- `core/rag_engine.py`: `ask_question` first **routes** the question via `core/qa_router.py::classify_scope` (an LLM call → `local` or `global`):
  - **local** ("what did he say about X?") → reranked top-k retrieval (`core/reranker.py`, a cross-encoder) → answer grounded in chunks, with **timestamped citations**.
  - **global** ("main theme?", "give me 10 teachings", "list all questions") → **map-reduce over the whole transcript** (`answer_global`), enriched with the already-computed summary/chapters/moments.

> **Design Decision — local/global query routing.**
> - **Why:** naive top-k retrieval physically can't answer aggregation questions (it sees only a few chunks), so it returned "not found". Routing sends those to a whole-transcript synthesis.
> - **Alternatives rejected:** just raise k (band-aid, still misses content on long videos); one autonomous agent (deferred — this is the foundation it would build on).

### 5.12 Evaluation — "how do you know it's good?"

`evals/` is an **LLM-as-judge** harness run against the **real** pipeline:
- **RAG triad** (mirrors Ragas/TruLens): `faithfulness`, `answer_relevance`, `context_relevance`.
- **Clip rubric:** `hook_strength`, `completeness`, `standalone`.
- `python -m evals.run` prints per-item scores + averages over a fixture transcript with `local`, `global`, and deliberately `unanswerable` questions (the last checks the system **refuses** instead of hallucinating).

> **Design Decision — custom LLM-judge instead of Ragas.**
> - **Why:** implementing the metrics yourself makes the logic explicit, avoids dependency friction, and reuses the existing Mistral access. Ragas/TruLens are the documented productionization path.
> - **Result that proves it works:** RAG faithfulness 1.0; the eval independently flagged **hook_strength ≈ 0.63** as the weakest dimension — the same weakness a human noticed. "I feel clips are weak" became "my eval shows hook strength is my weakest metric at 0.63."

### 5.13 Scalability & caching

- `core/cache.py`: **content-hash (SHA-256)** cache for transcription **and** diarization — the two slow deterministic stages. Re-processing the same audio skips both.
- **Measured (2-min clip, base model, CPU):** cold **117 s** → warm **39 s** (**3.0×**); the two cached stages drop 77.6 s → 0.04 s.
- **Bottleneck finding:** diarization is ~60% of a cold run → the first thing to put on GPU / run as a separate service.
- `scripts/benchmark.py` prints the per-stage cold-vs-warm table. `docs/scaling.md` has the 2-hour projection.

### 5.14 API & deployment

- `api.py`: **async FastAPI**. `POST /jobs` returns a `job_id` immediately; the pipeline runs on a **background worker thread**; clients poll `GET /jobs/{id}`. Plus `POST /jobs/{id}/chat` and `GET /jobs/{id}/clips/{n}`. In-memory job store, with the documented upgrade to **Redis/Celery + Postgres + S3**.
- **Docker**: `Dockerfile` (ffmpeg + CPU torch) + `docker-compose.yml` (API :8000 + UI :8501), volumes for clips/caches/models.
- **Logging**: `utils/runtime.py::configure_logging` + module loggers (replaced ad-hoc prints).
- **Tests**: `pytest tests/` — 23 fast, deterministic unit tests (no network/LLM/ffmpeg) for the pure logic; LLM-quality is covered by `evals/`.

---

## 6. The hard problems (dependency war-stories)

These are interview gold — concrete evidence of debugging real production friction. Most stem from diarization's old-torch requirement colliding with a very new local stack.

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | pyannote 3.x won't import (`AudioMetaData`) | torchaudio ≥ 2.9 removed the API | Pin **torch/torchaudio 2.8** in the isolated venv |
| 2 | pyannote 4.x fails decoding on Windows | it depends on `torchcodec`, needs FFmpeg shared libs absent on Windows | Pin **pyannote < 4** |
| 3 | `hf_hub_download() got unexpected 'use_auth_token'` | `huggingface_hub` 1.0 removed the arg | Pin **huggingface_hub < 1.0** in the isolated venv |
| 4 | pyannote checkpoint load crashes | PyTorch 2.6 flipped `torch.load(weights_only=True)` | Force `weights_only=False` in the worker (trusted official checkpoints) |
| 5 | main app's `import torch` crashes after pyannote install | leftover `torchcodec` autoloads a missing DLL; `mistralai`↔opentelemetry pin clash | Clean the main venv; realign opentelemetry; `pip check` clean |
| 6 | `UnicodeEncodeError` on a video title | Windows `cp1252` stdout can't encode a fullwidth pipe `｜` | UTF-8 stdout (`enable_utf8_output`) + yt-dlp `restrictfilenames` |
| 7 | captions huge and at the top | `.srt`+`force_style` assumes a 288 px canvas | Generate `.ass` with `PlayResX/Y = 1080/1920` |
| 8 | mp4 → wav conversion crashes | pydub needs `ffprobe`, which isn't bundled | Convert with **ffmpeg directly** |
| 9 | YouTube "confirm you're not a bot" | yt-dlp anti-bot drift | Update yt-dlp + optional **browser-cookie** fallback |

**The meta-lesson to articulate:** the local ML ecosystem (torch/torchaudio/pyannote/huggingface_hub) moves fast and breaks compatibility; the durable engineering answer is **dependency isolation** (the diarization service) + **pinning** + **verifying with `pip check` and real runs**.

---

## 7. System-design view (and the production upgrade path)

**Current (single-node):** FastAPI app + background thread + in-memory job store; Chroma on local disk; clips on a local volume; diarization as a local subprocess; transcription/diarization cached by content hash.

**Production-scale upgrade (be ready to whiteboard this):**
- **Queue/workers:** replace the background thread with **Redis + Celery/ARQ**; workers pull jobs → horizontal scale.
- **State:** job metadata in **Postgres** (status survives restarts).
- **Storage:** clips and source media in **S3/object storage** (not a local volume).
- **Diarization & transcription:** GPU workers; diarization as its own autoscaled **service** (it's already decoupled).
- **Vector store:** managed/hosted vector DB for multi-tenant isolation.
- **Caching:** the content-hash cache becomes a shared cache (Redis/S3) so all workers benefit.
- **Observability:** structured logs → a log store; add metrics/traces (the per-stage timing already exists).
- **Multi-tenancy/auth:** add user auth + per-user workspaces.

**Why the current design makes that easy:** the pipeline is already a typed graph of independent stages, diarization is already a separate service, work is already cached and content-addressed, and the API already models jobs as async. Each upgrade is a swap, not a rewrite.

---

## 8. Tech stack & rationale (one line each)

| Choice | Why |
|---|---|
| **LangGraph** | typed orchestration; deterministic nodes + isolated agentic nodes |
| **faster-whisper** | local, fast, word-level timestamps, no paid API |
| **pyannote.audio** | best open speaker diarization; isolated due to torch conflict |
| **Mistral** (LangChain) | the LLM for summary/chapters/moments/critic/judge; structured outputs |
| **Chroma + MiniLM + cross-encoder** | local embeddings + reranking for grounded RAG |
| **ffmpeg** | the only realistic tool for cut + reframe + burned captions |
| **FastAPI + uvicorn** | async API, non-blocking jobs, auto docs |
| **pytest** | fast deterministic unit tests; LLM quality measured separately by evals |
| **Docker / compose** | reproducible deployment |

---

## 9. Interview Q&A bank (prepared answers)

**Q: Walk me through the system.** → Use §2 then §4.

**Q: How do you decide whether a clip is good?** → Two layers. At **selection** time a critic scores hook/completeness/payoff/standalone 1–10 and rejects below 28/40. At **evaluation** time the same rubric runs as an LLM-judge over a fixture; that eval flagged hook strength (0.63) as my weakest dimension, which is how I prioritise.

**Q: How do you stop clips cutting mid-sentence?** → I don't cut on raw timestamps. I group words into sentences (punctuation **and** pause), let the LLM pick a **sentence-index range**, then pad ±0.4/0.6 s. Clean boundaries by construction.

**Q: How do you process a 2-hour video fast?** → Bottleneck is diarization (~60% of a cold run, measured). Levers: **content-hash caching** (3× faster re-runs, measured), **sliding-window + parallel** moment detection so the LLM never overflows, and a **GPU path** (auto-detected) — diarization is already a separate service so it scales independently. I have the benchmark numbers and a 2-hr projection in `docs/scaling.md`.

**Q: Why a graph, not just functions or one agent?** → §5.1. Deterministic media work shouldn't be wrapped in a reasoning loop; LLMs go only where judgement matters. Structure, observability, testability.

**Q: Tell me about a hard bug.** → Pick any from §6. The diarization isolation story (torch conflict → subprocess service) is the strongest: it shows dependency-conflict diagnosis and a clean architectural fix.

**Q: How is it production-ready?** → Async API (jobs don't block), Docker, structured logging, tests, graceful degradation (optional stages), caching, and a documented scale-out path (§7).

**Q: How do you know the RAG isn't hallucinating?** → Eval `faithfulness` (1.0 on the fixture, including a correct refusal on an unanswerable question) + grounded answers with timestamped citations + a deliberate "unanswerable" test case.

**Q: What would you do next?** → Speaker-tracked vertical reframe (face detection); a cross-video knowledge graph ("find every time I discussed X across 50 episodes"); Redis/Celery + Postgres + S3 for true horizontal scale; a polished frontend.

---

## 10. Glossary

- **Diarization** — labelling *who* spoke *when*.
- **Word/segment timestamps** — Whisper emits text with start/end times; segments are coarse (~5–8 s, often mid-sentence); we regroup into sentences.
- **ASS** — Advanced SubStation Alpha subtitle format; supports precise styling/positioning and per-word colouring (kinetic captions).
- **LLM-as-judge** — using an LLM with a rubric to score outputs 0–1; the basis of the eval suite and the critic.
- **RAG triad** — faithfulness / answer-relevance / context-relevance.
- **Content-addressed cache** — cache keyed by a hash of the input bytes, so identical input ⇒ cache hit.
- **Reducer (LangGraph)** — a merge function so concurrent/append-style state updates accumulate instead of overwrite.

---

## 11. Run everything

```bash
# Local UI
streamlit run app.py

# Async API
uvicorn api:app --host 0.0.0.0 --port 8000      # docs: /docs

# CLI
python main.py

# Tests / Evals / Benchmark
python -m pytest tests/ -q
python -m evals.run
python -m scripts.benchmark <url-or-path>

# Docker
docker compose up --build
```

See also: [architecture.md](architecture.md) (design rationale), [scaling.md](scaling.md) (performance), [deployment.md](deployment.md) (API/Docker), and `services/diarization/README.md` (the isolated service).
