# AI Video Meeting Assistant

> **New here?** Read [docs/study-guide.md](docs/study-guide.md) — a complete,
> self-contained walkthrough of the architecture, every design decision, the
> hard bugs, the system design, and prepared interview answers.

AI Video Meeting Assistant turns a YouTube video, local video, or audio file into a meeting intelligence workspace. It transcribes the source, generates a professional summary, extracts action items, decisions, and open questions, then lets users ask transcript-grounded questions with RAG.

## Features

- YouTube or local audio/video ingestion
- Audio conversion with FFmpeg and pydub
- Local, language-agnostic transcription with faster-whisper, including
  word-level timestamps (no paid speech API; handles English, Hindi/Hinglish,
  and more via auto-detect)
- Optional local speaker diarization (who-said-what) via pyannote, run in an
  isolated environment so it never clashes with the main app's dependencies
- Meeting title and summary generation with Mistral
- Action item, decision, and open-question extraction
- Topical chapter detection and ranked, clip-worthy "Key Moments" with hook
  titles, speakers, and clickable timestamps
- Automatic rendering of the top moments into vertical 9:16 short-form clips
  (blurred background, burned-in captions) ready to download/share
- Transcript-grounded Q&A using LangChain, Chroma, and HuggingFace embeddings,
  with clickable timestamped citations (deep-link into YouTube at the moment)
- LangGraph state-graph orchestration backbone (see `docs/architecture.md`)
- Automated LLM-as-judge evaluation suite — RAG faithfulness/relevance triad
  and a clip-quality rubric (see `evals/`)
- Scales to long videos: content-hash caching of transcription/diarization,
  sliding-window moment detection, and a benchmark harness (see `docs/scaling.md`)
- Async FastAPI backend (non-blocking jobs) + Streamlit UI + CLI; Dockerised
  (see `docs/deployment.md`)
- Unit-tested pure logic (`pytest`) alongside the LLM-judge eval suite
- Request validation for media paths, FFmpeg, language choices, and API keys
- Retry handling for external calls and cleanup of generated audio artifacts

## Architecture

```text
Input video/audio
  -> audio download/conversion
  -> transcription (timestamped segments)
  -> optional speaker diarization (isolated service)
  -> title, summary, and extraction chains
  -> chapter + clip-moment detection
  -> render top moments into vertical 9:16 captioned clips
  -> segment chunking and embeddings (timestamps preserved)
  -> Chroma vector store
  -> RAG chat over transcript context with cited timestamps

Orchestrated as a LangGraph state graph — see docs/architecture.md.
```

## Project Structure

```text
.
├── app.py                  # Streamlit UI
├── api.py                  # Async FastAPI backend (non-blocking jobs)
├── main.py                 # CLI entry point
├── football.py             # Football shorts CLI (parallel pipeline)
├── Dockerfile              # App image (API + UI); see docs/deployment.md
├── docker-compose.yml      # API (:8000) + UI (:8501)
├── test.py                 # Manual smoke-test script
├── core/
│   ├── state.py            # Typed PipelineState contract
│   ├── nodes.py            # Graph nodes wrapping each pipeline step
│   ├── graph.py            # Assembles the LangGraph StateGraph
│   ├── pipeline.py         # Backward-compatible facade over the graph
│   ├── transcript.py       # Timestamped Transcript / segment model
│   ├── transcriber.py      # Local faster-whisper transcription
│   ├── diarizer.py         # Client for the isolated diarization service
│   ├── moments.py          # Chapter + clip-moment (hook) detection
│   ├── clipper.py          # ffmpeg render of vertical captioned clips
│   ├── extractor.py        # Action item, decision, question extraction
│   ├── rag_engine.py       # RAG chain construction and Q&A
│   ├── summarizer.py       # Summary and title generation
│   ├── vector_store.py     # Chroma vector store with timestamp metadata
│   └── football/           # Football shorts pipeline (audio-event detection,
│                           #   event classifier, letterbox renderer)
├── utils/
│   ├── audio_processor.py  # YouTube download and WAV conversion
│   ├── media_links.py      # YouTube timestamp deep-link helpers
│   ├── retrying.py         # Retry helpers for external calls
│   └── validation.py       # Input and environment validation
├── docs/                   # study-guide.md (full walkthrough) + architecture/scaling/deployment
├── evals/                  # LLM-as-judge eval suite (RAG triad + clip rubric)
├── scripts/                # benchmark.py (per-stage timing, cold vs warm)
└── services/
    └── diarization/        # Isolated pyannote worker (own venv) + setup README
```

## Setup

1. Create and activate a virtual environment.

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install Python dependencies.

```bash
pip install -r requirements.txt
```

3. Install FFmpeg and make sure it is available on your `PATH`.

```bash
ffmpeg -version
```

4. Create a `.env` file from the example.

```bash
copy .env.example .env
```

5. Fill in your API keys in `.env`.

## Run the Streamlit App

```bash
streamlit run app.py
```

Then enter a YouTube URL or a local file path, select the language, and run the analysis.

## Run the API (async backend)

```bash
uvicorn api:app --host 0.0.0.0 --port 8000   # docs at http://localhost:8000/docs
```

`POST /jobs` returns a `job_id`; poll `GET /jobs/{id}` for progress and results.
See [docs/deployment.md](docs/deployment.md) for the full API and Docker setup.

## Run with Docker

```bash
docker compose up --build   # API on :8000, UI on :8501
```

## Run the CLI Pipeline

```bash
python main.py
```

## Football Shorts Mode

A second, parallel pipeline turns a full **football match** into short-form 9:16
clips of its key moments (goals, saves, cards, skills) — each with a branded
event banner and an upload-ready metadata sidecar. It detects moments by a lazy
two-tier process (cheap audio-energy peaks over the whole match, then an LLM
event-classifier over only the candidate windows), and letterboxes the match
with space left for your own reaction/overlay. See
[docs/football-mode.md](docs/football-mode.md).

```bash
python football.py
# or non-interactively:
FB_SOURCE=<url-or-local-path> FB_LANGUAGE=auto python football.py
```

Output (clips + `.meta.json` sidecars) lands in `outputs/football/`.

## Run the Tests

```bash
python -m pytest tests/ -q
```

## Run the Smoke Test

```bash
python test.py
```

You can also provide `SMOKE_TEST_SOURCE` and `SMOKE_TEST_LANGUAGE` in your environment to avoid the prompt.

## Environment Variables

| Variable | Required | Purpose |
| --- | --- | --- |
| `MISTRAL_API_KEY` | Yes | Powers summary, extraction, title generation, and RAG answers |
| `WHISPER_MODEL` | No | faster-whisper model size, defaults to `small` (`tiny`/`base`/`small`/`medium`/`large-v3`) |

## Current Limitations

- Long-running jobs execute inside the Streamlit request flow.
- YouTube may block downloads with a bot check. Keeping `yt-dlp` updated
  (`pip install -U yt-dlp`) usually fixes it; otherwise set
  `YTDLP_COOKIES_FROM_BROWSER` (or `YTDLP_COOKIES_FILE`) in `.env` to use your
  logged-in browser cookies.
- Speaker diarization requires the one-time isolated-venv setup in
  `services/diarization/README.md`; without it, diarization is skipped.

These are the next production-hardening targets.

## Roadmap

- Session-isolated vector stores
- Safer rendering and stronger input validation
- Transcript, embedding, and model caching
- Reranked retrieval with citations
- RAG and extraction evaluation suite
- Structured logging and latency metrics
- Exportable meeting reports
