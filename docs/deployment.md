# Deployment

The project ships two entry points over the same pipeline:

- **`api.py`** — a FastAPI backend with **non-blocking jobs** (the production path).
- **`app.py`** — the Streamlit UI (runs the pipeline inline; good for local use).

## Async API

Long jobs (transcription, diarization, rendering) run on a background worker, so
requests return immediately with a `job_id` that clients poll.

```bash
uvicorn api:app --host 0.0.0.0 --port 8000      # http://localhost:8000/docs
```

| Method & path | Purpose |
| --- | --- |
| `POST /jobs` | `{ "source": "<url-or-path>", "language": "english" }` → `{ job_id }` |
| `GET /jobs/{id}` | status, per-stage progress, and the result summary |
| `POST /jobs/{id}/chat` | `{ "question": "..." }` → grounded answer over the finished job |
| `GET /jobs/{id}/clips/{n}` | download a rendered clip |
| `GET /health` | liveness |

The job store is in-memory (fine for a single instance). The production upgrade
is a real queue + store — **Redis + Celery/ARQ** for the worker and **Postgres**
for job state — so jobs survive restarts and scale across workers, plus object
storage (S3) for clips instead of the local `outputs/` volume.

## Docker

```bash
cp .env.example .env        # set MISTRAL_API_KEY (HF_TOKEN optional)
docker compose up --build   # API :8000, UI :8501
```

The image installs **ffmpeg** and the **CPU** build of torch. Models download on
first use into the `hf-cache` volume; clips persist in `outputs/`; transcription
and diarization caches persist in `app-cache`.

> These Docker files are provided as reviewed deployment artifacts. Build them in
> an environment with Docker and a few GB free for the image.

## Speaker diarization in production

Locally, diarization runs as a **subprocess against an isolated venv** (pyannote
needs an older torch — see [../services/diarization/README.md](../services/diarization/README.md)).
That isolation doesn't fit inside a single container, so the Docker app runs with
**diarization disabled by default** (the `diarize` node skips gracefully). For
production diarization, run the worker as its **own service/image** and point the
app at it (e.g. expose it over HTTP, or set `DIARIZATION_PYTHON`). The pipeline
already treats diarization as optional, so everything else is unaffected.

## Configuration

All via environment variables / `.env` (see [`.env.example`](../.env.example)):
`MISTRAL_API_KEY` (required), `HF_TOKEN` (diarization), `WHISPER_MODEL`,
`CLIP_*` tuning, `CACHE_DIR`, `YTDLP_COOKIES_*`.
