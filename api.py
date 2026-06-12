"""Async REST API for the video pipeline.

The pipeline is long-running (transcription, diarization, rendering), so jobs are
processed on a background worker thread and the HTTP request returns immediately
with a ``job_id``. Clients poll ``GET /jobs/{id}`` for progress/result. This is
the production-shaped path (an API, non-blocking jobs) versus the local
Streamlit UI which runs the pipeline inline.

The in-memory job store is fine for a single instance; the documented production
upgrade is a real queue + store (Redis/Celery, Postgres) so jobs survive
restarts and scale across workers.

Run:  uvicorn api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import asdict, is_dataclass

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from utils.runtime import configure_logging, enable_utf8_output

enable_utf8_output()
configure_logging()
load_dotenv()

from core.pipeline import run_pipeline
from core.rag_engine import ask_question

app = FastAPI(title="AI Video Assistant API", version="1.0")

_jobs: dict[str, dict] = {}
_lock = threading.Lock()


class JobRequest(BaseModel):
    source: str
    language: str = "english"


class ChatRequest(BaseModel):
    question: str


def _serialize(value):
    """Make dataclasses (moments, chapters, clips) JSON-friendly."""
    if is_dataclass(value):
        return {k: _serialize(v) for k, v in asdict(value).items()}
    if isinstance(value, list):
        return [_serialize(v) for v in value]
    return value


def _result_summary(result: dict) -> dict:
    """The JSON-safe subset of a pipeline result (no rag_chain / transcript blob)."""
    return {
        "session_id": result.get("session_id"),
        "title": result.get("title"),
        "summary": result.get("summary"),
        "action_items": result.get("action_items"),
        "key_decisions": result.get("key_decisions"),
        "open_questions": result.get("open_questions"),
        "chapters": _serialize(result.get("chapters", [])),
        "moments": _serialize(result.get("moments", [])),
        "clips": _serialize(result.get("clips", [])),
        "errors": result.get("errors", {}),
    }


def _run_job(job_id: str, source: str, language: str) -> None:
    def on_stage(stage: str, status: str) -> None:
        with _lock:
            _jobs[job_id]["stages"].append({"stage": stage, "status": status})

    with _lock:
        _jobs[job_id]["status"] = "running"
    try:
        result = run_pipeline(source, language, callback=on_stage)
        with _lock:
            _jobs[job_id]["status"] = "done"
            _jobs[job_id]["result"] = result            # full result (holds rag_chain)
            _jobs[job_id]["summary"] = _result_summary(result)
    except Exception as exc:  # noqa: BLE001 - report any failure to the client
        with _lock:
            _jobs[job_id]["status"] = "failed"
            _jobs[job_id]["error"] = str(exc)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/jobs")
def create_job(req: JobRequest) -> dict:
    job_id = uuid.uuid4().hex[:12]
    with _lock:
        _jobs[job_id] = {"status": "queued", "stages": [], "result": None, "summary": None, "error": None}
    threading.Thread(target=_run_job, args=(job_id, req.source, req.language), daemon=True).start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return {
            "job_id": job_id,
            "status": job["status"],
            "stages": job["stages"],
            "result": job["summary"],
            "error": job["error"],
        }


@app.post("/jobs/{job_id}/chat")
def chat(job_id: str, req: ChatRequest) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        result = job["result"] if job else None
    if result is None:
        raise HTTPException(status_code=409, detail="job not finished or not found")
    return ask_question(result.get("rag_chain"), req.question)


@app.get("/jobs/{job_id}/clips/{index}")
def download_clip(job_id: str, index: int):
    with _lock:
        job = _jobs.get(job_id)
        clips = job["result"].get("clips", []) if job and job["result"] else []
    if index < 0 or index >= len(clips):
        raise HTTPException(status_code=404, detail="clip not found")
    return FileResponse(clips[index].path, filename=f"clip_{index:02d}.mp4")
