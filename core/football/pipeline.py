"""Public entry point for the football shorts pipeline.

A thin facade over the football LangGraph (see :mod:`core.football.graph`),
mirroring :mod:`core.pipeline`: it validates the request, builds the initial
state, invokes the graph, cleans up the generated WAV, and returns a plain dict
of results (clips + metadata).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from core.football.graph import get_graph
from core.football.state import FootballState
from utils.audio_processor import cleanup_audio_artifacts
from utils.ffmpeg_tools import get_ffmpeg_executable

FootballCallback = Callable[[str, str], None]

# Video container types we can cut clips from (audio-only sources can't be
# letterboxed into a watchable short).
_VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".flv", ".wmv"}


class FootballRequestError(ValueError):
    """Raised when a football request cannot be processed."""


def _is_url(source: str) -> bool:
    parsed = urlparse(source)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def validate_request(source: str, language: str) -> tuple[str, str]:
    """Light, decoupled validation (any commentary language is allowed)."""
    source = (source or "").strip()
    language = (language or "auto").strip().lower()
    if not source:
        raise FootballRequestError("Provide a match video URL or a local file path.")

    try:
        get_ffmpeg_executable()
    except Exception as exc:
        raise FootballRequestError("FFmpeg is not available. Install FFmpeg or imageio-ffmpeg.") from exc

    key = (os.getenv("MISTRAL_API_KEY") or "").strip()
    if not key or key.lower().startswith("your_"):
        raise FootballRequestError("MISTRAL_API_KEY is not set in your environment or .env file.")

    if _is_url(source):
        return source, language

    path = Path(source).expanduser()
    if not path.is_file():
        raise FootballRequestError(f"Local media file was not found: {path}")
    if path.suffix.lower() not in _VIDEO_EXTS:
        allowed = ", ".join(sorted(_VIDEO_EXTS))
        raise FootballRequestError(f"Football mode needs a video file. Allowed: {allowed}.")
    return str(path), language


def run_football_pipeline(
    source: str, language: str = "auto", callback: FootballCallback | None = None
) -> dict:
    """Run football ingestion end-to-end and return clips + metadata.

    Raises ``RuntimeError`` if a hard stage (ingest or audio-event detection)
    fails; optional-stage failures are reported in the returned ``errors`` map.
    """
    source, language = validate_request(source, language)

    initial: FootballState = {
        "source": source,
        "language": language,
        "callback": callback,
        "errors": {},
        "stages": [],
    }

    final = get_graph().invoke(initial)
    cleanup_paths = [final.get("audio_path")]

    try:
        if final.get("fatal"):
            raise RuntimeError(final["fatal"])
        return {
            "source": source,
            "match_title": final.get("match_title", ""),
            "media_path": final.get("media_path"),
            "peaks": final.get("peaks", []),
            "candidates": final.get("candidates", []),
            "clips": final.get("clips", []),
            "metadata": final.get("metadata", []),
            "errors": final.get("errors", {}),
        }
    finally:
        cleanup_audio_artifacts(cleanup_paths)
