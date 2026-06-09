"""Helpers for building deep links into a source video at a given timestamp.

Used by the UI/CLI to turn a cited transcript timestamp into a clickable link
that jumps to that exact moment in the original YouTube video. Local files
cannot be deep-linked, so callers fall back to showing the timestamp text.
"""

from __future__ import annotations

from urllib.parse import parse_qs, urlencode, urlparse, urlunparse


def is_youtube(source: str) -> bool:
    """True if ``source`` is a YouTube watch/share URL."""
    if not source:
        return False
    netloc = urlparse(source).netloc.lower()
    return "youtube.com" in netloc or "youtu.be" in netloc


def youtube_url_at(source: str, seconds: float | int | None) -> str | None:
    """Return ``source`` with a ``t=<seconds>s`` start time, or ``None``.

    Returns ``None`` when the source is not a YouTube URL or no timestamp is
    given, so callers can branch on a single truthy check.
    """
    if seconds is None or not is_youtube(source):
        return None

    parts = urlparse(source)
    query = parse_qs(parts.query)
    query["t"] = [f"{int(seconds)}s"]
    flat_query = urlencode({key: values[-1] for key, values in query.items()})
    return urlunparse(parts._replace(query=flat_query))
