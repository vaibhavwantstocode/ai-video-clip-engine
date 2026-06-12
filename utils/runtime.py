"""Process-level runtime fixes applied at entry points.

On Windows, stdout/stderr default to a legacy code page (cp1252) that cannot
encode many characters that legitimately appear in our data — video titles,
non-Latin transcripts (Hindi, CJK, ...), em dashes, emojis. A bare ``print`` of
such text raises ``UnicodeEncodeError`` and can take down a whole pipeline
stage. Reconfiguring the streams to UTF-8 (with ``errors="replace"`` as a final
safety net) makes logging robust regardless of the content's language.
"""

from __future__ import annotations

import logging
import os
import sys

_LOGGING_CONFIGURED = False


def configure_logging(level: str | None = None) -> None:
    """Set up structured stderr logging once (idempotent).

    Level comes from the ``LOG_LEVEL`` env var (default INFO). Call at process
    entry points so library modules can use ``logging.getLogger(__name__)``.
    """
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return
    logging.basicConfig(
        level=(level or os.getenv("LOG_LEVEL", "INFO")).upper(),
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    _LOGGING_CONFIGURED = True


def enable_utf8_output() -> None:
    """Best-effort: switch stdout/stderr to UTF-8 so prints never crash.

    Safe to call multiple times and on streams that don't support
    ``reconfigure`` (e.g. some wrapped/redirected streams), where it is a no-op.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass
