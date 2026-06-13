"""Tunable configuration for the football pipeline.

Every knob is read once from the environment under a ``FB_*`` prefix, so the
detection/render behaviour can be tuned per match (e.g. a noisy stadium feed vs.
a quiet studio re-broadcast) without touching code. Defaults are sensible
starting points; the audio thresholds in particular are expected to be tuned
against real footage (see ``docs/football-mode.md``).
"""

from __future__ import annotations

import os


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# --- Tier 1: audio-energy peak detection ---------------------------------
# Short-time RMS energy is computed over FRAME_MS windows stepped by HOP_MS,
# then smoothed over SMOOTH_SEC so a single loud whistle does not register as a
# moment but a sustained roar does.
FRAME_MS = _env_float("FB_FRAME_MS", 50.0)
HOP_MS = _env_float("FB_HOP_MS", 25.0)
SMOOTH_SEC = _env_float("FB_SMOOTH_SEC", 1.5)
# A frame is a peak when its smoothed energy exceeds mean + THRESHOLD_K * std of
# the whole match. Higher K = fewer, more confident candidates. Broadcast feeds
# are loudness-compressed (low dynamic range), so K is modest by default.
THRESHOLD_K = _env_float("FB_THRESHOLD_K", 1.0)
# Fallback: if the relative threshold finds nothing (an extremely compressed
# feed where even the loudest moment barely exceeds the mean), pick the loudest
# frames by this energy percentile instead, so we never silently return zero.
FALLBACK_PERCENTILE = _env_float("FB_FALLBACK_PERCENTILE", 90.0)
# Two peaks closer than MIN_GAP_SEC are merged into one moment.
MIN_GAP_SEC = _env_float("FB_MIN_GAP_SEC", 25.0)
# Each peak is expanded into a clip window: lead-in (buildup) before the peak and
# tail (celebration) after it.
PRE_ROLL_SEC = _env_float("FB_PRE_ROLL_SEC", 8.0)
POST_ROLL_SEC = _env_float("FB_POST_ROLL_SEC", 7.0)
# Safety cap on how many raw peaks go forward to the (paid) classifier.
MAX_PEAKS = _env_int("FB_MAX_PEAKS", 30)

# --- Ranking / fusion -----------------------------------------------------
# Final score = W_ENERGY*energy + W_CONF*confidence + W_PRIORITY*type_priority,
# each term in 0..1. Weights need not sum to 1 (scores are only compared
# relative to each other), but keeping them so makes the score interpretable.
W_ENERGY = _env_float("FB_W_ENERGY", 0.3)
W_CONFIDENCE = _env_float("FB_W_CONFIDENCE", 0.4)
W_PRIORITY = _env_float("FB_W_PRIORITY", 0.3)
# Two candidates overlapping by more than this fraction of the shorter one are
# treated as duplicates (keep the higher-scored).
DEDUPE_OVERLAP = _env_float("FB_DEDUPE_OVERLAP", 0.5)
# How many final shorts to render.
TOP_N = _env_int("FB_TOP_N", 5)

# --- Render ---------------------------------------------------------------
# Show the event/score banner at the top of the short.
BANNER = _env_bool("FB_BANNER", True)
# Burn small commentary captions in the lower band (off by default for football).
CAPTIONS = _env_bool("FB_CAPTIONS", False)
