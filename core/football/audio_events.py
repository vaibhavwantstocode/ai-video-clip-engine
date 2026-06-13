"""Tier-1 detection: find loud moments in a match by audio energy alone.

The single most reliable signal that *something happened* in football is a
sustained spike in loudness — the crowd roars and the commentator shouts on a
goal, a great save, or a red card. This module turns the match audio into a
short-time energy envelope and pulls out the peaks, with **no LLM and no new
dependency** (stdlib :mod:`wave` + the already-present :mod:`numpy`).

It is intentionally cheap: it runs over the whole 90 minutes so the expensive
stages (transcription, the classifier LLM) only ever see a handful of candidate
windows. This is the "process a 2-hour video fast" story — lazy evaluation, with
the heavy work deferred to the few seconds that matter.

The output is a list of :class:`~core.football.events.AudioPeak` windows, each
already padded with a buildup lead-in and a celebration tail.
"""

from __future__ import annotations

import logging
import wave

import numpy as np

from core.football import config
from core.football.events import AudioPeak

logger = logging.getLogger(__name__)


def load_wav_mono(path: str) -> tuple[np.ndarray, int]:
    """Load a PCM WAV into a mono float32 array in [-1, 1] plus its sample rate.

    Tailored to the 16 kHz mono PCM that
    :func:`utils.audio_processor.convert_to_wav` produces, but tolerant of
    multi-channel / various sample widths so it is reusable.
    """
    with wave.open(path, "rb") as wav:
        n_channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        raw = wav.readframes(wav.getnframes())

    if not raw:
        return np.zeros(0, dtype=np.float32), sample_rate

    dtype_map = {1: np.uint8, 2: np.int16, 4: np.int32}
    if sample_width not in dtype_map:
        raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")

    samples = np.frombuffer(raw, dtype=dtype_map[sample_width]).astype(np.float32)

    # Normalise to [-1, 1]. 8-bit PCM is unsigned (centre at 128).
    if sample_width == 1:
        samples = (samples - 128.0) / 128.0
    else:
        samples /= float(2 ** (8 * sample_width - 1))

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    return samples, sample_rate


def energy_envelope(samples: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(times, rms)`` — short-time RMS energy and each frame's centre time.

    Uses a cumulative-sum-of-squares trick so the whole match is processed in a
    single vectorised pass (O(n)), rather than materialising one window per hop.
    """
    frame = max(1, int(round(sample_rate * config.FRAME_MS / 1000.0)))
    hop = max(1, int(round(sample_rate * config.HOP_MS / 1000.0)))
    if samples.size < frame:
        return np.zeros(0), np.zeros(0)

    squared = samples.astype(np.float64) ** 2
    csum = np.concatenate(([0.0], np.cumsum(squared)))
    starts = np.arange(0, samples.size - frame + 1, hop)
    frame_energy = (csum[starts + frame] - csum[starts]) / frame
    rms = np.sqrt(frame_energy)
    times = (starts + frame / 2.0) / sample_rate
    return times, rms


def _smooth(values: np.ndarray, window_frames: int) -> np.ndarray:
    """Moving-average smooth so a single transient (a whistle) is not a peak."""
    if window_frames <= 1 or values.size == 0:
        return values
    kernel = np.ones(window_frames) / window_frames
    return np.convolve(values, kernel, mode="same")


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) index ranges of consecutive True values in ``mask``."""
    if not mask.any():
        return []
    padded = np.concatenate(([False], mask, [False]))
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[0::2], edges[1::2]))


def _suppress_by_gap(peaks: list[AudioPeak], min_gap: float) -> list[AudioPeak]:
    """Non-max suppression by time: keep louder peaks, drop near neighbours.

    Two peaks closer than ``min_gap`` are the same moment (a goal's roar and the
    ensuing celebration). Keeping the louder one collapses them into one clip.
    """
    kept: list[AudioPeak] = []
    for peak in sorted(peaks, key=lambda p: p.energy, reverse=True):
        if all(abs(peak.peak_time - k.peak_time) >= min_gap for k in kept):
            kept.append(peak)
    return kept


def detect_peaks(samples: np.ndarray, sample_rate: int) -> list[AudioPeak]:
    """Detect loud moments and return padded candidate windows, best-energy first.

    A frame is a candidate when its smoothed energy exceeds
    ``mean + THRESHOLD_K * std`` over the whole match. Contiguous candidate
    frames are collapsed to their loudest point, near-duplicate peaks are merged
    by ``MIN_GAP_SEC``, energies are normalised to 0..1, and each surviving peak
    is expanded into a ``[peak - PRE_ROLL, peak + POST_ROLL]`` window.
    """
    times, rms = energy_envelope(samples, sample_rate)
    if rms.size == 0:
        return []

    hop_sec = config.HOP_MS / 1000.0
    smoothed = _smooth(rms, max(1, int(round(config.SMOOTH_SEC / hop_sec))))

    mean, std = float(smoothed.mean()), float(smoothed.std())
    if std <= 1e-12:  # flat/silent audio — nothing stands out
        return []

    # Primary: relative spikes above mean + K*std (good for high-dynamic-range
    # audio). Fallback: on a loudness-compressed feed where nothing clears that
    # bar, take the loudest frames by percentile so we still surface candidates.
    threshold = mean + config.THRESHOLD_K * std
    if not (smoothed > threshold).any():
        threshold = float(np.percentile(smoothed, config.FALLBACK_PERCENTILE))
        logger.info("Relative threshold found no peaks; falling back to p%.0f.", config.FALLBACK_PERCENTILE)

    peak_max = float(smoothed.max()) or 1.0
    duration = float(samples.size / sample_rate)

    peaks: list[AudioPeak] = []
    for lo, hi in _contiguous_runs(smoothed > threshold):
        local = lo + int(np.argmax(smoothed[lo:hi]))
        peak_time = float(times[local])
        peaks.append(
            AudioPeak(
                start=max(0.0, peak_time - config.PRE_ROLL_SEC),
                end=min(duration, peak_time + config.POST_ROLL_SEC),
                peak_time=peak_time,
                energy=float(smoothed[local]) / peak_max,
            )
        )

    peaks = _suppress_by_gap(peaks, config.MIN_GAP_SEC)
    peaks.sort(key=lambda p: p.energy, reverse=True)
    peaks = peaks[: config.MAX_PEAKS]
    peaks.sort(key=lambda p: p.start)
    logger.info("Audio-event detection found %d candidate moment(s).", len(peaks))
    return peaks


def detect_peaks_in_file(wav_path: str) -> list[AudioPeak]:
    """Convenience wrapper: load a WAV file and detect its peaks."""
    samples, sample_rate = load_wav_mono(wav_path)
    return detect_peaks(samples, sample_rate)
