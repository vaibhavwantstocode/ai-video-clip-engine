import wave

import numpy as np

from core.football import config
from core.football.audio_events import (
    _contiguous_runs,
    detect_peaks,
    energy_envelope,
    load_wav_mono,
)


def _signal_with_bursts(sr=16000, duration=120, burst_times=(30, 90), burst_len=3):
    """Quiet baseline noise with loud bursts at the given second marks."""
    rng = np.random.default_rng(0)
    samples = (rng.standard_normal(sr * duration) * 0.01).astype(np.float32)
    for t in burst_times:
        lo, hi = int(t * sr), int((t + burst_len) * sr)
        samples[lo:hi] += (rng.standard_normal(hi - lo) * 0.8).astype(np.float32)
    return samples, sr


def test_energy_envelope_shapes_align():
    samples, sr = _signal_with_bursts(duration=10, burst_times=())
    times, rms = energy_envelope(samples, sr)
    assert times.shape == rms.shape
    assert rms.size > 0
    assert (rms >= 0).all()


def test_contiguous_runs():
    mask = np.array([False, True, True, False, True, False])
    assert _contiguous_runs(mask) == [(1, 3), (4, 5)]


def test_detect_peaks_finds_bursts_with_padded_windows():
    samples, sr = _signal_with_bursts(burst_times=(30, 90))
    peaks = detect_peaks(samples, sr)

    assert len(peaks) == 2
    peak_times = sorted(p.peak_time for p in peaks)
    assert abs(peak_times[0] - 30) < 2.0
    assert abs(peak_times[1] - 90) < 2.0

    first = sorted(peaks, key=lambda p: p.start)[0]
    assert first.start < first.peak_time < first.end          # window straddles the peak
    assert abs(first.peak_time - first.start - config.PRE_ROLL_SEC) < 1.0
    assert all(0.0 <= p.energy <= 1.0 for p in peaks)


def test_detect_peaks_merges_near_duplicates():
    # Two bursts only 5s apart (< MIN_GAP_SEC) collapse into one moment.
    samples, sr = _signal_with_bursts(burst_times=(40, 45))
    peaks = detect_peaks(samples, sr)
    assert len(peaks) == 1


def test_silence_yields_no_peaks():
    assert detect_peaks(np.zeros(16000 * 5, dtype=np.float32), 16000) == []


def test_load_wav_mono_roundtrip(tmp_path):
    sr = 16000
    tone = (np.sin(np.linspace(0, 50, sr)) * 0.5).astype(np.float32)
    pcm = (tone * 32767).astype(np.int16)
    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(pcm.tobytes())

    samples, got_sr = load_wav_mono(str(path))
    assert got_sr == sr
    assert samples.size == sr
    assert np.allclose(samples, tone, atol=1e-3)
