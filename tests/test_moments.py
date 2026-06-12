from core.moments import (
    MomentCandidate,
    _MomentOut,
    _dedupe,
    _sentence_windows,
    _target_moment_count,
    _to_candidate,
)
from core.transcript import Sentence


def test_sentence_windows_single_when_short():
    assert _sentence_windows(50) == [(0, 50)]


def test_sentence_windows_overlap_and_cover_all():
    windows = _sentence_windows(200)
    assert windows[0][0] == 0
    assert windows[-1][1] == 200            # last window reaches the end
    assert windows[1][0] < windows[0][1]    # windows overlap


def test_target_moment_count_bounds():
    assert _target_moment_count(0) == 5
    assert _target_moment_count(60) == 3        # floor
    assert _target_moment_count(100000) == 12   # ceiling


def test_dedupe_keeps_higher_score_on_overlap():
    a = MomentCandidate(0, 20, "A", score=0.9)
    b = MomentCandidate(2, 18, "B", score=0.5)   # overlaps A
    c = MomentCandidate(40, 60, "C", score=0.7)  # disjoint
    kept = sorted(m.title for m in _dedupe([a, b, c]))
    assert kept == ["A", "C"]


def test_to_candidate_pads_and_grows_to_min_length():
    # 8 one-second sentences; pick just sentence 0 (1s) -> grows to >=12s, padded.
    sentences = [Sentence(i, i + 1, f"s{i}.") for i in range(20)]
    raw = _MomentOut(start_index=0, end_index=0, title="t", reason="r", score=0.8)
    cand = _to_candidate(raw, sentences, transcript_duration=20.0)
    assert cand.duration >= 12
    assert cand.start == 0.0                 # clamped (0 - 0.4 pad)
    assert cand.text.startswith("s0.")
