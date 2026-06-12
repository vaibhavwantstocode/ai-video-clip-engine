from core.football.events import (
    EVENT_PRIORITY,
    AudioPeak,
    EventCandidate,
    dedupe,
    fuse_score,
    rank_candidates,
)


def test_goal_has_highest_priority():
    assert EVENT_PRIORITY["goal"] == max(EVENT_PRIORITY.values())
    assert EVENT_PRIORITY["other"] == min(EVENT_PRIORITY.values())


def test_from_peak_seeds_window_and_energy():
    peak = AudioPeak(start=100.0, end=120.0, peak_time=108.0, energy=0.7)
    cand = EventCandidate.from_peak(peak)
    assert (cand.start, cand.end, cand.peak_time, cand.energy) == (100.0, 120.0, 108.0, 0.7)
    assert cand.is_event and cand.event_type == "other"  # not yet classified


def test_fuse_score_in_unit_range_and_goal_beats_foul():
    goal = EventCandidate(0, 15, energy=0.8, confidence=0.8, event_type="goal")
    foul = EventCandidate(0, 15, energy=0.8, confidence=0.8, event_type="foul")
    assert 0.0 <= fuse_score(foul) <= fuse_score(goal) <= 1.0


def test_dedupe_keeps_higher_score_on_overlap():
    a = EventCandidate(100, 120, event_type="goal", final_score=0.9)
    b = EventCandidate(105, 118, event_type="foul", final_score=0.4)  # overlaps a
    c = EventCandidate(300, 320, event_type="skill", final_score=0.6)  # disjoint
    kept = sorted((c.start for c in dedupe([a, b, c])))
    assert kept == [100, 300]


def test_rank_drops_false_peaks_and_truncates():
    goal = EventCandidate(100, 115, energy=0.9, confidence=0.9, event_type="goal")
    foul = EventCandidate(102, 113, energy=0.5, confidence=0.5, event_type="foul")  # overlaps goal
    skill = EventCandidate(300, 315, energy=0.6, confidence=0.7, event_type="skill")
    false_peak = EventCandidate(500, 515, energy=0.9, confidence=0.0, is_event=False)

    ranked = rank_candidates([goal, foul, skill, false_peak], top_n=2)

    assert [c.event_type for c in ranked] == ["goal", "skill"]  # foul deduped, false dropped
    assert all(c.final_score > 0 for c in ranked)
    assert ranked[0].final_score >= ranked[1].final_score
