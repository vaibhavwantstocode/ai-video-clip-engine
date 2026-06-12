from core.football.classifier import _EventOut, _apply, _fallback
from core.football.events import EventCandidate


def test_apply_validates_type_and_clamps_confidence():
    cand = EventCandidate(100, 115, energy=0.8)
    out = _EventOut(
        is_event=True,
        event_type="bogus",      # not a known type -> coerced to "other"
        title="  Screamer!  ",
        confidence=1.7,          # out of range -> clamped to 1.0
        team="",                 # empty -> None
        player="Messi",
    )
    _apply(cand, out, commentary="…and it's in!")
    assert cand.event_type == "other"
    assert cand.title == "Screamer!"
    assert cand.confidence == 1.0
    assert cand.team is None
    assert cand.player == "Messi"
    assert cand.is_event is True


def test_fallback_keeps_moment_on_audio_alone():
    cand = EventCandidate(100, 115, energy=0.5)
    _fallback(cand, commentary="")
    assert cand.is_event is True
    assert cand.event_type == "other"
    assert 0.0 <= cand.confidence <= 0.4   # energy-derived, below classified events
