from core.football.commentary import _resolve_hint, keyword_hits


def test_keyword_hits_detects_goal_and_card():
    hits = keyword_hits("And it's a GOAL! What a finish. The keeper had no chance.")
    assert "goal" in hits

    hits = keyword_hits("Reckless tackle, the referee shows a red card straight away.")
    assert "card" in hits


def test_keyword_hits_empty_when_no_cue():
    assert keyword_hits("The players are walking back to the centre circle.") == []


def test_resolve_hint_maps_languages():
    assert _resolve_hint("english") == "en"
    assert _resolve_hint("hindi") == "hi"
    assert _resolve_hint("hinglish") is None   # auto-detect for code-switched
    assert _resolve_hint("unknown") is None
