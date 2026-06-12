from core.football import config
from core.football.events import EventCandidate
from core.football.renderer import (
    _ass_escape,
    _ass_timestamp,
    _banner_lines,
    _filter_complex,
    _looks_like_video,
    build_overlay_ass,
)


def test_looks_like_video():
    assert _looks_like_video("match.mp4")
    assert _looks_like_video("X.MKV")
    assert not _looks_like_video("commentary.wav")


def test_ass_timestamp():
    assert _ass_timestamp(0) == "0:00:00.00"
    assert _ass_timestamp(75.5) == "0:01:15.50"


def test_ass_escape_neutralises_braces():
    assert "{" not in _ass_escape("a {b} c")
    assert "\n" not in _ass_escape("line1\nline2")


def test_banner_lines_only_includes_known_facts():
    cand = EventCandidate(
        100, 115, event_type="goal", title="Last-minute screamer!",
        minute="90+2'", score_line="2-1", player="Bellingham",
    )
    headline, sub = _banner_lines(cand)
    assert headline == "Last-minute screamer!"
    assert "GOAL" in sub and "90+2'" in sub and "2-1" in sub and "Bellingham" in sub

    bare = EventCandidate(100, 115, event_type="save", title="Stunning stop")
    _, sub2 = _banner_lines(bare)
    assert sub2 == "GREAT SAVE"          # no fabricated minute/score/team


def test_filter_complex_letterboxes_and_optionally_burns_subs():
    no_subs = _filter_complex(None)
    assert "color=c=" in no_subs and "overlay=(W-w)/2:(H-h)/2:shortest=1" in no_subs
    assert no_subs.endswith("[v]")

    with_subs = _filter_complex("clip_00.ass")
    assert "subtitles=clip_00.ass[v]" in with_subs


def test_build_overlay_ass_has_banner_at_real_resolution():
    cand = EventCandidate(100, 115, event_type="goal", title="GOLAZO!", minute="78'")
    ass = build_overlay_ass(cand, clip_start=100.0, duration=15.0)
    assert "PlayResX: 1080" in ass and "PlayResY: 1920" in ass
    assert "Style: Banner," in ass
    assert "GOLAZO!" in ass
    assert "Dialogue:" in ass


def test_build_overlay_ass_empty_when_banner_and_captions_off(monkeypatch):
    monkeypatch.setattr(config, "BANNER", False)
    monkeypatch.setattr(config, "CAPTIONS", False)
    cand = EventCandidate(100, 115, event_type="goal", title="GOLAZO!")
    assert build_overlay_ass(cand, 100.0, 15.0) == ""
