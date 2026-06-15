from core.football.metadata import _clean_hashtags, _fallback_meta, build_sidecar
from core.football.renderer import FootballClip


def _clip(**kw):
    base = dict(path="outputs/football/clip_00.mp4", title="GOLAZO!", event_type="goal",
                start=100.0, end=115.0, final_score=0.8)
    base.update(kw)
    return FootballClip(**base)


def test_clean_hashtags_normalises_and_dedupes():
    assert _clean_hashtags(["#Goal", "real madrid", "GOAL", ""]) == ["goal", "realmadrid"]


def test_fallback_meta_uses_only_known_facts():
    meta = _fallback_meta(_clip(team="Real Madrid", player="Bellingham"), "El Clasico 2026")
    assert "Bellingham" in meta.youtube_title
    assert len(meta.youtube_title) <= 80
    assert "goal" in meta.hashtags
    assert "realmadrid" in meta.hashtags
    assert "El Clasico 2026" in meta.description


def test_build_sidecar_merges_facts_and_copy():
    clip = _clip(minute="78'", score_line="2-1", team="Real Madrid")
    meta = _fallback_meta(clip, "El Clasico")
    sidecar = build_sidecar(clip, meta)
    assert sidecar["event_type"] == "goal"
    assert sidecar["minute"] == "78'"
    assert sidecar["youtube"]["title"]
    assert isinstance(sidecar["youtube"]["hashtags"], list)
    assert sidecar["duration"] == 15.0
