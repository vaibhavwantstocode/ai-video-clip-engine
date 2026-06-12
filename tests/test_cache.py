import core.cache as cache
from core.transcript import Transcript, TranscriptSegment, Word


def test_transcript_cache_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_TRANSCRIPTS", tmp_path / "t")
    segs = [
        TranscriptSegment(
            0, 2, "hello world", speaker="S1",
            words=[Word(0.0, 0.5, "hello"), Word(0.6, 1.0, "world")],
        )
    ]
    cache.save_transcript("k1", Transcript(segs))
    loaded = cache.load_transcript("k1")

    assert loaded is not None
    assert str(loaded) == "hello world"
    assert loaded.segments[0].speaker == "S1"
    assert len(loaded.words) == 2
    assert loaded.words[0].text == "hello"


def test_transcript_cache_miss_returns_none(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_TRANSCRIPTS", tmp_path / "t")
    assert cache.load_transcript("does-not-exist") is None


def test_diarization_turns_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "_DIARIZATION", tmp_path / "d")
    turns = [(0.0, 4.2, "SPEAKER_00"), (4.2, 9.0, "SPEAKER_01")]
    cache.save_turns("h1", turns)
    assert cache.load_turns("h1") == turns


def test_file_sha256_stable(tmp_path):
    f = tmp_path / "a.bin"
    f.write_bytes(b"hello")
    assert cache.file_sha256(str(f)) == cache.file_sha256(str(f))
