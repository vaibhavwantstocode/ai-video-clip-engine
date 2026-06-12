from core.clipper import (
    _ass_timestamp,
    _build_ass,
    _chunk_words,
    _looks_like_video,
)
from core.transcript import TranscriptSegment, Word


def test_looks_like_video():
    assert _looks_like_video("a/b/clip.mp4")
    assert _looks_like_video("X.MKV")
    assert not _looks_like_video("podcast.mp3")


def test_ass_timestamp():
    assert _ass_timestamp(0) == "0:00:00.00"
    assert _ass_timestamp(75.5) == "0:01:15.50"


def test_chunk_words_limits():
    words = [Word(i, i + 1, f"w{i}") for i in range(7)]
    chunks = _chunk_words(words, max_words=3, max_chars=99)
    assert all(len(c) <= 3 for c in chunks)
    assert sum(len(c) for c in chunks) == 7


def test_build_ass_kinetic_highlights_current_word():
    seg = TranscriptSegment(
        0, 3, "hello there world",
        words=[Word(0.0, 0.5, "hello"), Word(0.6, 1.0, "there"), Word(1.1, 1.6, "world")],
    )
    ass = _build_ass([seg], 0.0, 3.0)
    assert "PlayResX: 1080" in ass            # real-resolution canvas
    assert "&H00FFFF&" in ass                  # yellow highlight present
    assert ass.count("Dialogue:") == 3         # one event per word


def test_build_ass_segment_fallback_without_words():
    seg = TranscriptSegment(0, 2, "no word timings here")  # words=[]
    ass = _build_ass([seg], 0.0, 2.0)
    assert "Dialogue:" in ass
    assert "no word timings here" in ass
