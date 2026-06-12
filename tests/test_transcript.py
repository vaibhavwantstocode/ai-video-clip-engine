from core.transcript import (
    Transcript,
    TranscriptSegment,
    Word,
    build_sentences,
    chunk_segments,
    format_timestamp,
)


def test_transcript_is_a_string_with_segments():
    segs = [TranscriptSegment(0, 2, "hello"), TranscriptSegment(2, 4, "world")]
    t = Transcript(segs)
    assert isinstance(t, str)
    assert str(t) == "hello world"
    assert t.upper() == "HELLO WORLD"   # behaves as a str
    assert len(t.segments) == 2
    assert t.duration == 4


def test_format_timestamp():
    assert format_timestamp(0) == "0:00"
    assert format_timestamp(75) == "1:15"
    assert format_timestamp(3661) == "1:01:01"


def test_build_sentences_splits_on_punctuation_and_pause():
    words = [
        Word(0.0, 0.6, " Discipline"),
        Word(0.6, 0.9, " beats"),
        Word(0.9, 1.8, " motivation"),   # no punctuation
        Word(2.9, 3.2, " Start"),        # >0.7s pause -> new sentence
        Word(3.2, 3.9, " today."),       # punctuation -> new sentence
        Word(4.5, 4.8, " Again."),
    ]
    sentences = build_sentences(words)
    assert [s.text for s in sentences] == [
        "Discipline beats motivation",
        "Start today.",
        "Again.",
    ]
    assert sentences[0].start == 0.0 and sentences[0].end == 1.8


def test_build_sentences_fallback_to_segments_without_words():
    segs = [TranscriptSegment(0, 2, "one.", speaker="S1"), TranscriptSegment(2, 4, "two.")]
    sentences = build_sentences([], segs)
    assert [s.text for s in sentences] == ["one.", "two."]
    assert sentences[0].speaker == "S1"


def test_chunk_segments_preserves_timestamps():
    segs = [TranscriptSegment(0, 5, "a" * 300), TranscriptSegment(5, 10, "b" * 300)]
    chunks = chunk_segments(segs, max_chars=500)
    assert chunks[0].start == 0
    assert chunks[-1].end == 10
