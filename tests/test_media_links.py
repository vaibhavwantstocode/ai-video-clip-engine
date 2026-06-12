from utils.media_links import is_youtube, youtube_url_at


def test_is_youtube():
    assert is_youtube("https://www.youtube.com/watch?v=abc")
    assert is_youtube("https://youtu.be/abc")
    assert not is_youtube("C:/videos/podcast.mp4")
    assert not is_youtube("")


def test_youtube_url_at_adds_timestamp():
    assert youtube_url_at("https://www.youtube.com/watch?v=abc", 135.7).endswith("t=135s")
    assert youtube_url_at("https://youtu.be/abc", 95).endswith("t=95s")


def test_youtube_url_at_overrides_existing_t():
    url = youtube_url_at("https://www.youtube.com/watch?v=abc&t=10s", 200)
    assert "t=200s" in url and "t=10s" not in url


def test_youtube_url_at_none_for_local_or_missing():
    assert youtube_url_at("C:/videos/podcast.mp4", 95) is None
    assert youtube_url_at("https://youtu.be/abc", None) is None
