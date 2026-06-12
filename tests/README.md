# Tests

Fast, deterministic unit tests for the pure logic — no network, LLM, ffmpeg, or
model downloads — so the suite runs in seconds and is CI-friendly.

```bash
python -m pytest tests/ -q
```

Covered:
- `test_transcript.py` — sentence grouping (punctuation + pause), `Transcript`
  str behaviour, timestamp formatting, segment chunking.
- `test_moments.py` — sliding-window splitting, candidate de-duplication,
  sentence-index → padded/min-length clip spans.
- `test_clipper.py` — caption chunking, ASS timestamp formatting, kinetic vs
  segment caption building, video-extension detection.
- `test_media_links.py` — YouTube detection and timestamp deep-links.
- `test_cache.py` — transcript/diarization cache round-trips and hashing.

LLM-dependent behaviour (moment/critic quality, RAG answers) is measured
separately by the judge-based suite in [`../evals/`](../evals/).
