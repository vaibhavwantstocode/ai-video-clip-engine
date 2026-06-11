# Scaling & performance

How the pipeline handles long videos, and where the time actually goes. Numbers
below are measured by [`scripts/benchmark.py`](../scripts/benchmark.py) on a
2-minute 1080p clip, `WHISPER_MODEL=base`, CPU-only.

## Where the time goes (measured)

| Stage | Cold | Warm (cached) | Notes |
| --- | ---: | ---: | --- |
| audio (download/convert) | 0.1s | 0.1s | |
| transcription | 7.7s | **0.03s** | faster-whisper (CTranslate2) |
| **diarization** | **70.0s** | **0.01s** | pyannote — the dominant cost |
| title/summary/extract/chapters/moments/critique | ~13s | ~13s | LLM calls |
| render (1 clip) | 20s | 20s | ffmpeg re-encode |
| index (RAG) | 6s | 6s | embeddings + Chroma |
| **TOTAL** | **117s** | **39s (3.0×)** | |

**Finding:** diarization is ~60% of a cold run; transcription and diarization
together are ~66%. Both are deterministic, so caching them is the biggest lever.

## What makes it scale

1. **Content-addressed caching** ([core/cache.py](../core/cache.py)). Transcription
   and diarization results are cached keyed by the audio's SHA-256, so
   re-processing the same source skips both — 77.6s → 0.04s here (the 3× speedup).
   This also slashes cost during development and re-runs.

2. **Sliding-window moment detection** ([core/moments.py](../core/moments.py)).
   A 2-hour transcript is far larger than the LLM context window. We scan it in
   overlapping sentence windows (80 sentences, 15 overlap), extract candidates
   per window, then de-duplicate by time overlap. Detection therefore scales to
   any length instead of overflowing.

3. **Parallel window calls.** Window LLM calls are network-bound, so they run on
   a thread pool (`CLIP_WINDOW_WORKERS`, default 4) — wall-clock for detection
   grows sub-linearly with video length.

4. **GPU path.** Transcription auto-selects CUDA + float16 when a GPU is present
   (CPU int8 otherwise); pyannote likewise moves to GPU in the worker. On GPU,
   the two dominant stages drop by roughly an order of magnitude.

## Projection to a 2-hour video (CPU, base model)

Extrapolating the per-stage rates:

| Stage | ~2h estimate (CPU) | With caching (re-run) | With GPU |
| --- | ---: | ---: | ---: |
| transcription | ~8 min | ~0 | ~1 min |
| diarization | ~70 min | ~0 | ~5-7 min |
| moment detection (windowed, parallel) | ~1-2 min | ~1-2 min | ~1-2 min |
| render (per clip) | ~20s × N | ~20s × N | faster w/ NVENC |

So the realistic levers for long videos are: **run diarization on GPU (or make
it optional)**, **cache aggressively**, and keep detection windowed/parallel.
Diarization is the first thing to offload — which is exactly why it already runs
as an isolated, independently scalable service.

## Further work

- Batched faster-whisper (`BatchedInferencePipeline`) for additional throughput.
- NVENC hardware encoding for render.
- A background job queue so long jobs don't block the request (see roadmap).

## Run it

```bash
python -m scripts.benchmark <youtube-url-or-local-path> [language]
```

Prints a cold run, then a warm run (caches populated), and the speedup.
