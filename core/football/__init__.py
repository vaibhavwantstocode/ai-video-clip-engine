"""Football shorts pipeline (parallel mode).

A self-contained pipeline that turns a football match video into short-form
9:16 clips of its key moments (goals, saves, cards, skills). It runs alongside
the meeting/podcast pipeline in :mod:`core` and shares its infrastructure
(ingestion, transcription, ffmpeg) but uses a different "brain": football
moments are **acoustic + visual events**, not good sentences, so detection is a
lazy two-tier process — cheap audio-energy peak detection first, then a
targeted LLM event-classifier over only the candidate windows.

Public entry point: :func:`core.football.pipeline.run_football_pipeline`.

Submodules are imported lazily (the package ``__init__`` stays import-light) so
that pulling in, say, the pure :mod:`core.football.events` helpers never drags
in the Whisper model or ffmpeg.
"""
