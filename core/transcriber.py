"""Local, language-agnostic transcription with word-level timestamps.

Uses faster-whisper (CTranslate2 Whisper) which runs fully locally, is
considerably faster than openai-whisper on CPU, handles long audio internally
via VAD, and returns segment timestamps that the clipping/citation features
depend on. No paid speech API is required.
"""

import logging
import os

from utils.ffmpeg_tools import ensure_ffmpeg_on_path
from core.transcript import Transcript, TranscriptSegment, Word

ensure_ffmpeg_on_path()

from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


# Map the user-facing language choice to a Whisper language hint.
# None means "auto-detect", which is the safest choice for code-switched speech
# such as Hinglish where forcing a single language hurts accuracy.
_LANGUAGE_HINTS = {
    "english": "en",
    "hinglish": None,
    "hindi": "hi",
    "auto": None,
}

_model = None
_model_name = None


def _device_settings() -> tuple[str, str]:
    """Pick device/compute_type. CPU uses int8 for speed; GPU uses float16."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def load_model() -> WhisperModel:
    global _model, _model_name

    requested_model = os.getenv("WHISPER_MODEL", "small")
    if _model is None or _model_name != requested_model:
        device, compute_type = _device_settings()
        logger.info(f"Loading faster-whisper model '{requested_model}' on {device} ({compute_type}) ...")
        _model = WhisperModel(requested_model, device=device, compute_type=compute_type)
        _model_name = requested_model
        logger.info("Whisper model loaded.")
    return _model


def transcribe_file(wav_path: str, language: str = "english") -> Transcript:
    """Transcribe a full audio file into a timestamped Transcript (cached)."""
    from core.cache import load_transcript, save_transcript, transcript_key

    model_name = os.getenv("WHISPER_MODEL", "small")
    key = transcript_key(wav_path, model_name, language)
    cached = load_transcript(key)
    if cached is not None:
        logger.info("Using cached transcript (skipping transcription).")
        return cached

    model = load_model()
    hint = _LANGUAGE_HINTS.get(language.lower(), None)

    logger.info(f"Transcribing {os.path.basename(wav_path)} (language hint: {hint or 'auto'}) ...")
    segments_iter, info = model.transcribe(
        wav_path,
        language=hint,
        task="transcribe",
        vad_filter=True,
        word_timestamps=True,
    )

    segments: list[TranscriptSegment] = []
    for seg in segments_iter:
        text = (seg.text or "").strip()
        if not text:
            continue
        words = [
            Word(start=float(w.start), end=float(w.end), text=w.word)
            for w in (seg.words or [])
            if w.start is not None and w.end is not None and (w.word or "").strip()
        ]
        segments.append(
            TranscriptSegment(start=float(seg.start), end=float(seg.end), text=text, words=words)
        )

    detected = getattr(info, "language", None)
    logger.info(f"Transcription complete — {len(segments)} segments, detected language: {detected}.")
    transcript = Transcript(segments)
    save_transcript(key, transcript)
    return transcript


def transcribe_all(wav_path: str, language: str = "english") -> Transcript:
    """Backwards-compatible entry point used by the pipeline."""
    return transcribe_file(wav_path, language=language)
