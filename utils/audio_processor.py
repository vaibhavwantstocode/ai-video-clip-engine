import logging
import os
import subprocess
from pathlib import Path

import yt_dlp

from utils.ffmpeg_tools import ensure_ffmpeg_on_path
from utils.retrying import retry_external_call

logger = logging.getLogger(__name__)

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR,exist_ok = True)

FFMPEG_EXECUTABLE = ensure_ffmpeg_on_path()

def _cookie_opts() -> dict:
    """yt-dlp cookie options from the environment, to bypass YouTube's bot check.

    Set one of:
    - ``YTDLP_COOKIES_FROM_BROWSER`` = ``chrome`` | ``edge`` | ``firefox`` | ...
    - ``YTDLP_COOKIES_FILE`` = path to an exported cookies.txt
    """
    opts: dict = {}
    browser = os.getenv("YTDLP_COOKIES_FROM_BROWSER")
    if browser:
        opts["cookiesfrombrowser"] = (browser.strip().lower(),)
    cookie_file = os.getenv("YTDLP_COOKIES_FILE")
    if cookie_file:
        opts["cookiefile"] = cookie_file
    return opts


def _is_bot_block(message: str) -> bool:
    lowered = message.lower()
    return "sign in to confirm" in lowered or "not a bot" in lowered or "confirm you" in lowered


@retry_external_call
def download_youtube_video(url: str) -> str:
    """Download the full video (merged to mp4) so we can both transcribe it and
    cut clips from it later. Returns the local video path."""
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best",
        "merge_output_format": "mp4",
        "outtmpl": output_path,
        "ffmpeg_location": FFMPEG_EXECUTABLE,
        "quiet": True,
        # Keep downloaded filenames ASCII-safe; titles often contain characters
        # (e.g. the fullwidth pipe in "Channel ｜ Episode") that break Windows
        # paths and legacy-codepage console output.
        "restrictfilenames": True,
        **_cookie_opts(),
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            prepared = ydl.prepare_filename(info)
    except yt_dlp.utils.DownloadError as exc:
        if _is_bot_block(str(exc)) and not _cookie_opts():
            raise RuntimeError(
                "YouTube blocked the download with a bot check. Set "
                "YTDLP_COOKIES_FROM_BROWSER=chrome|edge|firefox (or YTDLP_COOKIES_FILE) "
                "in your .env to use your logged-in browser cookies, then retry."
            ) from exc
        raise

    # After merge the real file is the .mp4; fall back to whatever was prepared.
    merged = os.path.splitext(prepared)[0] + ".mp4"
    return merged if os.path.exists(merged) else prepared



def convert_to_wav(input_path: str) -> str:
    """Extract a 16 kHz mono WAV from any audio/video file using ffmpeg.

    Uses ffmpeg directly (not pydub) so no separate ffprobe binary is required —
    the bundled ffmpeg ships without ffprobe, which pydub needs for non-WAV input.
    """
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    subprocess.run(
        [FFMPEG_EXECUTABLE, "-y", "-hide_banner", "-loglevel", "error",
         "-i", input_path, "-vn", "-ac", "1", "-ar", "16000", output_path],
        check=True,
    )
    return output_path


def process_input(source: str) -> tuple[str, str]:
    """Acquire the source and return ``(media_path, audio_wav_path)``.

    ``media_path`` is the original video/audio (downloaded once for URLs, or the
    local file) used later for cutting clips. ``audio_wav_path`` is a 16 kHz mono
    WAV derived from it for transcription. faster-whisper handles long audio
    internally, so we keep one file and preserve absolute timestamps.
    """
    if source.startswith(("http://", "https://")):
        logger.info("Detected URL. Downloading video...")
        media_path = download_youtube_video(source)
    else:
        logger.info("Detected local file.")
        media_path = source

    logger.info("Extracting audio for transcription...")
    wav_path = convert_to_wav(media_path)
    logger.info(f"Media ready — {media_path}")
    return media_path, wav_path


def cleanup_audio_artifacts(paths) -> None:
    """Remove generated WAV files (downloaded audio, converted WAVs, chunks)."""
    if not paths:
        return
    if isinstance(paths, (str, Path)):
        paths = [paths]

    for raw in paths:
        path = Path(raw)
        should_delete = (
            "_chunk_" in path.name
            or path.name.endswith("_converted.wav")
            or path.parent.name == DOWNLOAD_DIR
        )
        if should_delete and path.exists() and path.is_file():
            try:
                path.unlink()
            except OSError as exc:
                logger.info(f"Could not remove generated audio artifact {path}: {exc}")
