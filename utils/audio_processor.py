import yt_dlp
from pydub import AudioSegment
import os
from pathlib import Path

from utils.ffmpeg_tools import ensure_ffmpeg_on_path
from utils.retrying import retry_external_call

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR,exist_ok = True)

FFMPEG_EXECUTABLE = ensure_ffmpeg_on_path()
AudioSegment.converter = FFMPEG_EXECUTABLE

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
def download_youtube_audio(url :str) ->str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
                "preferredquality": "192",
            }
        ],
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
            filename = ydl.prepare_filename(info).replace(".webm", ".wav").replace(".m4a", ".wav")
        return filename
    except yt_dlp.utils.DownloadError as exc:
        if _is_bot_block(str(exc)) and not _cookie_opts():
            raise RuntimeError(
                "YouTube blocked the download with a bot check. Set "
                "YTDLP_COOKIES_FROM_BROWSER=chrome|edge|firefox (or YTDLP_COOKIES_FILE) "
                "in your .env to use your logged-in browser cookies, then retry."
            ) from exc
        raise



def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to WAV format using pydub."""
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000) #16khz
    audio.export(output_path, format="wav")
    return output_path



def chunk_audio(wav_path : str , chunk_minutes : int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_ms = chunk_minutes * 60 * 1000 

    chunks = []

    for i, start in enumerate(range(0,len(audio),chunk_ms)):
        chunk = audio[start : start + chunk_ms]
        chunk_path = f"{wav_path}_chunk_{i}.wav"
        chunk.export(chunk_path , format = "wav")

        chunks.append(chunk_path)
    
    return chunks

def process_input(source: str) -> str:
    """Acquire the source and return a single WAV path ready for transcription.

    faster-whisper handles long audio internally (with VAD), so we no longer
    pre-chunk; keeping one file preserves absolute timestamps across the whole
    recording, which the clipping/citation features rely on.
    """
    if source.startswith(("http://", "https://")):
        print("Detected URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print(f"Audio ready — {wav_path}")
    return wav_path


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
                print(f"Could not remove generated audio artifact {path}: {exc}")
