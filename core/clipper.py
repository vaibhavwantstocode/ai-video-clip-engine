"""Render clip-worthy moments into shareable short-form video files.

For each top-ranked :class:`~core.moments.MomentCandidate`, ffmpeg cuts the
moment from the source media and produces a vertical 9:16 clip with a blurred
background (so nothing is cropped) and burned-in captions built from the
transcript timestamps. Audio-only sources fall back to a trimmed audio clip.

Captions use a per-clip ``.srt`` (timed relative to the clip start). ffmpeg is
run with ``cwd`` set to the output directory so the subtitles filter only sees a
bare filename — avoiding the Windows drive-colon escaping problems that the
``subtitles`` filter is notorious for.
"""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from core.moments import MomentCandidate
from core.transcript import TranscriptSegment
from utils.ffmpeg_tools import get_ffmpeg_executable

logger = logging.getLogger(__name__)

CLIPS_DIR = Path("outputs/clips")
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".flv", ".wmv"}

_RENDER_TIMEOUT = int(os.getenv("CLIP_RENDER_TIMEOUT", "300"))


def _ass_header() -> str:
    """ASS header + style with PlayRes pinned to the real 1080x1920 output.

    Burning an .srt lets ffmpeg assume a 384x288 script canvas, so font size and
    margins come out ~6x too big and mis-positioned. Declaring PlayResX/Y here
    means Fontsize/MarginV are in real output pixels. All tunable via env.
    """
    font = os.getenv("CLIP_CAPTION_FONT", "Arial")
    size = os.getenv("CLIP_CAPTION_FONTSIZE", "64")          # ~px on a 1920-tall frame
    margin = os.getenv("CLIP_CAPTION_MARGIN", "270")          # px up from bottom (clears Shorts UI)
    # Style fields: white text, black outline+shadow, bold, bottom-centre (Align 2).
    return (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        "PlayResX: 1080\n"
        "PlayResY: 1920\n"
        "WrapStyle: 0\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, "
        "ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
        "MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,{font},{size},&H00FFFFFF,&H000000FF,&H00000000,"
        f"&H64000000,1,0,0,0,100,100,0,0,1,3,1,2,60,60,{margin},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n"
    )


@dataclass
class Clip:
    """A rendered clip file plus its metadata."""

    path: str
    title: str
    start: float
    end: float
    speaker: str | None = None
    score: float = 0.0
    captioned: bool = False
    aspect: str = "9:16"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


def _clip_top_n() -> int:
    try:
        return max(1, int(os.getenv("CLIP_TOP_N", "3")))
    except ValueError:
        return 3


def _looks_like_video(path: str) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def _ass_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    centis = int(round(seconds * 100))
    hours, centis = divmod(centis, 360_000)
    minutes, centis = divmod(centis, 6_000)
    secs, centis = divmod(centis, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _chunk_words(words: list, max_words: int = 3, max_chars: int = 15) -> list[list]:
    """Group words into ultra-short caption chunks (≤3 words / ≤15 chars)."""
    chunks: list[list] = []
    current: list = []
    for word in words:
        current.append(word)
        joined = " ".join(w.text.strip() for w in current)
        if len(current) >= max_words or len(joined) >= max_chars:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks


def _build_kinetic_ass(words: list, start: float, end: float) -> str:
    """Word-level kinetic captions: short chunks with the spoken word in yellow.

    One Dialogue event per word: the chunk text is shown with the active word
    coloured yellow (&H00FFFF&) and the rest white, advancing word by word.
    """
    window = [w for w in words if w.end > start and w.start < end and w.text.strip()]
    if not window:
        return ""

    events = []
    for chunk in _chunk_words(window):
        for j, word in enumerate(chunk):
            ev_start = max(0.0, word.start - start)
            ev_end = (chunk[j + 1].start - start) if j + 1 < len(chunk) else (word.end - start)
            if ev_end <= ev_start:
                ev_end = ev_start + 0.08
            rendered = " ".join(
                f"{{\\c&H00FFFF&}}{w.text.strip()}{{\\c&HFFFFFF&}}" if k == j else w.text.strip()
                for k, w in enumerate(chunk)
            )
            events.append(
                f"Dialogue: 0,{_ass_timestamp(ev_start)},{_ass_timestamp(ev_end)},"
                f"Default,,0,0,0,,{rendered}"
            )
    return _ass_header() + "\n".join(events) + "\n"


def _build_segment_ass(segments: list[TranscriptSegment], start: float, end: float) -> str:
    """Fallback captions (one line per segment) when no word timings exist."""
    dialogues = []
    for seg in segments:
        if seg.end <= start or seg.start >= end:
            continue
        text = seg.text.strip().replace("\n", " ")
        if not text:
            continue
        rel_start = max(seg.start, start) - start
        rel_end = min(seg.end, end) - start
        if rel_end <= rel_start:
            continue
        dialogues.append(
            f"Dialogue: 0,{_ass_timestamp(rel_start)},{_ass_timestamp(rel_end)},"
            f"Default,,0,0,0,,{text}"
        )
    if not dialogues:
        return ""
    return _ass_header() + "\n".join(dialogues) + "\n"


def _build_ass(segments: list[TranscriptSegment], start: float, end: float) -> str:
    """Build ASS captions for the window — kinetic word-level if word timings
    are available, otherwise a per-segment fallback."""
    words = [w for seg in segments for w in (seg.words or [])]
    if words:
        return _build_kinetic_ass(words, start, end)
    return _build_segment_ass(segments, start, end)


def _vertical_filter(subtitles_name: str | None) -> str:
    """9:16 blurred-background filtergraph, optionally burning a subtitles file."""
    graph = (
        "[0:v]split=2[v1][v2];"
        "[v1]scale=1080:1920:force_original_aspect_ratio=increase,"
        "crop=1080:1920,setsar=1,boxblur=20:5[bg];"
        "[v2]scale=1080:1920:force_original_aspect_ratio=decrease[fg];"
        "[bg][fg]overlay=(W-w)/2:(H-h)/2"
    )
    if subtitles_name:
        graph += f"[ov];[ov]subtitles={subtitles_name}[v]"
    else:
        graph += "[v]"
    return graph


def _run_ffmpeg(args: list[str], cwd: str) -> None:
    proc = subprocess.run(
        [get_ffmpeg_executable(), "-y", "-hide_banner", "-loglevel", "error", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=_RENDER_TIMEOUT,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {(proc.stderr or '').strip()[-400:]}")


def _render_one(
    media_abs: str,
    moment: MomentCandidate,
    segments: list[TranscriptSegment],
    out_dir: Path,
    index: int,
) -> Clip:
    start, end = moment.start, moment.end
    duration = max(0.1, end - start)
    is_video = _looks_like_video(media_abs)

    if not is_video:
        out_name = f"clip_{index:02d}.m4a"
        _run_ffmpeg(
            ["-ss", f"{start:.3f}", "-i", media_abs, "-t", f"{duration:.3f}",
             "-vn", "-c:a", "aac", out_name],
            cwd=str(out_dir),
        )
        return Clip(str((out_dir / out_name).resolve()), moment.title, start, end,
                    moment.speaker, moment.score, captioned=False, aspect="audio")

    ass = _build_ass(segments, start, end)
    ass_name = None
    if ass:
        ass_name = f"clip_{index:02d}.ass"
        (out_dir / ass_name).write_text(ass, encoding="utf-8")

    out_name = f"clip_{index:02d}.mp4"
    _run_ffmpeg(
        ["-ss", f"{start:.3f}", "-i", media_abs, "-t", f"{duration:.3f}",
         "-filter_complex", _vertical_filter(ass_name),
         "-map", "[v]", "-map", "0:a?",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-c:a", "aac", "-async", "1", "-movflags", "+faststart", out_name],
        cwd=str(out_dir),
    )
    return Clip(str((out_dir / out_name).resolve()), moment.title, start, end,
                moment.speaker, moment.score, captioned=bool(ass_name), aspect="9:16")


def render_clips(
    media_path: str,
    moments: list[MomentCandidate],
    segments: list[TranscriptSegment],
    out_dir: str | Path = CLIPS_DIR,
    top_n: int | None = None,
) -> list[Clip]:
    """Render the top-ranked moments into clip files; skip any that fail."""
    if not media_path or not moments:
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    media_abs = str(Path(media_path).resolve())
    limit = top_n or _clip_top_n()

    clips: list[Clip] = []
    for i, moment in enumerate(moments[:limit]):
        try:
            logger.info(f"Rendering clip {i + 1}/{min(limit, len(moments))}: {moment.title}")
            clips.append(_render_one(media_abs, moment, segments, out_dir, i))
        except Exception as exc:  # skip a bad clip, keep the rest
            logger.info(f"  clip {i} failed: {exc}")
    return clips
