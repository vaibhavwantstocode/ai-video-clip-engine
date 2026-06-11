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

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from core.moments import MomentCandidate
from core.transcript import TranscriptSegment
from utils.ffmpeg_tools import get_ffmpeg_executable

CLIPS_DIR = Path("outputs/clips")
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".flv", ".wmv"}

_RENDER_TIMEOUT = int(os.getenv("CLIP_RENDER_TIMEOUT", "300"))


def _subtitle_style() -> str:
    """Caption style (ASS force_style) for the 1080x1920 output.

    Bottom-aligned like normal video subtitles, sitting in the lower band below
    the centred video. Font size and bottom margin are env-tunable.
    """
    font = os.getenv("CLIP_CAPTION_FONT", "Arial")
    size = os.getenv("CLIP_CAPTION_FONTSIZE", "30")
    margin = os.getenv("CLIP_CAPTION_MARGIN", "180")
    return f"Fontname={font},Fontsize={size},Bold=1,Outline=2,Shadow=1,Alignment=2,MarginV={margin}"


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


def _srt_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    millis = int(round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _build_srt(segments: list[TranscriptSegment], start: float, end: float) -> str:
    """Build SRT content for the window, timed relative to the clip start."""
    entries = []
    index = 1
    for seg in segments:
        if seg.end <= start or seg.start >= end:
            continue
        text = seg.text.strip()
        if not text:
            continue
        rel_start = max(seg.start, start) - start
        rel_end = min(seg.end, end) - start
        if rel_end <= rel_start:
            continue
        entries.append(
            f"{index}\n{_srt_timestamp(rel_start)} --> {_srt_timestamp(rel_end)}\n{text}\n"
        )
        index += 1
    return "\n".join(entries)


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
        graph += f"[ov];[ov]subtitles={subtitles_name}:force_style='{_subtitle_style()}'[v]"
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

    srt = _build_srt(segments, start, end)
    srt_name = None
    if srt:
        srt_name = f"clip_{index:02d}.srt"
        (out_dir / srt_name).write_text(srt, encoding="utf-8")

    out_name = f"clip_{index:02d}.mp4"
    _run_ffmpeg(
        ["-ss", f"{start:.3f}", "-i", media_abs, "-t", f"{duration:.3f}",
         "-filter_complex", _vertical_filter(srt_name),
         "-map", "[v]", "-map", "0:a?",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
         "-c:a", "aac", "-movflags", "+faststart", out_name],
        cwd=str(out_dir),
    )
    return Clip(str((out_dir / out_name).resolve()), moment.title, start, end,
                moment.speaker, moment.score, captioned=bool(srt_name), aspect="9:16")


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
            print(f"Rendering clip {i + 1}/{min(limit, len(moments))}: {moment.title}")
            clips.append(_render_one(media_abs, moment, segments, out_dir, i))
        except Exception as exc:  # skip a bad clip, keep the rest
            print(f"  clip {i} failed: {exc}")
    return clips
