"""Render confirmed football moments into branded 9:16 short-form clips.

The layout is deliberately *not* the podcast pipeline's blurred-background fill —
football is wide and the ball is small, so squeezing the whole pitch behind a
blur leaves the action a tiny speck. Instead each short is **letterboxed**:

    ┌────────────────────┐  1080 x 1920, dark branded canvas
    │   ⚽ GOAL — 78'      │  ← event/score banner (ASS, top dark band)
    │  2-1 • Real Madrid  │
    │░░░░░░░░░░░░░░░░░░░░░░│
    │█ match full-width █ │  ← match scaled to 1080 wide, centred band
    │░░░░░░░░░░░░░░░░░░░░░░│
    │                     │  ← empty dark band for the user's reaction/overlay
    └────────────────────┘

The match keeps its real aspect (no cropping), the banner reads instantly on a
muted feed, and the lower band is left clear for the creator to composite a
reaction cam. Text is drawn with ASS (fonts by name, PlayRes pinned to the real
1080x1920) — the same approach that fixed the podcast caption-size bug — rather
than ffmpeg ``drawtext`` with its brittle Windows font-path handling.
"""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

from core.football import config
from core.football.events import EventCandidate
from utils.ffmpeg_tools import get_ffmpeg_executable

logger = logging.getLogger(__name__)

CLIPS_DIR = Path("outputs/football")
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".flv", ".wmv"}
_RENDER_TIMEOUT = int(os.getenv("FB_RENDER_TIMEOUT", "300"))

# Branded canvas background (dark slate) and band geometry.
BG_COLOR = os.getenv("FB_BG_COLOR", "0x0E1116")

# Human-readable banner label per event type.
EVENT_LABEL = {
    "goal": "GOAL",
    "save": "GREAT SAVE",
    "near_miss": "SO CLOSE",
    "card": "CARD",
    "foul": "FOUL",
    "skill": "SKILL",
    "celebration": "CELEBRATION",
    "other": "BIG MOMENT",
}


@dataclass
class FootballClip:
    """A rendered short plus the facts behind it (drives the metadata sidecar)."""

    path: str
    title: str
    event_type: str
    start: float
    end: float
    final_score: float = 0.0
    team: str | None = None
    player: str | None = None
    minute: str | None = None
    score_line: str | None = None
    captioned: bool = False
    aspect: str = "9:16"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["duration"] = round(self.duration, 2)
        return data


def _looks_like_video(path: str) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def _ass_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    centis = int(round(seconds * 100))
    hours, centis = divmod(centis, 360_000)
    minutes, centis = divmod(centis, 6_000)
    secs, centis = divmod(centis, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def _ass_escape(text: str) -> str:
    """Make text safe for an ASS Dialogue line."""
    return text.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ").strip()


def _banner_lines(candidate: EventCandidate) -> tuple[str, str]:
    """Return (headline, sub-line) for the banner.

    Headline is the hook title; the sub-line assembles only the facts we
    actually have (label, minute, score, team/player) — never fabricated.
    """
    headline = candidate.title.strip() or EVENT_LABEL.get(candidate.event_type, "BIG MOMENT")
    bits = [EVENT_LABEL.get(candidate.event_type, "")]
    if candidate.minute:
        bits.append(candidate.minute)
    if candidate.score_line:
        bits.append(candidate.score_line)
    who = candidate.player or candidate.team
    if who:
        bits.append(who)
    sub = "  •  ".join(b for b in bits if b)
    return headline, sub


def _ass_header() -> str:
    """ASS header with a top Banner style (opaque box) and a bottom Caption style.

    PlayRes is pinned to the true 1080x1920 output so font sizes/margins are in
    real pixels (otherwise ffmpeg assumes a 384x288 canvas and text is ~6x too
    big and mis-placed).
    """
    banner_font = os.getenv("FB_BANNER_FONT", "Arial")
    banner_size = os.getenv("FB_BANNER_FONTSIZE", "66")
    banner_sub_size = os.getenv("FB_BANNER_SUB_FONTSIZE", "48")
    banner_margin = os.getenv("FB_BANNER_MARGINV", "150")        # down from top
    caption_size = os.getenv("FB_CAPTION_FONTSIZE", "52")
    caption_margin = os.getenv("FB_CAPTION_MARGINV", "520")      # up from bottom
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
        # Banner: white text in an opaque dark box (BorderStyle 3), top-centre (8).
        f"Style: Banner,{banner_font},{banner_size},&H00FFFFFF,&H000000FF,"
        f"&H00000000,&HC8141810,1,0,0,0,100,100,0,0,3,2,0,8,40,40,{banner_margin},1\n"
        # BannerSub: smaller boxed line under the headline.
        f"Style: BannerSub,{banner_font},{banner_sub_size},&H00E6E6E6,&H000000FF,"
        f"&H00000000,&HC8141810,1,0,0,0,100,100,0,0,3,2,0,8,40,40,{int(banner_margin) + 96},1\n"
        # Caption: outlined white, bottom-centre (2), sitting just under the band.
        f"Style: Caption,{banner_font},{caption_size},&H00FFFFFF,&H000000FF,"
        f"&H00000000,&H64000000,1,0,0,0,100,100,0,0,1,3,1,2,60,60,{caption_margin},1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text\n"
    )


def _banner_events(candidate: EventCandidate, duration: float) -> list[str]:
    """One headline + optional sub-line spanning the whole clip."""
    headline, sub = _banner_lines(candidate)
    end = _ass_timestamp(duration)
    events = [f"Dialogue: 0,{_ass_timestamp(0)},{end},Banner,,0,0,0,,{_ass_escape(headline)}"]
    if sub:
        events.append(f"Dialogue: 0,{_ass_timestamp(0)},{end},BannerSub,,0,0,0,,{_ass_escape(sub)}")
    return events


def _caption_events(candidate: EventCandidate, clip_start: float, duration: float) -> list[str]:
    """Optional bottom commentary captions, grouped into short chunks."""
    words = [w for w in (candidate.words or []) if w.end > clip_start and w.start < clip_start + duration]
    events: list[str] = []
    chunk: list = []
    for word in words:
        chunk.append(word)
        if len(chunk) >= 5:
            events.append(_caption_line(chunk, clip_start, duration))
            chunk = []
    if chunk:
        events.append(_caption_line(chunk, clip_start, duration))
    return [e for e in events if e]


def _caption_line(chunk: list, clip_start: float, duration: float) -> str:
    start = max(0.0, chunk[0].start - clip_start)
    end = min(duration, chunk[-1].end - clip_start)
    if end <= start:
        return ""
    text = _ass_escape(" ".join(w.text.strip() for w in chunk))
    return f"Dialogue: 0,{_ass_timestamp(start)},{_ass_timestamp(end)},Caption,,0,0,0,,{text}"


def build_overlay_ass(candidate: EventCandidate, clip_start: float, duration: float) -> str:
    """Build the full ASS overlay (banner + optional captions) for one clip."""
    events: list[str] = []
    if config.BANNER:
        events += _banner_events(candidate, duration)
    if config.CAPTIONS:
        events += _caption_events(candidate, clip_start, duration)
    if not events:
        return ""
    return _ass_header() + "\n".join(events) + "\n"


def _filter_complex(ass_name: str | None) -> str:
    """Letterbox filtergraph: dark canvas + full-width centred match band."""
    graph = (
        f"color=c={BG_COLOR}:s=1080x1920:r=30[bg];"
        "[0:v]scale=1080:-2:flags=bicubic,setsar=1[vid];"
        "[bg][vid]overlay=(W-w)/2:(H-h)/2:shortest=1"
    )
    if ass_name:
        graph += f"[base];[base]subtitles={ass_name}[v]"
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


def _render_one(media_abs: str, candidate: EventCandidate, out_dir: Path, index: int) -> FootballClip:
    start, duration = candidate.start, max(0.1, candidate.duration)

    ass = build_overlay_ass(candidate, start, duration)
    ass_name = None
    if ass:
        ass_name = f"clip_{index:02d}.ass"
        (out_dir / ass_name).write_text(ass, encoding="utf-8")

    out_name = f"clip_{index:02d}.mp4"
    _run_ffmpeg(
        ["-ss", f"{start:.3f}", "-i", media_abs, "-t", f"{duration:.3f}",
         "-filter_complex", _filter_complex(ass_name),
         "-map", "[v]", "-map", "0:a?",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
         "-c:a", "aac", "-async", "1", "-movflags", "+faststart", out_name],
        cwd=str(out_dir),
    )
    return FootballClip(
        path=str((out_dir / out_name).resolve()),
        title=candidate.title or EVENT_LABEL.get(candidate.event_type, "Big moment"),
        event_type=candidate.event_type,
        start=candidate.start,
        end=candidate.end,
        final_score=candidate.final_score,
        team=candidate.team,
        player=candidate.player,
        minute=candidate.minute,
        score_line=candidate.score_line,
        captioned=config.CAPTIONS and bool(candidate.words),
    )


def render_clips(
    media_path: str,
    candidates: list[EventCandidate],
    out_dir: str | Path = CLIPS_DIR,
) -> list[FootballClip]:
    """Render each candidate into a branded 9:16 short; skip any that fail."""
    if not media_path or not candidates:
        return []
    if not _looks_like_video(media_path):
        logger.info("Football render needs a video source; got %s — skipping.", media_path)
        return []

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    media_abs = str(Path(media_path).resolve())

    clips: list[FootballClip] = []
    for i, candidate in enumerate(candidates):
        try:
            logger.info("Rendering football clip %d/%d: %s", i + 1, len(candidates), candidate.title)
            clips.append(_render_one(media_abs, candidate, out_dir, i))
        except Exception as exc:  # one bad clip must not sink the rest
            logger.info("  clip %d failed: %s", i, exc)
    return clips
