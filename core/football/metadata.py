"""Generate upload-ready metadata for each rendered short.

The user uploads manually, so every clip ships with a ``<clip>.meta.json``
sidecar containing a punchy YouTube title, a short description, and hashtags —
generated from the *facts the pipeline actually established* (event type, team/
player/minute/score, match title). Nothing is invented: if the score was never
said, it never appears.

The LLM only writes the copy; the structured facts come from the
:class:`~core.football.renderer.FootballClip`. A deterministic fallback keeps the
sidecar useful even if the LLM call fails.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel, Field

from core.football.renderer import EVENT_LABEL, FootballClip
from utils.retrying import invoke_chain

logger = logging.getLogger(__name__)


def get_llm() -> ChatMistralAI:
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.6,  # a little flair for titles
    )


class _MetaOut(BaseModel):
    youtube_title: str = Field(description="punchy YouTube Shorts title, <= 80 chars")
    description: str = Field(description="1-2 sentence description; no fabricated facts")
    hashtags: list[str] = Field(description="5-10 relevant hashtags WITHOUT the # symbol")


_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You write viral-but-honest metadata for a football highlights "
            "YouTube Shorts channel. Use ONLY the facts provided — never invent a "
            "score, player, or competition. Make the title punchy and specific "
            "(an emoji is fine, don't overdo it), keep it under 80 characters. "
            "Write a 1-2 sentence description. Give 5-10 relevant hashtags "
            "WITHOUT the # symbol (lowercase, no spaces).",
        ),
        (
            "human",
            "Match: {match}\nEvent: {event}\nHook: {hook}\nTeam: {team}\n"
            "Player: {player}\nMinute: {minute}\nScore: {score}",
        ),
    ]
)


def _clean_hashtags(tags: list[str]) -> list[str]:
    """Normalise to bare, lowercase, space-free tags; de-duplicate, keep order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for tag in tags:
        tag = tag.strip().lstrip("#").replace(" ", "").lower()
        if tag and tag not in seen:
            seen.add(tag)
            cleaned.append(tag)
    return cleaned


def _fallback_meta(clip: FootballClip, match_title: str) -> _MetaOut:
    """Deterministic metadata from the known facts, if the LLM is unavailable."""
    label = EVENT_LABEL.get(clip.event_type, "Big moment").title()
    who = clip.player or clip.team
    title = clip.title or label
    if who:
        title = f"{title} — {who}"
    tags = _clean_hashtags(
        ["football", "soccer", "shorts", "highlights", clip.event_type, clip.team or "", clip.player or ""]
    )
    desc = f"{label} from {match_title}." if match_title else f"{label}."
    return _MetaOut(youtube_title=title[:80], description=desc, hashtags=tags)


def build_sidecar(clip: FootballClip, meta: _MetaOut) -> dict:
    """Combine the clip facts and generated copy into the sidecar payload."""
    return {
        **clip.to_dict(),
        "youtube": {
            "title": meta.youtube_title.strip()[:100],
            "description": meta.description.strip(),
            "hashtags": _clean_hashtags(meta.hashtags),
        },
    }


def _generate(clip: FootballClip, match_title: str) -> _MetaOut:
    chain = _PROMPT | get_llm().with_structured_output(_MetaOut)
    try:
        return invoke_chain(
            chain,
            {
                "match": match_title or "Unknown match",
                "event": EVENT_LABEL.get(clip.event_type, clip.event_type),
                "hook": clip.title or "",
                "team": clip.team or "unknown",
                "player": clip.player or "unknown",
                "minute": clip.minute or "unknown",
                "score": clip.score_line or "unknown",
            },
        )
    except Exception as exc:
        logger.info("Metadata LLM failed for %s: %s — using fallback.", clip.path, exc)
        return _fallback_meta(clip, match_title)


def write_metadata(clips: list[FootballClip], match_title: str = "") -> list[dict]:
    """Generate and write a ``<clip>.meta.json`` next to each clip; return payloads."""
    sidecars: list[dict] = []
    for clip in clips:
        meta = _generate(clip, match_title)
        payload = build_sidecar(clip, meta)
        sidecar_path = Path(clip.path).with_suffix(".meta.json")
        try:
            sidecar_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            logger.info("Could not write sidecar %s: %s", sidecar_path, exc)
        sidecars.append(payload)
    logger.info("Wrote metadata sidecars for %d clip(s).", len(sidecars))
    return sidecars
