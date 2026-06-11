"""Stage-2 critic: score and filter candidate clip moments.

`detect_moments` is Stage 1 (candidate extraction). This is Stage 2 — a separate
"strict editor" prompt that scores each candidate 1-10 on four uncompromisable
criteria and rejects anything below a cumulative threshold. Keeping selection
two-staged (a generative proposer + an independent critic) produces sharper,
more consistent picks than asking one prompt to both find and judge.

The four criteria deliberately mirror the offline clip rubric in ``evals/`` so
"good clip" means the same thing at selection time and at evaluation time.
"""

from __future__ import annotations

import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel, Field

from core.moments import MomentCandidate
from utils.retrying import invoke_chain

# Reject candidates scoring below this out of 40 (4 criteria x 10).
CRITIC_THRESHOLD = float(os.getenv("CLIP_CRITIC_THRESHOLD", "28"))


def get_critic_llm() -> ChatMistralAI:
    return ChatMistralAI(
        model=os.getenv("CLIP_CRITIC_MODEL", "mistral-small-latest"),
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.0,  # consistent scoring
    )


class _CriticOut(BaseModel):
    hook: int = Field(description="1-10: does the FIRST line grab attention (curiosity gap, bold claim, sharp question)?")
    completeness: int = Field(description="1-10: is it a single self-contained idea, understandable alone?")
    payoff: int = Field(description="1-10: is there a clear punchline, resolution, or compelling ending?")
    standalone: int = Field(description="1-10: does it make sense without the rest of the video?")
    notes: str = Field(default="", description="one-line justification")


_CRITIC_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict short-form video editor scoring a candidate clip. "
            "Rate it 1-10 (10 = excellent) on four criteria, independently and "
            "without leniency:\n"
            "- hook: does the FIRST line stop the scroll?\n"
            "- completeness: is it one self-contained idea?\n"
            "- payoff: is there a clear punchline/resolution/cliffhanger?\n"
            "- standalone: does it make sense on its own?\n"
            "Be harsh: bland setups and context-dependent clips should score low.",
        ),
        ("human", "Hook title: {title}\n\nClip transcript:\n{text}"),
    ]
)


def score_moment(moment: MomentCandidate) -> None:
    """Score one candidate and record the result on it (in place)."""
    chain = _CRITIC_PROMPT | get_critic_llm().with_structured_output(_CriticOut)
    out: _CriticOut = invoke_chain(chain, {"title": moment.title, "text": moment.text})

    breakdown = {
        "hook": int(out.hook),
        "completeness": int(out.completeness),
        "payoff": int(out.payoff),
        "standalone": int(out.standalone),
    }
    moment.critic_breakdown = breakdown
    moment.critic_score = float(sum(breakdown.values()))
    moment.critic_notes = out.notes.strip()


def critique_moments(
    moments: list[MomentCandidate],
    threshold: float = CRITIC_THRESHOLD,
    keep_min: int = 1,
) -> list[MomentCandidate]:
    """Score all candidates, drop those below ``threshold``, and rank the rest.

    Always keeps at least ``keep_min`` (the best by critic score) so a strict
    threshold never yields zero clips.
    """
    for moment in moments:
        score_moment(moment)

    ranked = sorted(moments, key=lambda m: m.critic_score, reverse=True)
    survivors = [m for m in ranked if m.critic_score >= threshold]
    return survivors or ranked[:keep_min]
