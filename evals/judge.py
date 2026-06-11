"""LLM-as-judge primitive used by all evaluation metrics.

A single deterministic (temperature 0) call asks a Mistral model to return a
0.0-1.0 score plus a short reasoning, against a metric-specific rubric. Building
this ourselves (rather than pulling in Ragas/TruLens) keeps the metric logic
explicit and dependency-free, and reuses the project's existing Mistral access.
Ragas/TruLens are the natural productionization path once the methodology is
settled.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel, Field

from utils.retrying import invoke_chain


@dataclass
class Judgement:
    score: float
    reasoning: str


class _JudgeOut(BaseModel):
    score: float = Field(description="quality score from 0.0 (worst) to 1.0 (best)")
    reasoning: str = Field(description="one or two sentences justifying the score")


def get_judge_llm() -> ChatMistralAI:
    # temperature 0 for repeatable scoring
    return ChatMistralAI(
        model=os.getenv("EVAL_JUDGE_MODEL", "mistral-small-latest"),
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.0,
    )


def judge(rubric: str, variables: dict) -> Judgement:
    """Score a sample against ``rubric``.

    ``rubric`` is the system instruction describing what 0.0 and 1.0 mean;
    ``variables`` are interpolated into a human message as ``key: value`` blocks.
    """
    human = "\n\n".join(f"{key}:\n{value}" for key, value in variables.items())
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", rubric + "\n\nReturn a score from 0.0 to 1.0 and brief reasoning."),
            ("human", human),
        ]
    )
    chain = prompt | get_judge_llm().with_structured_output(_JudgeOut)
    try:
        out: _JudgeOut = invoke_chain(chain, {})
    except Exception as exc:  # a judge failure shouldn't crash the whole run
        return Judgement(score=float("nan"), reasoning=f"judge error: {exc}")
    return Judgement(score=max(0.0, min(1.0, out.score)), reasoning=out.reasoning.strip())
