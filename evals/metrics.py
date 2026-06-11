"""Evaluation metrics, implemented on top of the LLM judge.

RAG triad (mirrors the Ragas/TruLens framing):
- **faithfulness** — is the answer supported by the retrieved context (no
  hallucination)?
- **answer_relevance** — does the answer actually address the question?
- **context_relevance** — was the retrieved context relevant to the question?

Clip rubric (our domain-specific "is this a good clip?" methodology):
- **hook_strength** — would the opening make someone stop scrolling?
- **completeness** — is it a self-contained thought, not a fragment?
- **standalone** — is it understandable without the surrounding video?
"""

from __future__ import annotations

from evals.judge import Judgement, judge


# --- RAG triad ------------------------------------------------------------

def faithfulness(answer: str, contexts: str) -> Judgement:
    return judge(
        "You evaluate FAITHFULNESS: how well an answer is grounded in the given "
        "context. 1.0 = every claim in the answer is supported by the context; "
        "0.0 = the answer is unsupported or contradicts the context. A correct "
        "refusal ('not found in the transcript') when the context lacks the "
        "answer is faithful (1.0).",
        {"Context": contexts, "Answer": answer},
    )


def answer_relevance(question: str, answer: str) -> Judgement:
    return judge(
        "You evaluate ANSWER RELEVANCE: how directly the answer addresses the "
        "question. 1.0 = fully on-point; 0.0 = off-topic or evasive. A justified "
        "'not found' for an unanswerable question is relevant (1.0).",
        {"Question": question, "Answer": answer},
    )


def context_relevance(question: str, contexts: str) -> Judgement:
    return judge(
        "You evaluate CONTEXT RELEVANCE: how relevant the retrieved context is to "
        "the question. 1.0 = the context contains what is needed to answer; "
        "0.0 = unrelated context.",
        {"Question": question, "Context": contexts},
    )


# --- Clip rubric ----------------------------------------------------------

def hook_strength(title: str, text: str) -> Judgement:
    return judge(
        "You rate HOOK STRENGTH for a short-form video clip: how strongly its "
        "opening would stop someone from scrolling. 1.0 = a compelling, "
        "curiosity- or emotion-driven hook; 0.0 = bland setup or filler.",
        {"Hook title": title, "Clip transcript": text},
    )


def completeness(text: str) -> Judgement:
    return judge(
        "You rate COMPLETENESS of a clip: whether it is a self-contained thought "
        "with a clear beginning and a resolved ending. 1.0 = complete idea; "
        "0.0 = starts or ends mid-sentence / feels cut off.",
        {"Clip transcript": text},
    )


def standalone(text: str) -> Judgement:
    return judge(
        "You rate STANDALONE clarity: whether the clip makes sense on its own "
        "without the rest of the video. 1.0 = fully understandable alone; "
        "0.0 = needs missing context to make sense.",
        {"Clip transcript": text},
    )
