"""Question routing for the chat: local retrieval vs. whole-transcript answers.

Naive top-k retrieval only sees a few similar chunks, so it cannot answer
*global* questions ("what's the main theme?", "give me 10 teachings", "list all
the questions asked") whose answer is spread across the whole recording.

This module provides:
- :func:`classify_scope` — a cheap LLM router that labels a question ``global``
  or ``local``.
- :func:`answer_global` — a map-reduce answerer that reads the entire transcript
  (enriched with the already-computed summary/chapters/moments) and synthesises
  an answer, so aggregation/synthesis questions actually work.

Local questions are left to the existing reranked retrieval path in
``core.rag_engine``.
"""

from __future__ import annotations

import os
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from utils.retrying import invoke_chain

_MAP_CHUNK_CHARS = 3000
_MAP_CHUNK_OVERLAP = 200


def get_llm(temperature: float = 0.3) -> ChatMistralAI:
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=temperature,
    )


class _Scope(BaseModel):
    scope: Literal["global", "local"] = Field(
        description=(
            "'global' if answering needs the WHOLE transcript (themes, summary, "
            "overall lessons/teachings, listing all of something, comparisons "
            "across the video). 'local' if it can be answered from a specific "
            "part (a particular fact, what was said about one topic)."
        )
    )


def classify_scope(question: str) -> str:
    """Return ``"global"`` or ``"local"`` for ``question`` (defaults to local)."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Classify whether answering the user's question about a video "
                "requires the WHOLE transcript ('global') or only a specific part "
                "('local').",
            ),
            ("human", "{question}"),
        ]
    )
    chain = prompt | get_llm(0.0).with_structured_output(_Scope)
    try:
        return invoke_chain(chain, {"question": question}).scope
    except Exception:
        # On any classifier failure, fall back to the safe, cheap local path.
        return "local"


def _format_overview(summary: str, chapters, moments) -> str:
    """Compact overview from already-computed artifacts to ground the answer."""
    parts: list[str] = []
    if summary:
        parts.append(f"Summary:\n{summary}")
    if chapters:
        lines = [f"- {getattr(c, 'title', '')}: {getattr(c, 'summary', '')}".rstrip(": ") for c in chapters]
        parts.append("Chapters:\n" + "\n".join(lines))
    if moments:
        lines = [f"- {getattr(m, 'title', '')}" for m in moments]
        parts.append("Notable moments:\n" + "\n".join(lines))
    return "\n\n".join(parts) if parts else "(none)"


def answer_global(
    question: str,
    transcript_text: str,
    summary: str = "",
    chapters=None,
    moments=None,
) -> str:
    """Answer a whole-transcript question via map-reduce over the transcript."""
    if not (transcript_text or "").strip():
        return "I could not find a transcript to answer from."

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=_MAP_CHUNK_CHARS, chunk_overlap=_MAP_CHUNK_OVERLAP
    )
    chunks = splitter.split_text(transcript_text)

    map_chain = (
        ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "From this part of a video transcript, extract every point, "
                    "quote, lesson, or detail relevant to answering the user's "
                    "question. Be specific. If nothing here is relevant, reply "
                    "exactly 'NONE'.\n\nQuestion: {question}",
                ),
                ("human", "Transcript part:\n{text}"),
            ]
        )
        | get_llm(0.2)
        | StrOutputParser()
    )

    notes: list[str] = []
    for chunk in chunks:
        note = invoke_chain(map_chain, {"question": question, "text": chunk}).strip()
        if note and note.upper() != "NONE":
            notes.append(note)

    if not notes:
        return "I could not find this information in the video transcript."

    reduce_chain = (
        ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You answer a question about an entire video using notes "
                    "gathered from across its transcript plus a short overview. "
                    "Synthesise a clear, well-organised answer grounded in the "
                    "material — do not invent things not supported by the notes. "
                    "If the user asks for a specific number of items (e.g. '10 "
                    "teachings'), give that many distinct items when the content "
                    "supports it.\n\nQuestion: {question}\n\nOverview:\n{overview}",
                ),
                ("human", "Gathered notes:\n{notes}"),
            ]
        )
        | get_llm(0.3)
        | StrOutputParser()
    )

    overview = _format_overview(summary, chapters, moments)
    return invoke_chain(reduce_chain, {"question": question, "overview": overview, "notes": "\n\n".join(notes)})
