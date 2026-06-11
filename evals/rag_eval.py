"""Evaluate the real chat/RAG path against a question set.

Builds a retrieval chain from a transcript, runs each question through the same
``ask_question`` the app uses (so routing, retrieval, reranking, and global
map-reduce are all exercised), then scores the RAG triad. For global answers
(no per-chunk sources) the full transcript is used as the grounding context.
"""

from __future__ import annotations

import uuid

from core.rag_engine import ask_question, build_rag_chain
from core.vector_store import delete_session_store
from evals.metrics import answer_relevance, context_relevance, faithfulness


def run_rag_eval(transcript_text: str, questions: list[dict]) -> list[dict]:
    session_id = "eval_" + uuid.uuid4().hex[:8]
    chain = build_rag_chain(transcript_text, session_id=session_id, source="eval")

    rows: list[dict] = []
    try:
        for item in questions:
            question = item["question"]
            response = ask_question(chain, question)
            answer = response.get("answer", "")
            previews = [s.get("preview", "") for s in response.get("sources", [])]
            contexts = "\n\n".join(p for p in previews if p) or transcript_text

            rows.append(
                {
                    "question": question,
                    "type": item.get("type", ""),
                    "answer": answer,
                    "faithfulness": faithfulness(answer, contexts).score,
                    "answer_relevance": answer_relevance(question, answer).score,
                    "context_relevance": context_relevance(question, contexts).score,
                }
            )
    finally:
        delete_session_store(session_id)
    return rows
