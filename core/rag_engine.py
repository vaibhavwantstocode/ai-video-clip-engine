import logging
import os

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

from core.qa_router import answer_global, classify_scope
from core.reranker import rerank
from core.vector_store import build_vector_store, get_retriever, load_vector_store
from utils.retrying import invoke_chain


logger = logging.getLogger(__name__)

RETRIEVE_TOP_N = 15
RERANK_TOP_K = 5


def get_llm():
    return ChatMistralAI(
        model="mistral-small-latest",
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=0.3,
    )


def _format_docs_with_refs(docs: list[Document]) -> str:
    parts = []
    for doc in docs:
        chunk_index = doc.metadata.get("chunk_index", "?")
        parts.append(f"[chunk {chunk_index}]\n{doc.page_content}")
    return "\n\n".join(parts)


def _build_answer_chain():
    llm = get_llm()
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an expert meeting assistant. Answer the user's question
based ONLY on the meeting transcript context provided below.

Each transcript excerpt is labelled with its chunk number, like "[chunk 3]".
When you use information from an excerpt, cite it inline as (chunk 3).

If the answer is not found in the context, say:
"I could not find this information in the meeting transcript."

Always be concise and precise. If quoting someone, mention it clearly.

Context from meeting transcript:
{context}""",
            ),
            ("human", "{question}"),
        ]
    )
    return prompt | llm | StrOutputParser()


def _text_from_vector_store(vector_store) -> str:
    """Reconstruct the full transcript text from stored chunks (in order)."""
    try:
        data = vector_store.get()
        docs = data.get("documents") or []
        metas = data.get("metadatas") or []
        ordered = sorted(zip(docs, metas), key=lambda pair: (pair[1] or {}).get("chunk_index", 0))
        return " ".join(text for text, _ in ordered if text)
    except Exception:
        return ""


def _build_chain(vector_store):
    retriever = get_retriever(vector_store, k=RETRIEVE_TOP_N)
    answer_chain = _build_answer_chain()
    return {"answer": answer_chain, "retriever": retriever, "vector_store": vector_store}


def build_rag_chain(
    transcript: str,
    session_id: str,
    source: str = "",
    summary: str = "",
    chapters=None,
    moments=None,
):
    vector_store = build_vector_store(transcript, session_id=session_id, source=source)
    chain = _build_chain(vector_store)
    # Stash whole-transcript context so the chat can answer global questions.
    chain["transcript_text"] = str(transcript)
    chain["summary"] = summary or ""
    chain["chapters"] = chapters or []
    chain["moments"] = moments or []
    return chain


def load_rag_chain(session_id: str):
    vector_store = load_vector_store(session_id)
    chain = _build_chain(vector_store)
    chain["transcript_text"] = _text_from_vector_store(vector_store)
    chain["summary"] = ""
    chain["chapters"] = []
    chain["moments"] = []
    return chain


def ask_question(rag_chain, question: str) -> dict:
    if rag_chain is None:
        return {
            "answer": "RAG chat is unavailable because the retrieval engine could not be built.",
            "sources": [],
        }

    logger.info(f"Question: {question}")

    # Route whole-transcript questions (themes, summaries, "list all ...",
    # "give me 10 teachings") to a map-reduce answer over the full transcript;
    # localized questions use precise reranked retrieval below.
    if classify_scope(question) == "global":
        answer = answer_global(
            question,
            rag_chain.get("transcript_text", ""),
            rag_chain.get("summary", ""),
            rag_chain.get("chapters"),
            rag_chain.get("moments"),
        )
        logger.info(f"Answer (global): {answer}")
        return {"answer": answer, "sources": []}

    candidates = rag_chain["retriever"].invoke(question)
    reranked = rerank(question, candidates, top_k=RERANK_TOP_K)

    context = _format_docs_with_refs(reranked)
    answer = invoke_chain(rag_chain["answer"], {"context": context, "question": question})
    logger.info(f"Answer: {answer}")

    return {
        "answer": answer,
        "sources": [
            {
                "chunk_index": doc.metadata.get("chunk_index"),
                "session_id": doc.metadata.get("session_id"),
                "source": doc.metadata.get("source"),
                "start_time": doc.metadata.get("start_time"),
                "end_time": doc.metadata.get("end_time"),
                "speakers": doc.metadata.get("speakers", ""),
                "preview": doc.page_content,
            }
            for doc in reranked
        ],
    }
