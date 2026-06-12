import os
import time

import streamlit as st
from dotenv import load_dotenv

from utils.runtime import configure_logging, enable_utf8_output

enable_utf8_output()
configure_logging()
load_dotenv()

from core.pipeline import run_pipeline
from core.rag_engine import ask_question
from core.transcript import format_timestamp
from utils.media_links import youtube_url_at


st.set_page_config(
    page_title="AI Video Assistant",
    page_icon=":movie_camera:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --surface-2: #1a1a25;
    --border: #2a2a3a;
    --accent: #7c3aed;
    --accent-2: #06b6d4;
    --text: #e8e8f0;
    --muted: #9090b8;
    --success: #10b981;
    --danger: #ef4444;
}
.stApp { background: var(--bg); color: var(--text); }
[data-testid="stSidebar"] {
    background: var(--surface);
    border-right: 1px solid var(--border);
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    line-height: 1.1;
    margin: 0 0 0.25rem;
    background: linear-gradient(135deg, #ffffff, #9f67ff, var(--accent-2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-sub {
    color: var(--muted);
    letter-spacing: 0.12em;
    text-transform: uppercase;
    font-size: 0.78rem;
}
.metric-card {
    border: 1px solid var(--border);
    border-radius: 10px;
    background: var(--surface);
    padding: 1rem;
    min-height: 100%;
}
.stage-row {
    display: flex;
    gap: 0.65rem;
    align-items: center;
    border: 1px solid var(--border);
    border-radius: 8px;
    background: var(--surface-2);
    padding: 0.55rem 0.75rem;
    margin-bottom: 0.45rem;
    font-size: 0.82rem;
}
.stage-dot {
    width: 9px;
    height: 9px;
    border-radius: 999px;
    background: var(--border);
    flex: 0 0 auto;
}
.stage-active { background: var(--accent-2); }
.stage-done { background: var(--success); }
.stage-failed { background: var(--danger); }
</style>
""",
    unsafe_allow_html=True,
)


PIPELINE_STAGES = [
    ("audio", "Audio processing"),
    ("transcript", "Transcription"),
    ("diarize", "Speaker diarization"),
    ("title", "Title generation"),
    ("summary", "Summarization"),
    ("extract", "Information extraction"),
    ("chapters", "Chapter detection"),
    ("moments", "Moment detection"),
    ("critique", "Clip critic"),
    ("render", "Clip rendering"),
    ("rag", "RAG engine"),
]


def init_state() -> None:
    defaults = {
        "result": None,
        "chat_history": [],
        "pipeline_done": False,
        "pipeline_steps": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def stage_class(stage: str) -> str:
    state = st.session_state.pipeline_steps.get(stage, "pending")
    if state == "active":
        return "stage-active"
    if state == "done":
        return "stage-done"
    if state == "failed":
        return "stage-failed"
    return ""


def render_stage(stage: str, label: str) -> None:
    st.markdown(
        f"""
        <div class="stage-row">
            <span class="stage-dot {stage_class(stage)}"></span>
            <span>{label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_text_card(title: str, body: str) -> None:
    with st.container(border=True):
        st.subheader(title)
        st.markdown(body or "Unavailable")


def _timestamp_label(start, end) -> str:
    if start is None:
        return ""
    if end is not None:
        return f"{format_timestamp(start)}–{format_timestamp(end)}"
    return format_timestamp(start)


def render_source(src: dict, source_url: str) -> None:
    """Render a single cited transcript chunk with its timestamp/speaker/link."""
    start = src.get("start_time")
    stamp = _timestamp_label(start, src.get("end_time"))
    header = f"{stamp} · chunk {src.get('chunk_index')}" if stamp else f"chunk {src.get('chunk_index')}"
    with st.expander(f"Source · {header}"):
        link = youtube_url_at(source_url, start)
        if link:
            st.markdown(f"[▶ Jump to {format_timestamp(start)}]({link})")
        speakers = src.get("speakers")
        if speakers:
            st.caption(f"Speaker(s): {speakers}")
        st.write(src.get("preview", ""))


def render_transcript(transcript, source_url: str) -> None:
    """Show the transcript as timestamped lines (clickable on YouTube), with a
    plain-text fallback when no segment timestamps are available."""
    segments = getattr(transcript, "segments", None)
    if not segments:
        st.text_area("Transcript", transcript, height=320, label_visibility="collapsed")
        return
    lines = []
    for seg in segments:
        link = youtube_url_at(source_url, seg.start)
        stamp = f"[`{format_timestamp(seg.start)}`]({link})" if link else f"`{format_timestamp(seg.start)}`"
        speaker = f"**{seg.speaker}:** " if getattr(seg, "speaker", None) else ""
        lines.append(f"{stamp} {speaker}{seg.text}")
    with st.container(height=320):
        st.markdown("\n\n".join(lines))


def render_moment(moment, source_url: str) -> None:
    """Render one clip-worthy moment as a card with a jump link."""
    start = getattr(moment, "start", None)
    with st.container(border=True):
        st.markdown(f"**{moment.title}**")
        meta = []
        stamp = _timestamp_label(start, getattr(moment, "end", None))
        if stamp:
            meta.append(stamp)
        if getattr(moment, "speaker", None):
            meta.append(moment.speaker)
        if getattr(moment, "score", None) is not None:
            meta.append(f"score {moment.score:.2f}")
        if meta:
            st.caption(" · ".join(meta))
        link = youtube_url_at(source_url, start)
        if link:
            st.markdown(f"[▶ Jump to {format_timestamp(start)}]({link})")
        breakdown = getattr(moment, "critic_breakdown", None)
        if breakdown:
            parts = " · ".join(f"{k} {v}" for k, v in breakdown.items())
            st.caption(f"Critic {int(getattr(moment, 'critic_score', 0))}/40  ({parts})")
        if getattr(moment, "reason", ""):
            st.write(moment.reason)


def render_clip_file(clip) -> None:
    """Show a rendered clip: preview, metadata, and a download button."""
    with st.container(border=True):
        st.markdown(f"**{clip.title}**")
        meta = [_timestamp_label(clip.start, clip.end)]
        if getattr(clip, "speaker", None):
            meta.append(clip.speaker)
        meta.append(getattr(clip, "aspect", ""))
        if getattr(clip, "captioned", False):
            meta.append("captions")
        st.caption(" · ".join(m for m in meta if m))
        try:
            st.video(clip.path)
        except Exception:
            st.warning("Preview unavailable for this clip.")
        try:
            with open(clip.path, "rb") as fh:
                st.download_button(
                    "Download",
                    fh.read(),
                    file_name=os.path.basename(clip.path),
                    key=f"dl_{clip.path}",
                    use_container_width=True,
                )
        except OSError:
            pass


def render_chapter(chapter, source_url: str) -> None:
    """Render one chapter as a clickable timestamped line."""
    start = getattr(chapter, "start", None)
    link = youtube_url_at(source_url, start)
    stamp = f"[{format_timestamp(start)}]({link})" if link else f"`{format_timestamp(start)}`"
    summary = f" — {chapter.summary}" if getattr(chapter, "summary", "") else ""
    st.markdown(f"{stamp} **{chapter.title}**{summary}")


init_state()

with st.sidebar:
    st.markdown('<div class="hero-title" style="font-size:1.7rem">AI Video</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Meeting Intelligence</div>', unsafe_allow_html=True)
    st.divider()

    source = st.text_input(
        "YouTube URL or file path",
        placeholder="https://youtube.com/watch?v=... or C:\\path\\file.mp4",
    )
    language = st.selectbox("Language", ["english", "hinglish"], index=0)
    run_btn = st.button("Analyse", use_container_width=True)

    if st.session_state.pipeline_steps:
        st.divider()
        st.caption("Pipeline status")
        for stage, label in PIPELINE_STAGES:
            render_stage(stage, label)

st.markdown('<div class="hero-title">AI Video Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Transcribe, summarize, extract, and chat with meeting videos</div>',
    unsafe_allow_html=True,
)
st.divider()

if run_btn:
    st.session_state.pipeline_done = False
    st.session_state.result = None
    st.session_state.chat_history = []
    st.session_state.pipeline_steps = {}

    progress_placeholder = st.empty()

    def update_step(stage: str, state: str) -> None:
        st.session_state.pipeline_steps[stage] = state

    try:
        progress_placeholder.info("Pipeline running. This can take a while for long videos.")
        st.session_state.result = run_pipeline(source, language, callback=update_step)
        st.session_state.pipeline_done = True

        if st.session_state.result.get("errors"):
            progress_placeholder.warning("Analysis completed with warnings.")
        else:
            progress_placeholder.success("Analysis complete.")
        time.sleep(0.5)
        progress_placeholder.empty()
        st.rerun()
    except Exception as exc:
        for stage, state in list(st.session_state.pipeline_steps.items()):
            if state == "active":
                st.session_state.pipeline_steps[stage] = "failed"
        progress_placeholder.error(f"Pipeline failed: {exc}")

result = st.session_state.result

if not result:
    st.info("Enter a YouTube URL or local media path in the sidebar to start.")
    st.stop()

if result.get("errors"):
    with st.expander("Pipeline warnings", expanded=True):
        for stage, error in result["errors"].items():
            st.warning(f"{stage}: {error}")

st.header(result["title"])
st.caption(f"Session: `{result.get('session_id', 'n/a')}`  ·  Source: {result.get('source', 'n/a')}")

summary_col, transcript_col = st.columns([3, 2], gap="large")
with summary_col:
    render_text_card("Summary", result["summary"])
with transcript_col:
    with st.expander("Full transcript", expanded=False):
        render_transcript(result["transcript"], result.get("source", ""))

action_col, decision_col, question_col = st.columns(3, gap="medium")
with action_col:
    render_text_card("Action Items", result["action_items"])
with decision_col:
    render_text_card("Key Decisions", result["key_decisions"])
with question_col:
    render_text_card("Open Questions", result["open_questions"])

source_url = result.get("source", "")

moments = result.get("moments") or []
if moments:
    st.divider()
    st.subheader("Key Moments")
    st.caption("Ranked, clip-worthy moments — click to jump to the source.")
    for moment in moments:
        render_moment(moment, source_url)

clips = result.get("clips") or []
if clips:
    st.divider()
    st.subheader("Generated Clips")
    st.caption("Vertical, captioned clips rendered from the top moments — preview or download.")
    cols = st.columns(len(clips))
    for col, clip in zip(cols, clips):
        with col:
            render_clip_file(clip)

chapters = result.get("chapters") or []
if chapters:
    with st.expander("Chapters", expanded=False):
        for chapter in chapters:
            render_chapter(chapter, source_url)

st.divider()
st.subheader("Chat with your meeting")

rag_chain = result.get("rag_chain")
if rag_chain is None:
    st.warning("RAG chat is unavailable because the retrieval engine could not be built.")
else:
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            for src in message.get("sources", []) or []:
                render_source(src, result.get("source", ""))

    user_question = st.chat_input("Ask anything about the meeting transcript")
    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.write(user_question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = ask_question(rag_chain, user_question)
            answer = response["answer"]
            sources = response.get("sources", [])
            st.write(answer)
            for src in sources:
                render_source(src, result.get("source", ""))
        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )

    if st.session_state.chat_history and st.button("Clear chat"):
        st.session_state.chat_history = []
        st.rerun()
