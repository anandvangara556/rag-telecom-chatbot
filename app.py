"""Streamlit chat UI for the NovaCell telecom care bot (FR-01..05a, FR-13a)."""
import uuid

import streamlit as st

import config
from chain import answer, source_label
from interaction_log import log_event

SAMPLE_QUESTIONS = [
    "Why is my mobile internet so slow?",
    "I was charged twice on my bill this month. What should I do?",
    "How do I activate roaming before travelling abroad?",
    "My phone says SIM not recognised. How do I fix it?",
    "My eSIM activation failed. What can I do?",
    "There is an echo on my calls. How can I fix it?",
    "I can't log in to the MyTelecom app.",
    "How long does number porting take?",
]

st.set_page_config(page_title="NovaCell Care Assistant", page_icon="📶", layout="centered")


@st.cache_resource(show_spinner="Loading knowledge base…")
def warm_up() -> bool:
    """Load the embedding model + collections once per server process."""
    from retriever import get_merged_retriever
    get_merged_retriever()
    return config.CHROMA_DIR.exists()


def new_session() -> None:
    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())


if "messages" not in st.session_state:
    new_session()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("📶 NovaCell Care")
    st.caption("Answers come only from NovaCell's FAQ, resolved support tickets and guides.")
    st.subheader("Try a sample question")
    pending = None
    for i, q in enumerate(SAMPLE_QUESTIONS):
        if st.button(q, key=f"sample_{i}", use_container_width=True):
            pending = q
    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        new_session()
        st.rerun()
    st.caption("Need a person? Call **611** or use the **MyTelecom app**.")

st.title("NovaCell Customer Care Assistant")

if not warm_up():
    st.error("Knowledge base not found. Run `python ingest_all.py` first.")
    st.stop()


def on_feedback(msg_id: str) -> None:
    value = st.session_state.get(f"fb_{msg_id}")
    if value is None:
        return
    log_event({"type": "feedback", "id": msg_id, "session_id": st.session_state.session_id,
               "rating": "up" if value == 1 else "down"})


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['label']}**")
            st.caption(s["text"][:400] + ("…" if len(s["text"]) > 400 else ""))


def render_feedback(msg_id: str) -> None:
    st.feedback("thumbs", key=f"fb_{msg_id}", on_change=on_feedback, args=(msg_id,))


# ---------------- History ----------------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            if m.get("sources"):
                render_sources(m["sources"])
            render_feedback(m["id"])

# ---------------- New turn ----------------
question = st.chat_input("Ask about data, billing, SIM, roaming, calls or your account…") or pending

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        msg_id = str(uuid.uuid4())
        try:
            with st.spinner("Searching knowledge base…"):
                stream, docs = answer(question)
            text = st.write_stream(stream)
        except Exception as e:
            st.error(f"Sorry, something went wrong: {e}")
            st.stop()
        sources = [{"label": source_label(d), "ref": d.metadata.get("ref"),
                    "text": d.page_content} for d in docs]
        render_sources(sources)
        render_feedback(msg_id)

    st.session_state.messages.append(
        {"role": "assistant", "content": text, "sources": sources, "id": msg_id})
    log_event({"type": "answer", "id": msg_id, "session_id": st.session_state.session_id,
               "channel": "web", "question": question, "answer": text,
               "sources": [s["ref"] for s in sources]})
