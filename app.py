"""Streamlit chat UI: existing RAG chat + intent routing + Refund Agent (agent PRD section 11)."""
import uuid

import streamlit as st

import config
from assistant import Assistant
from chain import source_label
from interaction_log import log_event
from refund_agent import rupees

SAMPLE_QUESTIONS = [
    "Why is my mobile internet so slow?",
    "I was charged twice on my bill this month. What should I do?",
    "How do I activate international roaming?",
    "My phone says SIM not recognised. How do I fix it?",
    "There is an echo on my calls. How can I fix it?",
]
REFUND_QUESTIONS = [
    "I want a refund of ₹499.",
    "I want a refund of ₹999.",
    "I want a refund.",
    "Give me a refund of ₹2,000.",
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
    if "assistant" in st.session_state:
        st.session_state.assistant.clear()  # history + pending refund (FR-48)
    else:
        st.session_state.assistant = Assistant()


if "messages" not in st.session_state:
    new_session()
bot: Assistant = st.session_state.assistant

# ---------------- Sidebar ----------------
pending = None
with st.sidebar:
    st.header("📶 NovaCell Care")
    st.caption("Support answers come only from NovaCell's FAQ, resolved tickets and guides.")
    st.subheader("Support questions")
    for i, q in enumerate(SAMPLE_QUESTIONS):
        if st.button(q, key=f"sample_{i}", width="stretch"):
            pending = q
    st.subheader("Refund requests")
    for i, q in enumerate(REFUND_QUESTIONS):
        if st.button(q, key=f"refund_{i}", width="stretch"):
            pending = q
    st.divider()
    if st.button("🗑️ Clear conversation", width="stretch"):
        new_session()
        st.rerun()

    with st.expander("Demo account (simulated)"):
        user = bot.tools.accounts[config.DEMO_USER_ID]
        st.caption(f"Signed in as **{user['name']}** · {user['plan']} plan · `{config.DEMO_USER_ID}`")
        st.dataframe(
            [{"recharge": r["recharge_id"], "amount": rupees(r["recharge_amount"]),
              "age (days)": r["recharge_age_days"], "status": r["recharge_status"],
              "refund": r["refund_status"]} for r in user["recharges"]],
            hide_index=True, width="stretch")
        if user["support_requests"]:
            st.caption("Submitted to Support: " + ", ".join(
                f"{q['request_id']} ({rupees(q['amount'])})" for q in user["support_requests"]))
        if st.button("Make recharges 15 days old", width="stretch",
                     help="Demo scenario 3: outside the 7-day refund window"):
            for r in user["recharges"]:
                r["recharge_age_days"] = 15
            st.rerun()
        if st.button("Reset demo account", width="stretch"):
            bot.reset_account()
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


def on_action(action: str) -> None:
    st.session_state.button_action = action


def render_extras(m: dict, is_last: bool) -> None:
    if m.get("sources"):
        with st.expander(f"Sources ({len(m['sources'])})"):
            for s in m["sources"]:
                st.markdown(f"**{s['label']}**")
                st.caption(s["text"][:400] + ("…" if len(s["text"]) > 400 else ""))
    if m.get("trace"):
        with st.expander("Agent steps"):
            st.code("\n".join(m["trace"]), language=None)
    # Confirmation step for an eligible refund <= ₹499, only while it is still pending.
    if is_last and m.get("confirmation") and bot.refund.validation == m["confirmation"]:
        c1, c2 = st.columns(2)
        c1.button("✅ Confirm Refund", key=f"ok_{m['id']}", type="primary",
                  width="stretch", on_click=on_action, args=("confirm",))
        c2.button("Cancel", key=f"no_{m['id']}", width="stretch",
                  on_click=on_action, args=("cancel",))
    st.feedback("thumbs", key=f"fb_{m['id']}", on_change=on_feedback, args=(m["id"],))


# Read this run's input first, so stale Confirm/Cancel buttons aren't redrawn under history.
action = st.session_state.pop("button_action", None)
typed = st.chat_input("Ask a support question or request a refund…")
question = {"confirm": "Yes, proceed", "cancel": "Cancel"}.get(action) or typed or pending

# ---------------- History ----------------
for idx, m in enumerate(st.session_state.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_extras(m, idx == len(st.session_state.messages) - 1 and not question)

# ---------------- New turn ----------------

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        msg = {"role": "assistant", "id": str(uuid.uuid4())}
        try:
            with st.spinner("Working on it…"):
                turn = bot.respond(question, action=action)
            text = st.write_stream(turn.stream) if turn.stream else turn.text
            if not turn.stream:
                st.markdown(text)
        except Exception as e:
            st.error(f"Sorry, something went wrong: {e}")
            st.stop()
        bot.remember(question, text)
        msg.update(content=text, route=turn.route, trace=list(turn.trace),
                   confirmation=turn.confirmation,
                   sources=[{"label": source_label(d), "ref": d.metadata.get("ref"),
                             "text": d.page_content} for d in turn.sources])
        st.session_state.messages.append(msg)
        render_extras(msg, True)

    log_event({"type": "answer", "id": msg["id"], "session_id": st.session_state.session_id,
               "channel": "web", "route": turn.route, "question": question, "answer": text,
               "sources": [s["ref"] for s in msg["sources"]], "trace": msg["trace"]})
