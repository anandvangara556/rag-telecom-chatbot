"""Session conversation history helpers (agent PRD FR-45..50)."""
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

import config


def recent(history: list[dict], exchanges: int = config.HISTORY_EXCHANGES) -> list[dict]:
    """Last N user/assistant exchanges (FR-50)."""
    return history[-2 * exchanges:] if exchanges > 0 else []


def to_messages(history: list[dict]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for m in recent(history):
        cls = HumanMessage if m["role"] == "user" else AIMessage
        out.append(cls(content=m["content"]))
    return out
