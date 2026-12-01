"""LCEL generation chain: prompt | Qwen on Groq | StrOutputParser (FR-10..13)."""
import re
from collections.abc import Iterator

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from conversation import to_messages
from llm import get_llm
from retriever import flatten, format_context, retrieve

FALLBACK = ("I'm sorry, I don't have enough information in my knowledge base to answer "
            "that. Please call 611 or use the MyTelecom app to reach our support team.")

SYSTEM_PROMPT = """You are NovaCell's telecom customer care assistant. You help \
subscribers with Tier-1 questions about mobile connectivity, data, billing, SIM/eSIM, \
roaming, voice calls, devices and account management.

STRICT RULES:
1. Answer ONLY using the information in the CONTEXT below. Never use outside or prior \
knowledge, and never invent prices, fees, policies, timelines, URLs or phone numbers.
2. If the CONTEXT does not contain enough information to answer, reply exactly with:
"{fallback}"
3. You cannot see the customer's account. If they ask about their own balance, bill \
amount, usage or plan details, explain how to check it themselves if the CONTEXT says \
how; otherwise use the reply in rule 2.
4. Be concise and friendly. Use numbered steps for troubleshooting.
5. Cite the reference IDs you relied on in square brackets, e.g. [FAQ-002] or [TK-001].
6. Earlier messages in the conversation are there ONLY to work out what the customer is referring to (e.g. "that", "it"). Facts in your answer must still come from CONTEXT.

CONTEXT:
{context}"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

def get_chain():
    return PROMPT.partial(fallback=FALLBACK) | get_llm(streaming=True) | StrOutputParser()


_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def _strip_think(tokens: Iterator[str]) -> Iterator[str]:
    """Defensive: drop any <think>...</think> preamble if the model emits one."""
    buf, passthrough = "", False
    for tok in tokens:
        if passthrough:
            yield tok
            continue
        buf += tok
        stripped = buf.lstrip()
        if not stripped:
            continue
        if stripped.startswith("<think>"):
            if "</think>" in buf:  # end of reasoning block: emit the remainder
                passthrough = True
                rest = _THINK.sub("", buf, count=1)
                if rest:
                    yield rest
        elif not "<think>".startswith(stripped):  # definitely not a think tag
            passthrough = True
            yield buf
    if not passthrough and buf:
        yield _THINK.sub("", buf)


def answer(question: str, history: list[dict] | None = None):
    """Retrieve context, then return (token_stream, source_documents).

    Retrieval uses the current question only (agent PRD FR-49); history is passed to
    the LLM purely to resolve references (FR-46/47).
    """
    results = retrieve(question)
    docs = flatten(results)
    stream = get_chain().stream({"context": format_context(results), "question": question,
                                 "history": to_messages(history or [])})
    return _strip_think(stream), docs


def source_label(doc) -> str:
    m = doc.metadata
    return f"{m.get('source', '?')} · {m.get('ref', '?')} — {m.get('title', '')}"
