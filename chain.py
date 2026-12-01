"""LCEL generation chain: prompt | Qwen on Groq | StrOutputParser (FR-10..13)."""
import os
import re
from collections.abc import Iterator

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

import config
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

CONTEXT:
{context}"""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])

_chain = None
_chain_key = None


def get_chain():
    """Build (or rebuild) the chain; re-reads .env so key changes need no restart."""
    global _chain, _chain_key
    load_dotenv(config.ROOT / ".env", override=True)
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    if key.startswith("xai-"):
        raise RuntimeError("GROQ_API_KEY in .env is an xAI (Grok) key. This app needs a Groq key "
                           "(starts with gsk_) from console.groq.com.")
    if _chain is None or key != _chain_key:
        llm = ChatGroq(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            reasoning_effort=config.LLM_REASONING_EFFORT,
            streaming=True,
            api_key=key,
        )
        _chain = PROMPT.partial(fallback=FALLBACK) | llm | StrOutputParser()
        _chain_key = key
    return _chain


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


def answer(question: str):
    """Retrieve context, then return (token_stream, source_documents)."""
    results = retrieve(question)
    docs = flatten(results)
    stream = get_chain().stream({"context": format_context(results), "question": question})
    return _strip_think(stream), docs


def source_label(doc) -> str:
    m = doc.metadata
    return f"{m.get('source', '?')} · {m.get('ref', '?')} — {m.get('title', '')}"
