"""Single place that builds the Groq chat model, shared by RAG, intent and refund agent."""
import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_groq import ChatGroq

import config


def _api_key() -> str:
    # Re-read .env each call so a changed key needs no restart.
    load_dotenv(config.ROOT / ".env", override=True)
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    if key.startswith("xai-"):
        raise RuntimeError("GROQ_API_KEY in .env is an xAI (Grok) key. This app needs a Groq key "
                           "(starts with gsk_) from console.groq.com.")
    return key


@lru_cache(maxsize=8)
def _build(key: str, streaming: bool) -> ChatGroq:
    return ChatGroq(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        reasoning_effort=config.LLM_REASONING_EFFORT,
        streaming=streaming,
        api_key=key,
    )


def get_llm(streaming: bool = False) -> ChatGroq:
    return _build(_api_key(), streaming)
