"""Merged retriever: queries every registered collection in parallel (FR-06/07/08).

To add a knowledge source (NFR-06): write an ingest_*.py that fills a new Chroma
collection, then register it in COLLECTIONS below.
"""
from langchain_core.documents import Document
from langchain_core.runnables import RunnableParallel

import config
from store import get_store

# prompt label -> chroma collection name
COLLECTIONS: dict[str, str] = {
    "FAQ": config.COLLECTION_FAQ,
    "TICKETS": config.COLLECTION_TICKETS,
    "GUIDES": config.COLLECTION_GUIDES,
}

_merged = None


def get_merged_retriever() -> RunnableParallel:
    global _merged
    if _merged is None:
        _merged = RunnableParallel({
            label: get_store(name).as_retriever(search_kwargs={"k": config.TOP_K})
            for label, name in COLLECTIONS.items()
        })
    return _merged


def retrieve(question: str) -> dict[str, list[Document]]:
    """Return {label: [top-k docs]} for every collection, fetched in parallel."""
    return get_merged_retriever().invoke(question)


def format_context(results: dict[str, list[Document]]) -> str:
    """Source-labelled context block for the prompt (FR-08)."""
    sections = []
    for label, docs in results.items():
        if not docs:
            continue
        body = "\n\n".join(f"[{d.metadata.get('ref', '?')}]\n{d.page_content}" for d in docs)
        sections.append(f"=== {label} ===\n{body}")
    return "\n\n".join(sections) if sections else "(no documents retrieved)"


def flatten(results: dict[str, list[Document]]) -> list[Document]:
    return [d for docs in results.values() for d in docs]
