"""Shared embedding model + Chroma helpers used by ingestion and retrieval."""
from functools import lru_cache

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

import config


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    # Runs locally on CPU; no external embedding API (NFR-02).
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache(maxsize=1)
def get_client() -> chromadb.PersistentClient:
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def get_store(collection: str) -> Chroma:
    return Chroma(
        client=get_client(),
        collection_name=collection,
        embedding_function=get_embeddings(),
        collection_metadata={"hnsw:space": "cosine"},
    )


def rebuild_collection(collection: str, docs: list[Document], ids: list[str]) -> int:
    """Drop and recreate a collection so re-runs are idempotent (FR-17)."""
    client = get_client()
    if collection in [c if isinstance(c, str) else c.name for c in client.list_collections()]:
        client.delete_collection(collection)
    store = get_store(collection)
    if docs:
        store.add_documents(docs, ids=ids)
    return len(docs)
