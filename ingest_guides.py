"""FR-16: chunk data/telecom_guide.pdf (600 chars, 100 overlap) into `guides`."""
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from store import rebuild_collection


def load_docs() -> tuple[list[Document], list[str]]:
    pages = PyPDFLoader(str(config.GUIDE_PDF)).load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(pages)
    docs, ids = [], []
    for i, chunk in enumerate(chunks, start=1):
        ref = f"GUIDE-{i:03d}"
        page = int(chunk.metadata.get("page", 0)) + 1
        docs.append(Document(
            page_content=chunk.page_content,
            metadata={"source": "GUIDE", "ref": ref, "page": page,
                      "title": f"{config.GUIDE_PDF.name} p.{page}"},
        ))
        ids.append(ref)
    return docs, ids


def main() -> None:
    docs, ids = load_docs()
    n = rebuild_collection(config.COLLECTION_GUIDES, docs, ids)
    print(f"[guides] ingested {n} chunks")


if __name__ == "__main__":
    main()
