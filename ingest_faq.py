"""FR-14: load data/faq.csv into the `faq` collection (1 row = 1 document)."""
import pandas as pd
from langchain_core.documents import Document

import config
from store import rebuild_collection


def load_docs() -> tuple[list[Document], list[str]]:
    df = pd.read_csv(config.FAQ_CSV).fillna("")
    docs, ids = [], []
    for row in df.itertuples(index=False):
        ref = f"FAQ-{int(row.id):03d}"
        docs.append(Document(
            page_content=f"Q: {row.question}\nA: {row.answer}",
            metadata={"source": "FAQ", "ref": ref, "category": row.category,
                      "title": row.question},
        ))
        ids.append(ref)
    return docs, ids


def main() -> None:
    docs, ids = load_docs()
    n = rebuild_collection(config.COLLECTION_FAQ, docs, ids)
    print(f"[faq] ingested {n} documents")


if __name__ == "__main__":
    main()
