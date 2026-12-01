"""FR-15: load resolved tickets from data/tickets.db (1 ticket = 1 document)."""
import sqlite3

from langchain_core.documents import Document

import config
from store import rebuild_collection


def load_docs() -> tuple[list[Document], list[str]]:
    with sqlite3.connect(config.TICKETS_DB) as conn:
        rows = conn.execute(
            "SELECT ticket_id, category, issue_type, description, resolution "
            "FROM tickets WHERE status = 'resolved' ORDER BY id"
        ).fetchall()
    docs, ids = [], []
    for ticket_id, category, issue_type, description, resolution in rows:
        docs.append(Document(
            page_content=(f"Issue: {issue_type}\nCategory: {category}\n"
                          f"Problem: {description}\nResolution: {resolution}"),
            metadata={"source": "TICKET", "ref": ticket_id, "category": category,
                      "title": issue_type},
        ))
        ids.append(ticket_id)
    return docs, ids


def main() -> None:
    docs, ids = load_docs()
    n = rebuild_collection(config.COLLECTION_TICKETS, docs, ids)
    print(f"[tickets] ingested {n} resolved tickets")


if __name__ == "__main__":
    main()
