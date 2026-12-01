"""Run every ingest script. Safe to re-run (idempotent)."""
import ingest_faq
import ingest_guides
import ingest_tickets

if __name__ == "__main__":
    ingest_faq.main()
    ingest_tickets.main()
    ingest_guides.main()
    print("Done. Vector store at chroma_store/")
