"""CLI REPL for the telecom care bot (FR-18/19). Type `quit` to exit."""
import sys
import uuid

from chain import answer, source_label
from interaction_log import log_event


def main() -> None:
    print("NovaCell Customer Care (CLI). Type 'quit' to exit.\n")
    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() == "quit":
            break
        try:
            stream, docs = answer(q)
            print("Bot: ", end="", flush=True)
            parts = []
            for tok in stream:
                parts.append(tok)
                print(tok, end="", flush=True)
            print("\n\nSources:")
            for d in docs:
                print(f"  - {source_label(d)}")
            print()
            log_event({"type": "answer", "id": str(uuid.uuid4()), "channel": "cli",
                       "question": q, "answer": "".join(parts),
                       "sources": [d.metadata.get("ref") for d in docs]})
        except Exception as e:  # keep the REPL alive on transient API errors
            print(f"\n[error] {e}\n", file=sys.stderr)
    print("Goodbye!")


if __name__ == "__main__":
    main()
