"""CLI REPL for the telecom care bot (FR-18/19). Type `quit` to exit, `clear` to reset."""
import sys
import uuid

from assistant import Assistant
from chain import source_label
from interaction_log import log_event


def main() -> None:
    print("NovaCell Customer Care (CLI). Type 'quit' to exit, 'clear' to start over.\n")
    bot = Assistant()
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
        if q.lower() == "clear":
            bot.clear()
            print("(conversation cleared)\n")
            continue
        try:
            turn = bot.respond(q)
            print("Bot: ", end="", flush=True)
            if turn.stream:
                parts = []
                for tok in turn.stream:
                    parts.append(tok)
                    print(tok, end="", flush=True)
                text = "".join(parts)
            else:
                text = turn.text
                print(text, end="")
            print()
            if turn.sources:
                print("\nSources:")
                for d in turn.sources:
                    print(f"  - {source_label(d)}")
            print("\nSteps:\n  " + "\n  ".join(turn.trace) + "\n")
            bot.remember(q, text)
            log_event({"type": "answer", "id": str(uuid.uuid4()), "channel": "cli",
                       "route": turn.route, "question": q, "answer": text,
                       "sources": [d.metadata.get("ref") for d in turn.sources],
                       "trace": list(turn.trace)})
        except Exception as e:  # keep the REPL alive on transient API errors
            print(f"\n[error] {e}\n", file=sys.stderr)
    print("Goodbye!")


if __name__ == "__main__":
    main()
