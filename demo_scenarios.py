"""Run the agent PRD's demonstration scenarios end to end against the live LLM.

Usage:  .venv\\Scripts\\python.exe demo_scenarios.py
Needs GROQ_API_KEY in .env and an ingested chroma_store/.
"""
import sys

import config
from assistant import Assistant

UID = config.DEMO_USER_ID


def run(bot: Assistant, message: str, action: str | None = None) -> str:
    turn = bot.respond(message, action=action)
    text = "".join(turn.stream) if turn.stream else turn.text
    bot.remember(message, text)
    print(f"\nUser: {message}")
    print("  " + "\n  ".join(turn.trace))
    print("Bot: " + text.replace("\n", "\n     "))
    return text


def recharge(bot: Assistant, rid: str) -> dict:
    return next(r for r in bot.tools.accounts[UID]["recharges"] if r["recharge_id"] == rid)


def main() -> int:
    failures = []

    def check(name: str, ok: bool) -> None:
        print(f"  -> {'PASS' if ok else 'FAIL'}: {name}")
        if not ok:
            failures.append(name)

    print("=== Scenario 1: successful refund (₹499) ===")
    bot = Assistant()
    run(bot, "I want a refund of ₹499.")
    check("asks for confirmation, nothing refunded yet",
          bot.refund.status == "awaiting_confirmation"
          and recharge(bot, "rch_457")["refund_status"] == "not_refunded")
    text = run(bot, "Yes, proceed")
    check("refund processed with reference",
          recharge(bot, "rch_457")["refund_status"] == "refunded" and "ref_" in text)

    print("\n=== Scenario 4: already refunded (same session) ===")
    run(bot, "I want a refund of ₹499.")
    check("rejected as already refunded", bot.refund.status == "refund_rejected")
    check("other recharge still refundable",
          bot.tools.validate_refund(UID, 999)["eligible"])

    print("\n=== Scenario 2: amount exceeds recharge ===")
    bot = Assistant()
    text = run(bot, "Give me a refund of ₹2,000.")
    check("rejected, exceeds recharge", bot.refund.status == "refund_rejected" and "exceeds" in text)

    print("\n=== Scenario 3: recharge too old ===")
    bot = Assistant()
    for r in bot.tools.accounts[UID]["recharges"]:
        r["recharge_age_days"] = 15
    text = run(bot, "I want a refund of ₹499.")
    check("rejected, outside 7-day window", bot.refund.status == "refund_rejected" and "7-day" in text)

    print("\n=== Scenario 5: existing RAG query ===")
    bot = Assistant()
    turn = bot.respond("Why is my mobile internet slow?")
    text = "".join(turn.stream)
    print("  " + "\n  ".join(turn.trace) + "\nBot: " + text[:300].replace("\n", "\n     "))
    check("routed to RAG with sources", turn.route == "requirement_inquiry" and len(turn.sources) == 9)

    print("\n=== Scenario 6: above approval limit (₹999) ===")
    bot = Assistant()
    text = run(bot, "I want a refund of ₹999.")
    check("submitted to Support, not processed",
          bot.refund.status == "refund_submitted_for_review"
          and recharge(bot, "rch_456")["refund_status"] == "not_refunded"
          and "Support Team" in text)

    print("\n=== Scenario 7: follow-up question uses history ===")
    bot = Assistant()
    run(bot, "How do I activate international roaming?")
    turn = bot.respond("Should I do that before I travel?")
    text = "".join(turn.stream)
    print("  " + "\n  ".join(turn.trace) + "\nBot: " + text.replace("\n", "\n     "))
    check("follow-up routed to RAG", turn.route == "requirement_inquiry")

    print("\n=== Extra: missing amount, then choose ===")
    bot = Assistant()
    text = run(bot, "I want a refund.")
    check("asks which amount", bot.refund.status == "awaiting_amount" and "₹999 and ₹499" in text)
    run(bot, "The ₹499 one")
    check("moves to confirmation for ₹499", bot.refund.status == "awaiting_confirmation")
    run(bot, "hmm, not sure")
    check("ambiguous reply does not refund",
          recharge(bot, "rch_457")["refund_status"] == "not_refunded")
    run(bot, "Cancel")
    check("cancel leaves recharge untouched",
          bot.refund.status == "refund_cancelled"
          and recharge(bot, "rch_457")["refund_status"] == "not_refunded")

    print("\n=== Extra: question about cancelling is an inquiry (FR-05a) ===")
    bot = Assistant()
    turn = bot.respond("How do I cancel a recharge?")
    "".join(turn.stream)
    print("  " + "\n  ".join(turn.trace))
    check("classified as requirement_inquiry", turn.route == "requirement_inquiry")

    print(f"\n{'ALL PASSED' if not failures else 'FAILED: ' + ', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
