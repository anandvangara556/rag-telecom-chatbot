"""Orchestrator: intent detection, then the existing RAG pipeline or the Refund Agent.

One Assistant per chat session holds the conversation history (agent PRD FR-45..48),
the refund workflow state and the session's simulated account data.
"""
from collections.abc import Iterator
from dataclasses import dataclass, field

import config
from agent_trace import Trace
from chain import answer
from intent import REFUND_REQUEST, REQUIREMENT_INQUIRY, classify_intent
from refund_agent import (AWAITING_CONFIRMATION, RefundAgent, RefundState, amounts_in,
                          classify_reply)
from refund_data import fresh_accounts
from refund_tools import RefundTools


@dataclass
class Turn:
    route: str                       # requirement_inquiry | refund_request
    text: str | None = None          # refund replies are complete text
    stream: Iterator[str] | None = None  # RAG replies stream token by token
    sources: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    confirmation: dict | None = None  # set when the UI should show Confirm / Cancel


class Assistant:
    def __init__(self):
        self.history: list[dict] = []
        self.refund = RefundState()
        self.tools = RefundTools(fresh_accounts())
        self.agent = RefundAgent(self.tools, config.DEMO_USER_ID)

    # ---------------- session controls ----------------
    def clear(self) -> None:
        """Clear conversation: history and any pending refund (FR-48, UI requirements)."""
        self.history.clear()
        self.refund.reset()

    def reset_account(self) -> None:
        """Restore the demo account (e.g. to re-run the scenarios)."""
        self.tools.accounts = fresh_accounts()
        self.refund.reset()

    def remember(self, user_text: str, reply: str) -> None:
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": reply})

    # ---------------- routing ----------------
    def respond(self, message: str, action: str | None = None) -> Turn:
        """Handle one user message (or a Confirm/Cancel button press via `action`)."""
        trace = Trace()
        history = list(self.history)  # previous messages only (FR-46)
        state = self.refund

        def refund_turn(text: str) -> Turn:
            pending = state.validation if state.status == AWAITING_CONFIRMATION else None
            return Turn(route=REFUND_REQUEST, text=text, trace=trace, confirmation=pending)

        if action in ("confirm", "cancel"):
            trace.step("Intent", f"{REFUND_REQUEST} ({action} button)")
            fn = self.agent.confirm if action == "confirm" else self.agent.cancel
            return refund_turn(fn(state, trace))

        if state.pending:
            reply = classify_reply(message)
            if state.status == AWAITING_CONFIRMATION and reply in ("confirm", "reject"):
                trace.step("Intent", f"{REFUND_REQUEST} (reply to confirmation)")
                fn = self.agent.confirm if reply == "confirm" else self.agent.cancel
                return refund_turn(fn(state, trace))
            if state.status != AWAITING_CONFIRMATION:  # awaiting an amount
                if reply == "reject":
                    trace.step("Intent", f"{REFUND_REQUEST} (declined)")
                    return refund_turn(self.agent.cancel(state, trace))
                if reply == "confirm" and state.offered_amount:
                    trace.step("Intent", f"{REFUND_REQUEST} (accepted offered amount)")
                    return refund_turn(self.agent.accept_offer(state, trace))
            if amounts_in(message):
                trace.step("Intent", f"{REFUND_REQUEST} (amount given for pending refund)")
                return refund_turn(self.agent.handle(message, history, state, trace))

        intent, method = classify_intent(message, history)
        trace.step("Intent", intent + ("" if method == "llm" else f" ({method})"))

        if intent == REFUND_REQUEST:
            if state.status == AWAITING_CONFIRMATION:  # FR-36e: ambiguous -> ask again
                return refund_turn(self.agent.ask_again(state, trace))
            return refund_turn(self.agent.handle(message, history, state, trace))

        # requirement_inquiry: existing RAG pipeline, unchanged retrieval (FR-02, FR-49)
        stream, docs = answer(message, history)
        trace.step("RAG", f"retrieved {len(docs)} documents")
        if state.pending:
            trace.step("State", f"{state.status} kept while answering a support question")
        return Turn(route=REQUIREMENT_INQUIRY, stream=stream, sources=docs, trace=trace)
