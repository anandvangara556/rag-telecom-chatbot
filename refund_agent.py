"""Refund Agent: a single tool-using agent with a deterministic workflow around it.

The LLM's job is narrow: look up the account and work out which amount the customer
asked for, by calling get_user_account / validate_refund. Everything that decides
money movement - eligibility, the ₹499 approval limit, confirmation, execution,
Support Team submission - is application code below (agent PRD FR-29/30, FR-36a, GR-01..10).
Customer-facing replies are templates, so the agent can never claim a Support Team
outcome or a refund that didn't happen (FR-40a, GR-09).
"""
import json
import re
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel, Field

import config
from agent_trace import Trace
from conversation import to_messages
from llm import get_llm
from refund_tools import RefundTools, rupees  # noqa: F401 (rupees used by app.py too)

# ---- Workflow states (agent PRD section 10) ----
REQUESTED = "refund_requested"
VALIDATED = "refund_validated"
AWAITING_CONFIRMATION = "awaiting_confirmation"
AWAITING_AMOUNT = "awaiting_amount"
CONFIRMED = "refund_confirmed"
PROCESSED = "refund_processed"
REJECTED = "refund_rejected"
CANCELLED = "refund_cancelled"
SUBMITTED = "refund_submitted_for_review"
PENDING_STATES = {AWAITING_CONFIRMATION, AWAITING_AMOUNT}


@dataclass
class RefundState:
    status: str | None = None
    validation: dict | None = None      # the validated refund awaiting confirmation
    offered_amount: float | None = None  # single eligible amount offered when none was given
    candidates: list = field(default_factory=list)   # amounts offered to choose from
    episode_texts: list = field(default_factory=list)  # user messages in this refund episode

    @property
    def pending(self) -> bool:
        return self.status in PENDING_STATES

    def reset(self) -> None:
        self.__init__()


# ---- Deterministic text helpers ----
_AMOUNT = re.compile(
    r"(?<![\w.])(?P<pre>₹|rs\.?\s?|inr\s?)?(?P<num>\d[\d,]*)(?P<dec>\.\d+)?"
    r"(?:\s?(?P<suf>rupees?|rs\b|inr\b))?(?![A-Za-z\d])",
    re.I,
)
_BARE_AMOUNT = re.compile(r"\s*(₹|rs\.?|inr)?\s*[\d,]+(\.\d+)?\s*(rupees?|rs|inr)?\s*[.!]?\s*", re.I)


def amounts_in(text: str, currency_only: bool = False) -> list[float]:
    """Numbers in the text that could be rupee amounts (skips things like '4G' or 'rch_457')."""
    out = []
    for m in _AMOUNT.finditer(text or ""):
        if currency_only and not (m.group("pre") or m.group("suf")):
            continue
        digits = m.group("num").replace(",", "")
        if not digits:
            continue
        value = float(digits + (m.group("dec") or ""))
        out.append(int(value) if value.is_integer() else value)
    return out


_YES = {"yes", "yeah", "yep", "yup", "confirm", "confirmed", "proceed", "sure"}
_NO = {"no", "nope", "nah", "cancel", "dont", "don't", "stop", "not", "never", "abort",
       "decline", "reject"}
_FILLER = {"please", "with", "the", "it", "this", "that", "refund", "ok", "okay", "i", "want",
           "to", "and", "thanks", "thank", "you", "request", "my", "is", "fine", "a", "go",
           "ahead", "do", "changed", "mind", "need", "anymore", "keep"}


def classify_reply(text: str) -> str:
    """'confirm', 'reject' or 'unclear'. Deliberately strict: only explicit answers count (FR-36c/e)."""
    if re.search(r"\d", text or ""):
        return "unclear"
    norm = re.sub(r"\bgo ahead\b|\bdo it\b", "proceed", (text or "").lower())
    words = re.findall(r"[a-z']+", norm)
    if not words:
        return "unclear"
    yes, no = any(w in _YES for w in words), any(w in _NO for w in words)
    vocab_ok = all(w in _YES | _NO | _FILLER for w in words)
    if yes and not no and vocab_ok:
        return "confirm"
    if no and not yes and vocab_ok:
        return "reject"
    return "unclear"


# ---- Tool schemas shown to the LLM (process_refund / submit_to_support never are) ----
class get_user_account(BaseModel):
    """Retrieve the signed-in customer's account, plan and recent recharges."""


class validate_refund(BaseModel):
    """Check a refund amount (in rupees) against the refund rules for the signed-in customer."""
    amount: float = Field(description="Refund amount in rupees exactly as the customer stated it.")


AGENT_SYSTEM = """You are NovaCell's Refund Agent. The customer is already signed in; \
never ask for a user ID.

Tools:
- get_user_account(): the customer's account and recent recharges.
- validate_refund(amount): checks a refund amount in rupees against the refund rules.

Steps:
1. Always call get_user_account first.
2. If the customer has stated a refund amount - in their latest message, or earlier in \
this refund conversation when answering which amount they want - call validate_refund \
with exactly that amount. If they pick one of the recharges another way (e.g. "the bigger \
one"), use that recharge's amount from the account.
3. If no amount has been stated, do NOT call validate_refund. Never guess an amount.

You cannot approve, execute or reject refunds; the application does that after your \
tool calls. When you are done calling tools, reply with one short line."""


class RefundAgent:
    def __init__(self, tools: RefundTools, user_id: str = config.DEMO_USER_ID):
        self.tools = tools
        self.user_id = user_id  # from "session context", never asked from the user (FR-16/17)

    # ---------------- entry points ----------------
    def handle(self, message: str, history: list[dict], state: RefundState, trace: Trace) -> str:
        """A refund message: a new request, or an answer while we wait for an amount."""
        if not state.pending:
            state.reset()
            self._set(state, REQUESTED, trace)
        state.episode_texts.append(message)

        account, validation = self._run_tool_agent(message, history, state, trace)
        if account is None:
            account = self._get_account(trace)  # GR-01: never skip the account lookup
        if validation is None:
            amount = self._rule_based_amount(message)
            if amount is not None:
                validation = self._validate(amount, trace)
        if validation is None:
            return self._missing_amount(account, state, trace)
        return self._decide(validation, account, state, trace)

    def accept_offer(self, state: RefundState, trace: Trace) -> str:
        """Customer said yes to the single amount we offered (FR-42)."""
        trace.step("User", f"accepted offered amount {rupees(state.offered_amount)}")
        account = self._get_account(trace)
        return self._decide(self._validate(state.offered_amount, trace), account, state, trace)

    def confirm(self, state: RefundState, trace: Trace) -> str:
        if state.status != AWAITING_CONFIRMATION or not state.validation:
            trace.step("Guard", "confirmation received but no validated refund is pending")
            return "There's no refund waiting for confirmation right now."
        trace.step("User", "confirmed")
        self._set(state, CONFIRMED, trace)
        amount = state.validation["requested_amount"]
        trace.step("Agent", f"process_refund(amount={amount})")
        result = self.tools.process_refund(self.user_id, amount)
        if result["success"]:
            trace.step("Refund", f"success refund_id={result['refund_id']}")
            self._finish(state, PROCESSED, trace)
            return (f"Done - your refund of **{rupees(amount)}** has been processed.\n\n"
                    f"Refund reference: **{result['refund_id']}**\n\n"
                    "_Simulated refund for this demo: no real payment was made._")
        trace.step("Refund", f"failed: {result['reason']}")
        self._finish(state, REJECTED, trace)
        return f"I couldn't complete this refund. {result['reason']}"

    def cancel(self, state: RefundState, trace: Trace) -> str:
        if not state.pending:
            return "There's no refund in progress to cancel."
        trace.step("User", "cancelled")
        self._finish(state, CANCELLED, trace)
        return "Okay, I've cancelled that request. No refund was made."

    def ask_again(self, state: RefundState, trace: Trace) -> str:
        trace.step("User", "unclear confirmation; asking again")
        amount = rupees(state.validation["requested_amount"])
        return (f"I need a clear answer before I refund anything. Reply **Yes, proceed** to "
                f"refund {amount}, or **Cancel** to stop.")

    # ---------------- LLM tool calling ----------------
    def _run_tool_agent(self, message, history, state, trace):
        """Let the LLM call the two read-only tools. Returns (account, validation)."""
        account, validation = None, None
        # FR-44: the LLM may only use an amount the customer actually said (or one we offered).
        allowed = set(amounts_in(" ".join(state.episode_texts))) | set(state.candidates)
        try:
            llm = get_llm().bind_tools([get_user_account, validate_refund])
            msgs = [SystemMessage(AGENT_SYSTEM), *to_messages(history), HumanMessage(message)]
            for _ in range(4):
                ai = llm.invoke(msgs)
                msgs.append(ai)
                if not ai.tool_calls:
                    break
                for call in ai.tool_calls:
                    if call["name"] == "get_user_account":
                        account = self._get_account(trace)
                        result = account
                    elif call["name"] == "validate_refund":
                        amount = call["args"].get("amount")
                        if amount is None or float(amount) not in {float(a) for a in allowed}:
                            trace.step("Guard", f"ignored validate_refund(amount={amount}): "
                                                "amount not stated by the customer")
                            result = {"error": "That amount was not stated by the customer. "
                                               "Do not guess; stop calling tools."}
                        else:
                            validation = self._validate(amount, trace)
                            result = validation
                    else:
                        result = {"error": f"unknown tool {call['name']}"}
                    msgs.append(ToolMessage(json.dumps(result, ensure_ascii=False),
                                            tool_call_id=call["id"]))
        except Exception as e:  # keep the workflow usable if the LLM call fails
            trace.step("Agent", f"LLM tool calling unavailable ({type(e).__name__}); "
                                "using rule-based amount extraction")
        return account, validation

    # ---------------- deterministic workflow ----------------
    def _get_account(self, trace: Trace) -> dict:
        trace.step("Agent", "get_user_account")
        return self.tools.get_user_account(self.user_id)

    def _validate(self, amount, trace: Trace) -> dict:
        trace.step("Agent", f"validate_refund(amount={amount})")
        v = self.tools.validate_refund(self.user_id, amount)
        trace.step("Validation", f"eligible={v['eligible']}" +
                   ("" if v["eligible"] else f" reason={v['reason']}"))
        return v

    @staticmethod
    def _rule_based_amount(message: str):
        """Fallback when the LLM gave no amount: only clear rupee amounts or a bare number."""
        found = set(amounts_in(message, currency_only=True))
        if not found and _BARE_AMOUNT.fullmatch(message or ""):
            found = set(amounts_in(message))
        return found.pop() if len(found) == 1 else None

    def _decide(self, v: dict, account: dict, state: RefundState, trace: Trace) -> str:
        self._set(state, VALIDATED, trace)
        amount = v["requested_amount"]
        if not v["eligible"]:
            self._finish(state, REJECTED, trace)
            return (f"I'm sorry, I can't process a refund of {rupees(amount)}. {v['reason']}\n\n"
                    f"{self._recharge_summary(account)}")

        if amount <= config.REFUND_APPROVAL_LIMIT:  # FR-36/36a: limit enforced here, in code
            state.validation = v
            state.offered_amount, state.candidates = None, []
            self._set(state, AWAITING_CONFIRMATION, trace)
            trace.step("Agent", "awaiting_user_confirmation")
            rec = self._recharge(account, v["recharge_id"])
            note = ""
            if amount < v["recharge_amount"]:
                note = (f"\n\nNote: this closes the whole {rupees(v['recharge_amount'])} recharge, "
                        "so nothing more can be refunded from it later.")
            return (f"**Refund eligible: {rupees(amount)}**\n\n"
                    f"This applies to your {rupees(v['recharge_amount'])} recharge from "
                    f"{self._days(rec)} ({v['recharge_id']}).{note}\n\n"
                    "Do you want to proceed with this refund? "
                    "Reply **Yes, proceed** or **Cancel**.")

        # FR-37..40: above the limit -> Support Team review; process_refund is never called.
        trace.step("Agent", f"amount above ₹{config.REFUND_APPROVAL_LIMIT} approval limit; "
                            f"submit_to_support(amount={amount})")
        result = self.tools.submit_to_support(self.user_id, amount)
        if not result["submitted"]:
            self._finish(state, REJECTED, trace)
            return f"I couldn't submit this refund request. {result['reason']}"
        trace.step("Support", f"submitted request_id={result['request_id']}")
        self._finish(state, SUBMITTED, trace)
        if result["already_submitted"]:
            return (f"A refund request for this recharge was already submitted to our Support "
                    f"Team (reference **{result['request_id']}**). They will review the request "
                    "and process it or take the necessary action.")
        return (f"Your refund request of **{rupees(amount)}** has been submitted to our Support "
                f"Team (reference **{result['request_id']}**). They will review the request and "
                "process it or take the necessary action.")

    def _missing_amount(self, account: dict, state: RefundState, trace: Trace) -> str:
        """FR-41..44: no amount given - work from the account, never invent one."""
        trace.step("Agent", "no refund amount given; checking recent recharges")
        recs = account["recharges"]
        eligible = [r["recharge_amount"] for r in recs
                    if self.tools.validate_refund(self.user_id, r["recharge_amount"])["eligible"]]
        eligible = sorted(set(eligible), reverse=True)

        if not eligible:
            self._finish(state, REJECTED, trace)
            if not recs:
                return "I couldn't find any recharges on your account to refund."
            return ("I couldn't find a recent recharge that's eligible for a refund.\n\n"
                    f"{self._recharge_summary(account)}")

        if len(eligible) == 1:
            amount = eligible[0]
            if amount <= config.REFUND_APPROVAL_LIMIT:
                intro = f"I can see one eligible recent recharge of {rupees(amount)}.\n\n"
                return intro + self._decide(self._validate(amount, trace), account, state, trace)
            state.offered_amount, state.candidates = amount, [amount]
            self._set(state, AWAITING_AMOUNT, trace)
            return (f"I can see one eligible recent recharge of {rupees(amount)}. Would you like "
                    f"to request a refund of {rupees(amount)}? Refunds above "
                    f"₹{config.REFUND_APPROVAL_LIMIT} are reviewed by our Support Team.")

        state.offered_amount, state.candidates = None, eligible
        self._set(state, AWAITING_AMOUNT, trace)
        listed = " and ".join(rupees(a) for a in eligible)
        return (f"I can see more than one recent recharge - {listed}.\n\n"
                "Which amount would you like refunded?")

    # ---------------- small helpers ----------------
    @staticmethod
    def _set(state: RefundState, status: str, trace: Trace) -> None:
        state.status = status
        trace.step("State", status)

    def _finish(self, state: RefundState, status: str, trace: Trace) -> None:
        state.reset()
        self._set(state, status, trace)

    @staticmethod
    def _recharge(account: dict, recharge_id: str) -> dict:
        return next(r for r in account["recharges"] if r["recharge_id"] == recharge_id)

    @staticmethod
    def _days(rec: dict) -> str:
        d = rec["recharge_age_days"]
        return "today" if d == 0 else f"{d} day{'s' if d != 1 else ''} ago"

    def _recharge_summary(self, account: dict) -> str:
        if not account["recharges"]:
            return ""
        lines = [f"- {rupees(r['recharge_amount'])} - {self._days(r)}, {r['recharge_status']}, "
                 f"{r['refund_status'].replace('_', ' ')}" for r in account["recharges"]]
        return "Your recent recharges:\n" + "\n".join(lines)
