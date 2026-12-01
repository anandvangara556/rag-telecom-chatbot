"""Refund tools with deterministic business rules (agent PRD 6.4-6.7, GR-01..09).

Only get_user_account and validate_refund are ever shown to the LLM. process_refund
and submit_to_support are called by application code alone (FR-23a).
No real billing or payment system is called anywhere here (FR-35, GR-07).
"""
import copy
import uuid

import config

COMPLETED = "completed"
REFUNDED = "refunded"


def rupees(amount) -> str:
    amount = float(amount)
    return f"₹{int(amount):,}" if amount.is_integer() else f"₹{amount:,.2f}"


def _rid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:6]}"


def _blocker(rec: dict) -> str | None:
    """Why this recharge can't be refunded at all, or None if it can."""
    if rec["recharge_status"] != COMPLETED:
        return f"recharge status is '{rec['recharge_status']}', not completed"
    if rec["recharge_age_days"] > config.REFUND_WINDOW_DAYS:
        return (f"the recharge was {rec['recharge_age_days']} days ago, outside the "
                f"{config.REFUND_WINDOW_DAYS}-day refund window")
    if rec["refund_status"] == REFUNDED:
        return "this recharge has already been refunded"
    return None


def select_recharge(recharges: list[dict], amount: float) -> dict | None:
    """Deterministically pick which recharge a requested amount applies to (FR-27a)."""
    if not recharges:
        return None
    exact = [r for r in recharges if r["recharge_amount"] == amount]
    if exact:  # exact amount identifies the recharge, even if already refunded
        return min(exact, key=lambda r: (_blocker(r) is not None, r["recharge_age_days"]))
    covering = [r for r in recharges if r["recharge_amount"] >= amount]
    open_ = [r for r in covering if _blocker(r) is None]
    if open_:  # smallest refundable recharge that covers the amount, then most recent
        return min(open_, key=lambda r: (r["recharge_amount"], r["recharge_age_days"]))
    if covering:  # nothing refundable covers it: report on the most recent covering one
        return min(covering, key=lambda r: (r["recharge_age_days"], r["recharge_amount"]))
    # amount exceeds every recharge: compare against the largest
    return max(recharges, key=lambda r: (r["recharge_amount"], -r["recharge_age_days"]))


class RefundTools:
    def __init__(self, accounts: dict):
        self.accounts = accounts

    def _user(self, user_id: str) -> dict:
        if user_id not in self.accounts:
            raise KeyError(f"unknown user {user_id}")
        return self.accounts[user_id]

    # ---------- exposed to the LLM ----------
    def get_user_account(self, user_id: str) -> dict:
        u = self._user(user_id)
        return {"user_id": user_id, "name": u["name"], "plan": u["plan"],
                "plan_amount": u["plan_amount"], "recharges": copy.deepcopy(u["recharges"])}

    def validate_refund(self, user_id: str, amount) -> dict:
        try:
            amount = float(amount)
        except (TypeError, ValueError):
            return {"eligible": False, "reason": "The refund amount is not a valid number.",
                    "requested_amount": amount, "recharge_amount": None, "recharge_id": None}
        amount = int(amount) if amount.is_integer() else round(amount, 2)
        result = {"eligible": False, "requested_amount": amount,
                  "recharge_amount": None, "recharge_id": None}
        if amount <= 0:  # FR-26
            return {**result, "reason": "The refund amount must be greater than zero."}
        rec = select_recharge(self._user(user_id)["recharges"], amount)
        if rec is None:
            return {**result, "reason": "There are no recharges on this account to refund."}
        result.update(recharge_amount=rec["recharge_amount"], recharge_id=rec["recharge_id"])
        if amount > rec["recharge_amount"]:  # FR-27, GR-04
            return {**result, "reason": (f"The requested amount {rupees(amount)} exceeds the "
                                         f"recharge amount {rupees(rec['recharge_amount'])}.")}
        blocker = _blocker(rec)  # FR-24, FR-25, FR-28
        if blocker:
            return {**result, "reason": f"Not eligible: {blocker[0].upper()}{blocker[1:]}."}
        return {**result, "eligible": True, "reason": "Refund is eligible."}

    # ---------- application-only (never bound to the LLM) ----------
    def process_refund(self, user_id: str, amount) -> dict:
        """Simulated refund. Re-validates and enforces the approval limit itself."""
        v = self.validate_refund(user_id, amount)
        if not v["eligible"]:
            return {"success": False, "reason": v["reason"], "amount": v["requested_amount"]}
        if v["requested_amount"] > config.REFUND_APPROVAL_LIMIT:  # GR-08
            return {"success": False, "amount": v["requested_amount"],
                    "reason": f"Refunds above ₹{config.REFUND_APPROVAL_LIMIT} need Support Team review."}
        rec = next(r for r in self._user(user_id)["recharges"] if r["recharge_id"] == v["recharge_id"])
        refund_id = _rid("ref")
        rec["refund_status"] = REFUNDED          # FR-33; whole recharge consumed (FR-28a)
        rec["refund_id"] = refund_id
        rec["refunded_amount"] = v["requested_amount"]
        return {"success": True, "refund_id": refund_id, "amount": v["requested_amount"],
                "recharge_id": rec["recharge_id"], "status": REFUNDED}

    def submit_to_support(self, user_id: str, amount) -> dict:
        """Log a review request for the Support Team. Never simulates their decision (GR-09)."""
        v = self.validate_refund(user_id, amount)
        if not v["eligible"]:
            return {"submitted": False, "reason": v["reason"]}
        requests = self._user(user_id)["support_requests"]
        for req in requests:
            if req["recharge_id"] == v["recharge_id"]:
                return {"submitted": True, "already_submitted": True, **req}
        req = {"request_id": _rid("sr"), "recharge_id": v["recharge_id"],
               "amount": v["requested_amount"], "status": "submitted_for_review"}
        requests.append(req)
        return {"submitted": True, "already_submitted": False, **req}
