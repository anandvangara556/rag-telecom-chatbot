"""Hard-coded demo account data (agent PRD FR-14..18a). Not a real customer database."""
import copy

USERS = {
    "user_123": {
        "name": "Rahul",
        "plan": "Pro",
        "plan_amount": 999,
        "recharges": [
            {
                "recharge_id": "rch_456",
                "recharge_amount": 999,
                "recharge_status": "completed",
                "recharge_age_days": 2,
                "refund_status": "not_refunded",
            },
            {
                "recharge_id": "rch_457",
                "recharge_amount": 499,
                "recharge_status": "completed",
                "recharge_age_days": 1,
                "refund_status": "not_refunded",
            },
        ],
    }
}


def fresh_accounts() -> dict:
    """An independent copy, so each session's simulated refunds don't leak into others."""
    accounts = copy.deepcopy(USERS)
    for user in accounts.values():
        user["support_requests"] = []
    return accounts
