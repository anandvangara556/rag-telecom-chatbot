"""Intent detection: requirement_inquiry vs refund_request (agent PRD FR-01..05a)."""
import re
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from conversation import to_messages
from llm import get_llm

REQUIREMENT_INQUIRY = "requirement_inquiry"
REFUND_REQUEST = "refund_request"


class IntentResult(BaseModel):
    """Classification of the customer's latest message."""
    intent: Literal["requirement_inquiry", "refund_request"] = Field(
        description="refund_request if the customer is asking us to refund, cancel or reverse "
                    "a recharge/payment now; otherwise requirement_inquiry.")


SYSTEM = """You classify the latest customer message for a telecom support assistant.

refund_request: the customer wants us to ACT on a refund now - asking for a refund or \
money back, or to cancel or reverse a recharge or payment. This includes replies that \
continue a refund conversation, such as an amount ("₹499", "the 999 one").

requirement_inquiry: everything else - questions about services, troubleshooting, \
billing explanations, and questions ABOUT refunds or cancellation policy, e.g. \
"How do I cancel a recharge?" or "What is the refund policy?".

Examples:
"Why is my internet slow?" -> requirement_inquiry
"I want a refund of ₹999." -> refund_request
"Please reverse my last recharge" -> refund_request
"How do I cancel a recharge?" -> requirement_inquiry
"Cancel my ₹499 recharge" -> refund_request

Use earlier messages only to understand what the latest message refers to."""

_REFUND_WORDS = re.compile(r"\b(refund|money back|revers\w*|cancel)\b", re.I)
_QUESTION_START = re.compile(r"^\s*(how|what|when|why|where|which|is|are|does|do)\b", re.I)


def _heuristic(message: str) -> str:
    if _REFUND_WORDS.search(message) and not _QUESTION_START.search(message):
        return REFUND_REQUEST
    return REQUIREMENT_INQUIRY


def classify_intent(message: str, history: list[dict]) -> tuple[str, str]:
    """Return (intent, method). Falls back to a keyword heuristic if the LLM call fails."""
    try:
        llm = get_llm().with_structured_output(IntentResult)
        result = llm.invoke([SystemMessage(SYSTEM), *to_messages(history), HumanMessage(message)])
        return result.intent, "llm"
    except Exception:
        return _heuristic(message), "heuristic"
