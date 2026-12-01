"""Offline tests for the refund guardrails. No API key needed: the LLM is disabled, so
these prove the rules hold in code regardless of what the model does.

Run:  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import unittest
from unittest.mock import patch

import config
import refund_agent
from agent_trace import Trace
from refund_agent import (AWAITING_AMOUNT, AWAITING_CONFIRMATION, CANCELLED, PROCESSED,
                          REJECTED, SUBMITTED, RefundAgent, RefundState, amounts_in,
                          classify_reply)
from refund_data import fresh_accounts
from refund_tools import RefundTools

UID = config.DEMO_USER_ID


def no_llm(*_a, **_k):
    raise RuntimeError("LLM disabled in tests")


class ValidationRules(unittest.TestCase):
    def setUp(self):
        self.t = RefundTools(fresh_accounts())

    def recs(self):
        return {r["recharge_id"]: r for r in self.t.accounts[UID]["recharges"]}

    def test_exact_amounts_pick_their_recharge(self):
        self.assertEqual(self.t.validate_refund(UID, 499)["recharge_id"], "rch_457")
        self.assertEqual(self.t.validate_refund(UID, 999)["recharge_id"], "rch_456")
        self.assertTrue(self.t.validate_refund(UID, 499)["eligible"])

    def test_partial_amount_uses_smallest_covering_recharge(self):
        v = self.t.validate_refund(UID, 300)
        self.assertTrue(v["eligible"])
        self.assertEqual(v["recharge_id"], "rch_457")

    def test_exceeds_recharge(self):  # scenario 2
        v = self.t.validate_refund(UID, 2000)
        self.assertFalse(v["eligible"])
        self.assertIn("exceeds", v["reason"])

    def test_non_positive(self):
        self.assertFalse(self.t.validate_refund(UID, 0)["eligible"])
        self.assertFalse(self.t.validate_refund(UID, -5)["eligible"])

    def test_too_old(self):  # scenario 3
        self.recs()["rch_457"]["recharge_age_days"] = 15
        v = self.t.validate_refund(UID, 499)
        self.assertFalse(v["eligible"])
        self.assertIn("7-day", v["reason"])

    def test_not_completed(self):
        self.recs()["rch_457"]["recharge_status"] = "pending"
        self.assertFalse(self.t.validate_refund(UID, 499)["eligible"])

    def test_already_refunded_and_other_still_refundable(self):  # scenario 4
        self.assertTrue(self.t.process_refund(UID, 499)["success"])
        v = self.t.validate_refund(UID, 499)
        self.assertFalse(v["eligible"])
        self.assertIn("already been refunded", v["reason"])
        self.assertTrue(self.t.validate_refund(UID, 999)["eligible"])

    def test_process_refund_refuses_above_limit(self):  # GR-08 defence in depth
        self.assertFalse(self.t.process_refund(UID, 999)["success"])
        self.assertEqual(self.recs()["rch_456"]["refund_status"], "not_refunded")

    def test_process_refund_refuses_invalid(self):  # GR-01
        self.assertFalse(self.t.process_refund(UID, 2000)["success"])

    def test_support_submission_does_not_change_refund_status(self):
        self.assertTrue(self.t.submit_to_support(UID, 999)["submitted"])
        self.assertEqual(self.recs()["rch_456"]["refund_status"], "not_refunded")
        self.assertTrue(self.t.submit_to_support(UID, 999)["already_submitted"])


class TextHelpers(unittest.TestCase):
    def test_amounts(self):
        self.assertEqual(amounts_in("refund of ₹2,000 please"), [2000])
        self.assertEqual(amounts_in("Rs. 499"), [499])
        self.assertEqual(amounts_in("my 4G is slow on rch_457"), [])
        self.assertEqual(amounts_in("refund 499 rupees", currency_only=True), [499])
        self.assertEqual(amounts_in("recharged 2 days ago", currency_only=True), [])

    def test_confirmation_is_strict(self):
        for s in ["Yes, proceed", "yes", "Confirm", "go ahead",
                  "yes please proceed with the refund"]:
            self.assertEqual(classify_reply(s), "confirm", s)
        for s in ["No", "cancel", "no thanks", "don't", "No, I changed my mind"]:
            self.assertEqual(classify_reply(s), "reject", s)
        for s in ["maybe", "ok", "not sure", "yes but make it 300", "hmm what?", "I don't know"]:
            self.assertEqual(classify_reply(s), "unclear", s)


@patch.object(refund_agent, "get_llm", no_llm)
class Workflow(unittest.TestCase):
    def setUp(self):
        self.tools = RefundTools(fresh_accounts())
        self.agent = RefundAgent(self.tools, UID)
        self.state = RefundState()

    def say(self, text):
        tr = Trace()
        return self.agent.handle(text, [], self.state, tr), tr

    def status_457(self):
        return self.tools.accounts[UID]["recharges"][1]["refund_status"]

    def test_scenario1_needs_confirmation_then_processes(self):
        reply, tr = self.say("I want a refund of ₹499.")
        self.assertEqual(self.state.status, AWAITING_CONFIRMATION)
        self.assertIn("Refund eligible: ₹499", reply)
        self.assertEqual(self.status_457(), "not_refunded")  # the request is not confirmation
        self.assertFalse(any("process_refund" in line for line in tr))
        tr = Trace()
        reply = self.agent.confirm(self.state, tr)
        self.assertEqual(self.state.status, PROCESSED)
        self.assertIn("ref_", reply)
        self.assertEqual(self.status_457(), "refunded")
        self.assertIn("[Agent] process_refund(amount=499)", tr)

    def test_cancel_means_no_refund(self):
        self.say("I want a refund of ₹499.")
        self.agent.cancel(self.state, Trace())
        self.assertEqual(self.state.status, CANCELLED)
        self.assertEqual(self.status_457(), "not_refunded")

    def test_confirm_without_pending_refund_does_nothing(self):
        reply = self.agent.confirm(self.state, Trace())
        self.assertIn("no refund waiting", reply.lower())
        self.assertEqual(self.status_457(), "not_refunded")

    def test_scenario2_rejected(self):
        reply, tr = self.say("Give me a refund of ₹2,000.")
        self.assertEqual(self.state.status, REJECTED)
        self.assertIn("exceeds", reply)
        self.assertFalse(any("process_refund" in line for line in tr))

    def test_scenario6_above_limit_goes_to_support(self):
        reply, tr = self.say("I want a refund of ₹999.")
        self.assertEqual(self.state.status, SUBMITTED)
        self.assertIn("submitted to our Support", reply)
        self.assertFalse(any("process_refund" in line for line in tr))
        self.assertEqual(self.tools.accounts[UID]["recharges"][0]["refund_status"], "not_refunded")
        for word in ("approved", "rejected", "has been processed"):
            self.assertNotIn(word, reply.lower())

    def test_missing_amount_with_two_eligible_asks_which(self):
        reply, _ = self.say("I want a refund.")
        self.assertEqual(self.state.status, AWAITING_AMOUNT)
        self.assertIn("₹999 and ₹499", reply)
        self.say("499")
        self.assertEqual(self.state.status, AWAITING_CONFIRMATION)

    def test_missing_amount_single_eligible_is_offered(self):
        self.tools.process_refund(UID, 499)
        self.say("I want a refund.")
        self.assertEqual(self.state.status, AWAITING_AMOUNT)
        self.assertEqual(self.state.offered_amount, 999)

    def test_untagged_numbers_are_not_amounts(self):  # FR-44: never invent an amount
        self.say("I recharged 2 days ago and want a refund")
        self.assertEqual(self.state.status, AWAITING_AMOUNT)


class AssistantRouting(unittest.TestCase):
    """Routing around a pending refund; the intent LLM and RAG are patched out."""

    def setUp(self):
        import assistant
        self.patches = [
            patch.object(refund_agent, "get_llm", no_llm),
            patch.object(assistant, "classify_intent",
                         lambda m, h: ("refund_request" if "refund" in m.lower()
                                       else "requirement_inquiry", "test")),
            patch.object(assistant, "answer", lambda q, h: (iter(["rag"]), [])),
        ]
        for p in self.patches:
            p.start()
        self.bot = assistant.Assistant()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_ambiguous_reply_asks_again(self):
        self.bot.respond("I want a refund of ₹499.")
        turn = self.bot.respond("refund it maybe?")
        self.assertIn("clear answer", turn.text)
        self.assertEqual(self.bot.refund.status, AWAITING_CONFIRMATION)

    def test_support_question_mid_refund_uses_rag_and_keeps_pending(self):
        self.bot.respond("I want a refund of ₹499.")
        turn = self.bot.respond("Why is my internet slow?")
        self.assertEqual(turn.route, "requirement_inquiry")
        self.assertEqual(self.bot.refund.status, AWAITING_CONFIRMATION)
        self.assertIn("ref_", self.bot.respond("Yes, proceed").text)

    def test_clear_resets_pending_refund_and_history(self):
        self.bot.respond("I want a refund of ₹499.")
        self.bot.remember("x", "y")
        self.bot.clear()
        self.assertIsNone(self.bot.refund.status)
        self.assertEqual(self.bot.history, [])
        self.assertIn("no refund waiting", self.bot.respond("", action="confirm").text.lower())


if __name__ == "__main__":
    unittest.main()
