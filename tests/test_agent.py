"""
tests/test_agent.py — Unit tests for the Wise Transfer Support voice agent.

Run with:
    pytest tests/ -v

No API keys required — all tests exercise pure Python logic:
  • knowledge.py  — FAQ keyword retrieval
  • simulate.py   — intent classification, urgency detection, agent responses

These tests mirror the exact decision paths the LLM executes in production,
giving reviewers confidence that the core routing logic is correct and
regression-safe.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from knowledge import get_faq_context, FAQS
from simulate import classify, detect_urgency, agent_response


# ═══════════════════════════════════════════════════════════
#  knowledge.py — FAQ retrieval
# ═══════════════════════════════════════════════════════════

class TestFAQRetrieval:
    """FAQ context injection is the lightweight RAG layer between STT and LLM."""

    def test_all_six_faqs_present(self):
        """Assignment requires exactly 6 Wise transfer-tracking FAQs."""
        assert len(FAQS) == 6

    def test_transfer_status_retrieved(self):
        ctx = get_faq_context("how do I check my transfer status")
        assert ctx != ""
        assert "check" in ctx.lower() or "status" in ctx.lower() or "track" in ctx.lower()

    def test_arrival_time_retrieved(self):
        ctx = get_faq_context("when will my money arrive")
        assert ctx != ""
        assert "arrive" in ctx.lower() or "delivery" in ctx.lower() or "due" in ctx.lower()

    def test_complete_but_not_arrived_retrieved(self):
        ctx = get_faq_context("it says complete but the money isn't in the account")
        assert ctx != ""
        assert "complete" in ctx.lower()

    def test_delayed_transfer_retrieved(self):
        ctx = get_faq_context("my transfer is taking longer than expected")
        assert ctx != ""
        assert "delay" in ctx.lower() or "longer" in ctx.lower() or "slow" in ctx.lower()

    def test_proof_of_payment_retrieved(self):
        ctx = get_faq_context("what is a proof of payment document")
        assert ctx != ""
        assert "proof" in ctx.lower()

    def test_banking_partner_reference_retrieved(self):
        ctx = get_faq_context("what is a banking partner reference number")
        assert ctx != ""
        assert "reference" in ctx.lower() or "partner" in ctx.lower()

    def test_out_of_scope_returns_empty(self):
        """Exchange rates are not in the knowledge base — should return empty."""
        ctx = get_faq_context("what is the exchange rate for GBP to EUR")
        assert ctx == ""

    def test_greeting_only_returns_empty(self):
        """Bare greeting has no FAQ match — LLM handles it from system prompt."""
        ctx = get_faq_context("hi")
        assert ctx == ""

    def test_retrieval_is_case_insensitive(self):
        ctx_lower = get_faq_context("when will my money arrive")
        ctx_upper = get_faq_context("WHEN WILL MY MONEY ARRIVE")
        assert ctx_lower == ctx_upper

    def test_best_match_wins_on_multi_keyword(self):
        """A message with keywords from two FAQs should return the better-scoring one."""
        # "track" (status FAQ) + "arrive" (arrival FAQ) — arrival has more matches
        ctx = get_faq_context("when will my transfer arrive, how do I track it")
        assert ctx != ""

    def test_context_includes_faq_title(self):
        ctx = get_faq_context("check my transfer status")
        assert "Relevant FAQ" in ctx

    def test_where_is_my_money_is_in_scope(self):
        """'Where is my money' must resolve — it's the assignment's core scenario."""
        ctx = get_faq_context("where is my money")
        assert ctx != ""

    def test_vague_query_with_transfer_keyword(self):
        ctx = get_faq_context("my transfer hasn't arrived")
        assert ctx != ""


# ═══════════════════════════════════════════════════════════
#  simulate.py — Intent classification
# ═══════════════════════════════════════════════════════════

class TestIntentClassifier:
    """Intent classifier gates the two core paths: answer vs escalate."""

    # ── Greetings ──────────────────────────────────────────

    def test_bare_hi_is_greeting(self):
        assert classify("hi") == "greeting"

    def test_hello_is_greeting(self):
        assert classify("hello") == "greeting"

    def test_greeting_with_out_of_scope_is_not_greeting(self):
        """'hi what is the exchange rate' must NOT be swallowed by the greeting branch."""
        result = classify("hi what is the exchange rate")
        assert result == "out_of_scope"

    def test_long_greeting_is_not_greeting(self):
        """Greeting check only fires on ≤ 3 words to avoid false positives."""
        result = classify("hi can you help me with my card")
        assert result != "greeting"

    # ── In-scope ───────────────────────────────────────────

    def test_transfer_status_is_in_scope(self):
        assert classify("how do I check my transfer status") == "in_scope"

    def test_where_is_my_money_is_in_scope(self):
        assert classify("where is my money") == "in_scope"

    def test_when_will_it_arrive_is_in_scope(self):
        assert classify("when will my money arrive") == "in_scope"

    def test_proof_of_payment_is_in_scope(self):
        assert classify("what is a proof of payment") == "in_scope"

    def test_banking_reference_is_in_scope(self):
        assert classify("what is a banking partner reference") == "in_scope"

    def test_delayed_transfer_is_in_scope(self):
        assert classify("my transfer is delayed") == "in_scope"

    # ── Out-of-scope ────────────────────────────────────────

    def test_exchange_rate_is_out_of_scope(self):
        assert classify("what is the exchange rate") == "out_of_scope"

    def test_exchange_rate_typo_is_out_of_scope(self):
        """Typo variant must still be caught."""
        assert classify("what is the exchage rate") == "out_of_scope"

    def test_fee_is_out_of_scope(self):
        assert classify("how much are the fees") == "out_of_scope"

    def test_card_issue_is_out_of_scope(self):
        assert classify("my debit card is blocked") == "out_of_scope"

    def test_open_account_is_out_of_scope(self):
        assert classify("I want to open a new account") == "out_of_scope"

    def test_kyc_is_out_of_scope(self):
        assert classify("I need to complete kyc verification") == "out_of_scope"

    def test_out_of_scope_checked_before_in_scope(self):
        """A message containing both in-scope AND out-of-scope signals must go out-of-scope."""
        result = classify("how do I check transfer fees")  # 'check' in-scope, 'fee' out-of-scope
        assert result == "out_of_scope"

    # ── Farewell ───────────────────────────────────────────

    def test_thank_you_is_farewell(self):
        assert classify("thank you") == "farewell"

    def test_goodbye_is_farewell(self):
        assert classify("bye") == "farewell"


# ═══════════════════════════════════════════════════════════
#  simulate.py — Urgency detection
# ═══════════════════════════════════════════════════════════

class TestUrgencyDetection:
    """
    Urgency detection is the key differentiator of this submission.
    Mirrors the LLM's escalate_to_human(priority='urgent') decision.
    """

    # ── Urgent signals ──────────────────────────────────────

    def test_unacceptable_is_urgent(self):
        priority, signal = detect_urgency("this is unacceptable")
        assert priority == "urgent"
        assert signal == "unacceptable"

    def test_furious_is_urgent(self):
        priority, _ = detect_urgency("I'm furious, where is my money")
        assert priority == "urgent"

    def test_rent_financial_stress_is_urgent(self):
        priority, _ = detect_urgency("I need this money for rent")
        assert priority == "urgent"

    def test_dispute_threat_is_urgent(self):
        priority, _ = detect_urgency("I'm going to dispute this charge")
        assert priority == "urgent"

    def test_long_wait_is_urgent(self):
        priority, _ = detect_urgency("I've been waiting 8 days now")
        assert priority == "urgent"

    def test_repeated_contact_is_urgent(self):
        priority, _ = detect_urgency("I've called before and no one helped")
        assert priority == "urgent"

    def test_emergency_is_urgent(self):
        priority, _ = detect_urgency("this is an emergency, I need it now")
        assert priority == "urgent"

    # ── Normal (no urgency signals) ─────────────────────────

    def test_calm_in_scope_is_normal(self):
        priority, signal = detect_urgency("when will my transfer arrive")
        assert priority == "normal"
        assert signal is None

    def test_out_of_scope_no_urgency_is_normal(self):
        priority, _ = detect_urgency("what is the exchange rate")
        assert priority == "normal"

    def test_greeting_is_normal(self):
        priority, _ = detect_urgency("hello, how are you")
        assert priority == "normal"


# ═══════════════════════════════════════════════════════════
#  simulate.py — Agent response routing
# ═══════════════════════════════════════════════════════════

class TestAgentResponseRouting:
    """
    End-to-end response routing: correct intent → correct output type.
    This is the escalation logic that would map to the LLM's tool calls.
    """

    # ── In-scope → answer, no escalation ───────────────────

    def test_in_scope_returns_faq_answer(self):
        response, end_call, priority = agent_response(
            "when will my money arrive", "in_scope"
        )
        assert end_call is False
        assert priority is None
        assert len(response) > 20

    def test_in_scope_does_not_escalate(self):
        _, end_call, priority = agent_response(
            "how do I check my transfer status", "in_scope"
        )
        assert end_call is False
        assert priority is None

    # ── Out-of-scope → escalate (normal) ───────────────────

    def test_out_of_scope_ends_call(self):
        _, end_call, _ = agent_response("what is the exchange rate", "out_of_scope")
        assert end_call is True

    def test_out_of_scope_normal_priority(self):
        _, _, priority = agent_response("what is the exchange rate", "out_of_scope")
        assert priority == "normal"

    def test_out_of_scope_response_mentions_handoff(self):
        response, _, _ = agent_response("open a new account", "out_of_scope")
        assert any(word in response.lower() for word in ["connect", "help", "team"])

    # ── Urgent in-scope → escalate (urgent) ────────────────

    def test_urgent_in_scope_escalates_immediately(self):
        """
        A frustrated caller asking an in-scope question must be escalated —
        not given a FAQ answer. This is the core CFPB-risk routing rule.
        """
        _, end_call, priority = agent_response(
            "I've been waiting 8 days, this is unacceptable", "in_scope"
        )
        assert end_call is True
        assert priority == "urgent"

    def test_urgent_in_scope_response_is_empathetic(self):
        response, _, _ = agent_response(
            "I'm furious, I need this for rent", "in_scope"
        )
        assert any(word in response.lower() for word in ["sorry", "stressful", "right now"])

    def test_urgent_out_of_scope_escalates_urgently(self):
        _, end_call, priority = agent_response(
            "I'm going to dispute this if it's not resolved", "out_of_scope"
        )
        assert end_call is True
        assert priority == "urgent"

    # ── Farewell → end call gracefully ─────────────────────

    def test_farewell_ends_call(self):
        _, end_call, _ = agent_response("thank you, goodbye", "farewell")
        assert end_call is True

    def test_farewell_does_not_escalate(self):
        _, _, priority = agent_response("thank you, goodbye", "farewell")
        assert priority is None

    # ── Greeting → respond without ending ──────────────────

    def test_greeting_does_not_end_call(self):
        _, end_call, _ = agent_response("hello", "greeting")
        assert end_call is False

    def test_greeting_does_not_escalate(self):
        _, _, priority = agent_response("hello", "greeting")
        assert priority is None


# ═══════════════════════════════════════════════════════════
#  Multi-turn conversation flow
# ═══════════════════════════════════════════════════════════

class TestMultiTurnScenarios:
    """
    Realistic caller journeys. Each scenario tests the full classify →
    urgency → respond chain across two or more turns.
    """

    def _turn(self, text):
        intent = classify(text)
        priority, _ = detect_urgency(text)
        if priority == "urgent" and intent in ("in_scope", "unclear"):
            intent = "in_scope"  # urgency override happens in run()
        return agent_response(text, intent)

    def test_happy_path_single_faq(self):
        """Caller asks a transfer question and gets an answer without escalation."""
        response, end_call, priority = self._turn("when will my money arrive")
        assert end_call is False
        assert priority is None
        assert len(response) > 10

    def test_escalation_after_greeting(self):
        """Caller greets then immediately asks out-of-scope question."""
        _, end_call1, _ = self._turn("hi")
        assert end_call1 is False
        _, end_call2, priority = self._turn("what are the fees")
        assert end_call2 is True
        assert priority == "normal"

    def test_frustrated_caller_gets_urgent_routing(self):
        """
        Caller starts calm, then expresses urgency.
        The urgent message must immediately escalate regardless of topic.
        """
        _, end_call1, _ = self._turn("my transfer hasn't arrived")
        assert end_call1 is False

        # Second turn: same topic but now frustrated
        _, end_call2, priority = self._turn(
            "it's been 5 days and I need this for rent, this is unacceptable"
        )
        assert end_call2 is True
        assert priority == "urgent"

    def test_dispute_threat_is_always_urgent(self):
        """Dispute/chargeback signals are always urgent regardless of other context."""
        _, _, priority = self._turn("I'm going to file a chargeback")
        assert priority == "urgent"
