#!/usr/bin/env python3
"""
simulate.py — Text-Based Demo

Runs the agent logic in your terminal — no API keys required.
Demonstrates intent handling, FAQ retrieval, and urgency-aware
human handoff.

Usage:
    python simulate.py
"""

from config import COMPANY
from knowledge import FAQS, get_faq_context
from prompts import GREETING

# Topics the agent handles — mirrors what's in the system prompt
IN_SCOPE_KEYWORDS = {
    kw for faq in FAQS.values() for kw in faq["keywords"]
}

OUT_OF_SCOPE_SIGNALS = [
    # Rates / pricing
    "exchange rate", "exchage rate", "exchnage rate", "conversion rate",
    "fee", "fees", "how much does", "cost", "pricing", "charge",
    # Cards
    "debit card", "credit card", "card issue", "new card", "card blocked",
    # Account management
    "sign up", "create account", "open account", "new account",
    "register", "close account", "delete account",
    # Compliance / identity
    "verify", "verification", "identity", "kyc",
    "business account",
    # Investments
    "invest", "stocks", "interest account",
    # Off-topic
    "weather", "joke",
]

# Urgency signals — mirrors the system prompt instructions given to the LLM
URGENCY_SIGNALS = [
    # Frustration / anger
    "unacceptable", "ridiculous", "furious", "fed up", "angry",
    "this is a joke", "frustrated", "disgusting",
    # Long wait
    "been waiting", "still hasn't", "week ago", "10 days", "5 days",
    "7 days", "never arrived", "days now",
    # Threat to escalate
    "dispute", "chargeback", "complain", "report this", "ombudsman",
    "regulator", "legal", "lawyer",
    # Financial stress
    "rent", "mortgage", "bills", "can't afford", "family needs",
    "urgent", "emergency", "need it now", "asap",
    # Repeated contact
    "called before", "already spoke", "second time", "third time",
]


def classify(user_text: str) -> str:
    """Return 'in_scope', 'out_of_scope', 'greeting', or 'farewell'."""
    text = user_text.lower()

    greetings = ["hello", "hi", "hey", "good morning", "good afternoon"]
    farewells  = ["bye", "goodbye", "thank you", "thanks", "that's all", "exit", "quit"]

    # Out-of-scope and farewells checked first so a message like
    # "hi, what is the exchange rate?" isn't swallowed by the greeting branch.
    if any(f in text for f in farewells):
        return "farewell"
    if any(sig in text for sig in OUT_OF_SCOPE_SIGNALS):
        return "out_of_scope"
    if any(kw in text for kw in IN_SCOPE_KEYWORDS):
        return "in_scope"
    # Pure greeting only if the message is very short (≤ 3 words) so that
    # "hi what do exchange rates look like" is not classified as a greeting.
    if any(g in text for g in greetings) and len(text.split()) <= 3:
        return "greeting"
    return "unclear"


def detect_urgency(user_text: str) -> tuple[str, str | None]:
    """
    Return ('urgent', matched_signal) or ('normal', None).

    In the real pipeline the LLM does this reasoning and passes
    priority as a parameter to escalate_to_human(). Here we
    replicate the same logic so the simulation shows identical behaviour.
    """
    text = user_text.lower()
    for signal in URGENCY_SIGNALS:
        if signal in text:
            return "urgent", signal
    return "normal", None


def agent_response(user_text: str, intent: str) -> tuple[str, bool, str | None]:
    """
    Return (response_text, should_end_call, priority_if_escalating).

    In the real pipeline the LLM generates the text dynamically
    using injected FAQ context. Here we surface the raw FAQ answer
    to show what context the LLM would receive.
    """
    if intent == "greeting":
        return f"Hello! How can I help you with your {COMPANY} transfer today?", False, None

    if intent == "farewell":
        return f"Thank you for calling {COMPANY} support. Have a great day!", True, None

    # Urgency check runs before in-scope FAQ lookup.
    # A caller who is furious / threatening / in financial distress needs a
    # human agent immediately — even if their question is technically in scope.
    # The real LLM pipeline does this via the escalate_to_human function call;
    # we mirror that behaviour here.
    priority, _ = detect_urgency(user_text)
    if priority == "urgent" and intent in ("in_scope", "unclear"):
        msg = (
            "I can hear that this is really stressful and I'm sorry you're in this situation. "
            "I want to make sure you get the best help possible right now. "
            "Let me connect you straight to a senior team member who can look into this for you immediately. "
            "They'll have the full context of our conversation. "
            "Thank you for your patience, goodbye!"
        )
        return msg, True, "urgent"

    if intent == "out_of_scope":
        text = user_text.lower()
        topic = "your question"
        for sig in OUT_OF_SCOPE_SIGNALS:
            if sig in text:
                topic = sig
                break

        if priority == "urgent":
            msg = (
                "I'm really sorry you've been dealing with this — "
                "I want to make sure you get the help you need right away. "
                "Let me connect you with a senior team member who can resolve this for you. "
                "They'll have the full context of our conversation. "
                "Thank you for your patience, goodbye!"
            )
        else:
            msg = (
                f"I understand you're asking about {topic}. "
                "That's outside my area — I specialise in transfer tracking. "
                "Let me connect you with a team member who can help. "
                "I'll make sure they have the context of our conversation. "
                f"Thank you for calling {COMPANY}, goodbye!"
            )

        return msg, True, priority

    # In-scope — retrieve FAQ context
    context = get_faq_context(user_text)
    if context:
        answer = context.split("\n", 1)[1] if "\n" in context else context
        return answer, False, None

    return (
        ("I want to make sure I give you the right information. "
         "Could you tell me a bit more about your transfer?"),
        False,
        None,
    )


def run():
    print("═" * 60)
    print(f"  {COMPANY} Transfer Support — Simulation Mode")
    print("  (no API keys needed — shows core agent logic)")
    print("═" * 60)
    print("\n[In the real pipeline: Deepgram STT → Groq LLM → Deepgram TTS]\n")
    print(f"Agent: {GREETING}\n")

    unclear_streak = 0  # consecutive turns with no clear intent

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Call ended by user]")
            break

        if not user_input:
            continue

        intent = classify(user_input)

        # After 2 consecutive unclear turns, treat as out-of-scope so the
        # call doesn't loop forever — same logic the LLM applies.
        if intent == "unclear":
            unclear_streak += 1
            if unclear_streak >= 2:
                intent = "out_of_scope"
        else:
            unclear_streak = 0

        # Show urgency even on in-scope messages — useful for seeing
        # when a frustrated caller is still asking in-scope questions
        priority, matched = detect_urgency(user_input)
        urgency_tag = f" | urgency: {priority}" + (f" (matched: '{matched}')" if matched else "")

        print(f"      [intent: {intent}{urgency_tag}]")

        response, end_call, escalation_priority = agent_response(user_input, intent)
        print(f"\nAgent: {response}\n")

        if end_call:
            if escalation_priority is not None:
                _print_handoff_context(user_input, escalation_priority)
            else:
                print("[Call ended — resolved]")
            break


def _print_handoff_context(user_input: str, priority: str):
    """Print the context packet that would be sent to the human agent."""
    is_urgent = priority == "urgent"
    border = "═" if is_urgent else "─"
    label  = "🚨 URGENT ESCALATION" if is_urgent else "ESCALATION"
    note   = " ← route to senior agent" if is_urgent else ""

    print(border * 50)
    print(f"  {label} — handed off to human agent")
    print(border * 50)
    print(f"  Priority : {priority.upper()}{note}")
    print(f"  Trigger  : \"{user_input[:70]}\"")
    print("  Context  : transcript available to receiving agent")
    if is_urgent:
        print("  Action   : flag for supervisor review if unresolved")
    print(border * 50)


if __name__ == "__main__":
    run()
