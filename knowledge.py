"""
knowledge.py — FAQ Knowledge Base

Stores the 'Where is my money?' FAQs and provides a simple
context retrieval function. Keeping this as structured data
(not a flat system prompt) means the knowledge base can be
swapped out or extended without touching the agent logic.
"""

from config import COMPANY

FAQS = {
    "check_transfer_status": {
        "title": "How do I check my transfer's status?",
        "keywords": ["check", "status", "track", "tracker", "where", "find"],
        "answer": (
            "You can check your transfer status by logging into your {company} account, "
            "going to Home, and clicking the transfer you want to track. "
            "You'll see one of three stages: 'Money being processed' means we're waiting "
            "to receive it from your bank. 'Money received' means we have it and are "
            "converting the currency. 'Transfer sent' means it's on its way to your "
            "recipient's bank — this last step can take a few working days depending "
            "on the currency."
        ),
    },
    "when_will_money_arrive": {
        "title": "When will my money arrive?",
        "keywords": ["when", "arrive", "arrival", "how long", "time", "days", "today", "due"],
        "answer": (
            "We give you an estimated delivery time when you set up your transfer — "
            "you can always check the latest status in your {company} account tracker. "
            "If it says 'due today', it should already be there; some banks just need "
            "a few hours to process. Weekends and public holidays don't count as working "
            "days, so if you sent on a Friday, it may not move until Monday. "
            "If your recipient says the money hasn't arrived, ask them to look for a "
            "payment from '{company}' on their statement, not your name. You can also download "
            "a transfer receipt from the app and give it to them — their bank can use it "
            "to trace the payment."
        ),
    },
    "transfer_complete_not_arrived": {
        "title": "Why does it say my transfer is complete when the money hasn't arrived?",
        "keywords": ["complete", "completed", "says complete", "but not arrived", "not received", "showing complete"],
        "answer": (
            "'Complete' means we've sent the money to your recipient's bank — "
            "it doesn't always mean it's in their account yet. There are two common reasons: "
            "First, the receiving bank may still be processing it; this can take up to one "
            "working day. Your recipient can ask their bank to speed it up by providing "
            "the transfer receipt. "
            "Second, your recipient might not recognise the payment — they should look for "
            "a transaction from '{company}' (not your name) and check the currency, since their "
            "bank may have converted the amount."
        ),
    },
    "transfer_taking_longer": {
        "title": "Why is my transfer taking longer than the estimate?",
        "keywords": ["delay", "delayed", "longer", "slow", "stuck", "taking", "late", "late", "estimate"],
        "answer": (
            "Delays usually happen at one of three stages. The most common reasons are: "
            "Security checks — we sometimes run extra verification to keep your money safe. "
            "If we need anything from you, we'll email you. "
            "Payment method — card payments are usually instant, bank transfers take 1-4 "
            "working days, and SWIFT transfers can take 1-6 working days. "
            "Weekends and holidays — banks don't process transfers on these days, so your "
            "estimate only counts working days. "
            "Wrong recipient details — a typo in the account number can cause the bank to "
            "reject and return the payment, which adds a few extra days."
        ),
    },
    "proof_of_payment": {
        "title": "What is a proof of payment?",
        "keywords": ["proof", "proof of payment", "document", "statement", "screenshot", "upload", "verify"],
        "answer": (
            "A proof of payment is a document showing that you sent the money from your "
            "bank — usually a PDF bank statement or a screenshot from your online banking. "
            "We ask for it when your money hasn't reached us in the expected timeframe, "
            "or when we need to confirm the payment came from an account in your name. "
            "It must clearly show: your full name and account number, your bank's name, "
            "our name ({company} Ltd) and account number, the date, amount, currency, and "
            "the payment reference. If you can't fit everything in one screenshot, "
            "send two — both must show your account number. Note: for SWIFT payments, "
            "we need a pacs.008 document, and for Australia/New Zealand we need an "
            "official bank statement rather than just a screenshot."
        ),
    },
    "banking_partner_reference": {
        "title": "What is a banking partner reference number?",
        "keywords": ["reference", "partner reference", "banking partner", "UTR", "transaction reference", "number"],
        "answer": (
            "As well as your {company} transfer number, some transfers also get a banking "
            "partner reference number. This exists because {company} sends money through "
            "local banking partners in each country. "
            "Give this number to your recipient — they can pass it to their bank to "
            "track exactly where the money is once it shows as complete on your {company} "
            "account. Different countries call it different things; in India, for example, "
            "banks refer to it as a UTR (Unique Transaction Reference) number."
        ),
    },
}


# Answers are written with a {company} placeholder so the knowledge base stays brand-neutral.
for _faq in FAQS.values():
    _faq["answer"] = _faq["answer"].replace("{company}", COMPANY)


def get_faq_context(user_message: str) -> str:
    """
    Return the most relevant FAQ answer for a user's message.

    Uses simple keyword scoring — fast, transparent, and more than
    sufficient for a 6-item knowledge base. In a production system
    serving thousands of documents this would be swapped for
    semantic/vector search.
    """
    user_lower = user_message.lower()
    best_faq = None
    best_score = 0

    for faq in FAQS.values():
        score = sum(1 for kw in faq["keywords"] if kw in user_lower)
        if score > best_score:
            best_score = score
            best_faq = faq

    if best_faq and best_score > 0:
        return f"Relevant FAQ — {best_faq['title']}:\n{best_faq['answer']}"

    return ""


def build_faq_summary() -> str:
    """Return a compact topic list for the system prompt."""
    lines = ["The topics you can help with are:"]
    for faq in FAQS.values():
        lines.append(f"  • {faq['title']}")
    return "\n".join(lines)
