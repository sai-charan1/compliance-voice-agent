"""Brand neutrality and a real run of the Streamlit app in demo mode (no API keys)."""

import importlib
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def reload_modules(monkeypatch, company=None):
    if company is None:
        monkeypatch.delenv("COMPANY_NAME", raising=False)
    else:
        monkeypatch.setenv("COMPANY_NAME", company)
    mods = {}
    for name in ("config", "knowledge", "prompts"):
        mods[name] = importlib.reload(importlib.import_module(name))
    return mods


def test_default_company_is_neutral(monkeypatch):
    m = reload_modules(monkeypatch)
    assert m["config"].COMPANY == "Acme Pay"
    assert "Acme Pay" in m["prompts"].GREETING and "Acme Pay" in m["prompts"].SYSTEM_PROMPT


def test_company_name_flows_into_faqs_and_prompt(monkeypatch):
    m = reload_modules(monkeypatch, "Northwind Remit")
    text = " ".join(f["answer"] for f in m["knowledge"].FAQS.values())
    assert "Northwind Remit" in text and "{company}" not in text
    assert "Northwind Remit" in m["prompts"].SYSTEM_PROMPT


def test_no_third_party_brand_left_in_source():
    banned = ("wise", "seiai")
    for path in list(ROOT.glob("*.py")) + list(ROOT.glob("*.md")):
        for word in banned:
            hits = [ln for ln in path.read_text(encoding="utf-8").splitlines() if word in ln.lower()]
            # "otherwise" contains "wise" as a substring; only flag standalone words
            hits = [ln for ln in hits if any(w.strip(".,:;'\"()*—-/") == word for w in ln.lower().split())]
            assert not hits, f"{path.name} still mentions {word}: {hits[:1]}"


@pytest.fixture()
def demo_app(monkeypatch):
    st_testing = pytest.importorskip("streamlit.testing.v1")
    for key in ("GROQ_API_KEY", "DEEPGRAM_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("COMPANY_NAME", "Northwind Remit")
    monkeypatch.chdir(ROOT)
    at = st_testing.AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, at.exception
    return at


def test_demo_app_greets_and_answers_in_scope(demo_app):
    assert any("Northwind Remit" in m.value for m in demo_app.markdown)
    demo_app.chat_input[0].set_value("my transfer says complete but the money hasn't arrived").run()
    assert not demo_app.exception
    reply = demo_app.session_state["messages"][-1]
    assert reply["role"] == "assistant" and "complete" in reply["content"].lower()


def test_demo_app_escalates_out_of_scope(demo_app):
    demo_app.chat_input[0].set_value("what is the exchange rate for USD to EUR?").run()
    assert not demo_app.exception
    reply = demo_app.session_state["messages"][-1]["content"].lower()
    assert "outside my area" in reply


def test_untrusted_text_is_escaped_in_the_chat_bubble(demo_app):
    demo_app.chat_input[0].set_value("<img src=x onerror=alert(1)> where is my money").run()
    assert not demo_app.exception
    html_blocks = " ".join(m.value for m in demo_app.markdown)
    assert "<img src=x" not in html_blocks and "&lt;img" in html_blocks
