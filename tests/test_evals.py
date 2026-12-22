import json
from collections import Counter

from evals import run


def test_cases_are_balanced_and_unique():
    cases = [json.loads(line) for line in (run.HERE / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert Counter(c["expected"] for c in cases) == {"answer": 20, "normal": 20, "urgent": 20}
    assert len({c["id"] for c in cases}) == len({c["text"] for c in cases}) == 60


def test_summary_counts_missed_urgent_callers_and_errors():
    rows = [
        {"expected": "urgent", "got": "urgent", "llm_ms": 100.0},
        {"expected": "urgent", "got": "answer", "llm_ms": 300.0},
        {"expected": "normal", "got": "urgent", "llm_ms": 200.0},
        {"expected": "answer", "got": "error", "llm_ms": None},
    ]
    s = run.summarize(rows)
    assert s["correct"] == 1 and s["urgent_caught"] == "1/2" and s["false_urgent"] == "1/2" and s["errors"] == 1
    assert s["llm_ms_p50"] == 200 and s["llm_ms_p95"] == 300


def test_rules_backend_runs(capsys):
    assert run.main(["--backend", "rules"]) == 0
    assert "urgent_caught" in capsys.readouterr().out


def test_llm_backend_needs_a_key(monkeypatch, capsys):
    import twilio_webhook

    monkeypatch.setattr(twilio_webhook, "GROQ_KEY", "")
    assert run.main(["--backend", "llm"]) == 2
