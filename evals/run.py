"""Measure how callers are routed: answer from the FAQ, hand off, or hand off as urgent.

    python -m evals.run --backend rules          # keyword rules from simulate.py, no keys
    python -m evals.run --backend llm --write    # the real phone agent, needs GROQ_API_KEY

The number that matters most is urgent callers who are not treated as urgent. The LLM backend also
reports response time for the language model only, without speech recognition, speech or the network to the phone.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
LABELS = ("answer", "normal", "urgent")


def rules(text: str) -> tuple[str, float | None]:
    from simulate import agent_response, classify

    return agent_response(text, classify(text))[2] or "answer", None


def llm(text: str) -> tuple[str, float | None]:
    from twilio_webhook import run_agent

    result = run_agent(text, [])
    if result.get("failed"):
        return "error", None
    return result["priority"] or "answer", result["llm_ms"]


def percentile(values: list[float], pct: float) -> float:
    return sorted(values)[max(1, math.ceil(pct / 100 * len(values))) - 1]


def summarize(rows: list[dict]) -> dict:
    urgent = [r for r in rows if r["expected"] == "urgent"]
    calm = [r for r in rows if r["expected"] != "urgent"]
    times = [r["llm_ms"] for r in rows if r["llm_ms"] is not None]
    return {
        "total": len(rows),
        "correct": sum(r["got"] == r["expected"] for r in rows),
        "urgent_caught": f"{sum(r['got'] == 'urgent' for r in urgent)}/{len(urgent)}",
        "false_urgent": f"{sum(r['got'] == 'urgent' for r in calm)}/{len(calm)}",
        "errors": sum(r["got"] == "error" for r in rows),
        "confusion": {f"{e} -> {g}": n for (e, g), n in sorted(Counter((r["expected"], r["got"]) for r in rows).items())},
        "llm_ms_p50": round(percentile(times, 50)) if times else None,
        "llm_ms_p95": round(percentile(times, 95)) if times else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("rules", "llm"), default="rules")
    ap.add_argument("--pause", type=float, default=None, help="seconds between calls (default 2 for llm)")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    pause = args.pause if args.pause is not None else (2.0 if args.backend == "llm" else 0.0)
    if args.backend == "llm":
        from twilio_webhook import GROQ_KEY

        if not GROQ_KEY:
            print("GROQ_API_KEY is not set")
            return 2
    rows = []
    for line in (HERE / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        got, ms = (llm if args.backend == "llm" else rules)(case["text"])
        rows.append({**case, "got": got, "llm_ms": ms})
        time.sleep(pause)
    summary = summarize(rows)
    for key, value in summary.items():
        print(f"{key:16}{value}")
    if args.write:
        out = {"backend": args.backend, "summary": summary, "rows": rows}
        (HERE / f"results_{args.backend}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
