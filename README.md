# Wise Transfer Support — Voice Agent

> **Take-home assignment for SeiAI** · Built by Sai Charan

A production-quality voice agent that handles Wise *"Where is my money?"* customer queries.
Answers 6 specific transfer-tracking FAQs and escalates everything else to a human agent —
with **urgency-aware routing** that flags frustrated or at-risk callers to senior support immediately.

---

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env        # fill DEEPGRAM_API_KEY + GROQ_API_KEY
streamlit run app.py        # open http://localhost:8501
```

Zero-dependency terminal demo (no API keys):
```bash
python simulate.py
```

Full walkthrough: [DEMO.md](DEMO.md)

---

## Architecture

```
                    ┌─────────────────────────────────────────┐
                    │           Caller Input                   │
                    │   Voice (mic) ──── Text (chat bar)       │
                    └──────────────────┬──────────────────────┘
                                       │
                    ┌──────────────────▼──────────────────────┐
                    │         Deepgram Nova-2 STT              │
                    │   streaming transcription · <300ms       │
                    └──────────────────┬──────────────────────┘
                                       │
                    ┌──────────────────▼──────────────────────┐
                    │        FAQ Context Injection             │
                    │  keyword retrieval → prepend relevant    │
                    │  FAQ to message (lightweight RAG)        │
                    └──────────────────┬──────────────────────┘
                                       │
                    ┌──────────────────▼──────────────────────┐
                    │      Groq · Llama 3.3 70B · ~200ms       │
                    │                                          │
                    │   In-scope? → answer from FAQ context    │
                    │   Out-of-scope? → escalate_to_human()   │
                    │     └─ urgency check (normal/urgent)     │
                    └──────┬───────────────────┬──────────────┘
                           │                   │
               ┌───────────▼──────┐  ┌────────▼──────────────┐
               │  FAQ Answer      │  │  Human Handoff         │
               │  Deepgram TTS    │  │  🟡 normal → queue     │
               │  → speak reply   │  │  🔴 urgent → senior    │
               └──────────────────┘  │  + structured log      │
                                     └───────────────────────┘
```

### Transport layers

| Interface | File | Transport | Use case |
|---|---|---|---|
| Browser demo | `app.py` | HTTP + REST STT/TTS | Quickest to demo |
| Real-time pipeline | `bot.py` + `run.py` | WebSocket + streaming | Production architecture |
| PSTN phone call | `twilio_webhook.py` | Twilio Media Streams | Regulated finance clients |

---

## Design decisions

### 1. LLM function calling for escalation — not a keyword router

The model calls `escalate_to_human(topic, priority)` when a question is out of scope.
A keyword router would miss paraphrases like *"how much are you charging me for this transfer?"*
and misfire on *"when will the fee be deducted?"* (which is in-scope if the transfer is delayed).
LLM function calling handles ambiguity naturally — the same way SeiAI's production agents work.

### 2. Urgency-aware routing — CFPB-risk detection

The LLM classifies six urgency signal categories:

| Signal | Example | Why it matters |
|---|---|---|
| Frustration | *"this is unacceptable"* | Elevated complaint risk |
| Long wait | *"been waiting 8 days"* | SLA breach, potential reg flag |
| Dispute threat | *"I'll file a chargeback"* | CFPB/FCRA exposure |
| Financial stress | *"I need this for rent"* | Consumer harm risk |
| Repeat contact | *"I've called three times"* | Agent failure, escalation due |
| Anger | *"I'm furious"* | Immediate de-escalation needed |

`priority="urgent"` routes to a senior agent queue and is logged with `call_sid` + `call_duration_s`
for supervisor review — the same audit trail a compliance dashboard would consume.

**Critically: urgency overrides topic scope.** A frustrated caller asking an in-scope question
is still immediately escalated. A FAQ answer to someone threatening a CFPB complaint is not
a resolution — it's a risk.

### 3. Per-turn FAQ context injection (lightweight RAG)

Rather than bloating the system prompt with all 6 FAQs, relevant text is retrieved on each turn
via keyword scoring and prepended to the user message. Benefits:

- System prompt stays lean (faster, cheaper, more auditable)
- Knowledge base (`knowledge.py`) is decoupled from agent logic
- Swap or extend the FAQ set without touching `prompts.py` or `app.py`
- In a larger deployment, swap keyword scoring for semantic/vector search with zero architecture changes

### 4. PSTN-first transport

Browser WebRTC is fine for demos. Regulated-finance voice agents run on PSTN:
outbound collections calls, compliance servicing, IVR replacement. `twilio_webhook.py` implements:

- **Twilio Media Streams** over WebSocket — industry standard for PSTN audio
- **mulaw 8kHz** encoding — the PSTN audio codec, not 16kHz PCM
- **Deepgram streaming SDK** — transcription starts before the caller finishes speaking,
  cutting first-response latency vs. REST
- **Structured escalation logs** with `call_sid`, `priority`, `topic`, `latency_ms`,
  `call_duration_s` — ready for CRM webhook or Datadog ingestion

### 5. Prompt auditability

`prompts.py` is versioned separately. In regulated finance, a prompt change that affects
escalation logic is a compliance event — not a code comment. Keeping the system prompt
isolated from business logic means:

- Diff is clean and reviewable in a PR
- Rollback is surgical (no side effects)
- Compliance team can review without reading application code

### 6. Latency instrumentation

Every turn measures and surfaces STT + LLM + TTS latency individually. This is not a demo
gimmick — in production voice agents, knowing *which stage* is slow determines the fix:
STT lag → switch provider or model, LLM lag → reduce context or cache, TTS lag → stream
chunks instead of waiting for full synthesis.

---

## FAQ coverage

| Topic | In scope |
|---|---|
| How do I check my transfer's status? | ✅ |
| When will my money arrive? | ✅ |
| Why does it say complete but money hasn't arrived? | ✅ |
| Why is my transfer taking longer than the estimate? | ✅ |
| What is a proof of payment? | ✅ |
| What is a banking partner reference number? | ✅ |
| Exchange rates, fees, cards, accounts, anything else | 🔀 Escalate to human |

---

## Test suite

```bash
pytest tests/ -v
# 59 tests · 0 failures · no API keys required · < 1s
```

| Class | Tests | What is verified |
|---|---|---|
| `TestFAQRetrieval` | 14 | All 6 FAQs retrieve, case-insensitive, typo-tolerant, no false positives |
| `TestIntentClassifier` | 14 | Greeting/in-scope/out-of-scope/farewell, ordering (out-of-scope beats greeting) |
| `TestUrgencyDetection` | 10 | All 6 urgency signal categories + normal baselines |
| `TestAgentResponseRouting` | 12 | Routing correctness incl. urgent-in-scope escalation |
| `TestMultiTurnScenarios` | 4 | End-to-end caller journeys: happy path, escalation, dispute |

Tests exercise the same decision paths the LLM runs in production — giving confidence
that routing logic is correct and regression-safe without API calls.

---

## Project structure

```
wise-voice-agent/
├── app.py               # Streamlit UI — run this for the demo
├── bot.py               # Pipecat 0.0.108 real-time WebSocket pipeline
├── run.py               # Pipecat server entry point
├── twilio_webhook.py    # FastAPI PSTN server (Twilio Media Streams)
├── knowledge.py         # 6 Wise FAQs + keyword retrieval
├── prompts.py           # System prompt — versioned separately
├── simulate.py          # Terminal demo — zero API keys needed
├── tests/
│   └── test_agent.py    # 59 pytest tests
├── DEMO.md              # Step-by-step demo script
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Stack

| Layer | Choice | Reason |
|---|---|---|
| STT | Deepgram Nova-2 | Best accuracy + streaming latency on free tier |
| LLM | Groq / Llama 3.3 70B | ~200ms TTFT — fast enough for voice on free tier |
| TTS | Deepgram Aura (Asteria) | Natural voice, streaming SDK, mulaw output for PSTN |
| Pipeline | Pipecat 0.0.108 | OSS production voice framework; VAD, frame processing, transport abstraction |
| PSTN | Twilio Media Streams | Industry standard; mulaw 8kHz; works with any carrier |
| UI | Streamlit | Zero-config browser UI; native `st.audio_input()` for mic access |

---

## Latency profile

| Stage | Free-tier latency | Production target |
|---|---|---|
| Deepgram Nova-2 STT (streaming) | 250–400 ms | <200ms (dedicated) |
| Groq Llama 3.3 70B (TTFT) | 180–250 ms | <150ms |
| Deepgram Aura TTS (streaming first-byte) | 80–120 ms | <80ms |
| **End-to-end (first audio byte)** | **~600–900ms** | **<500ms** |

**TTS REST vs streaming:** The Streamlit demo uses Deepgram TTS via REST (full audio before playback)
because `st.audio()` requires complete bytes — adding ~2–3s. The Pipecat pipeline and Twilio server
use the streaming SDK, delivering the first audio chunk in ~100ms. A production deployment uses
streaming throughout and stays well under 500ms end-to-end.

---

## Escalation log format

```
WARNING [ESCALATION] call_sid=CA... priority=URGENT topic='frustrated caller,
        financial stress, long wait' latency_ms=198 call_duration_s=28.3
```

Structured for direct ingestion by a CRM webhook, Datadog log parser, or compliance dashboard.
Fields: `call_sid` (Twilio call ID), `priority` (normal/urgent), `topic` (LLM-classified),
`latency_ms` (end-to-end for that turn), `call_duration_s` (time from call start).

---

## Production hardening checklist

If deployed at scale for a regulated financial institution:

- **Guardrails** — every answer grounded in FAQ context; LLM never invents delivery times, fees, or account details
- **Prompt auditability** — system prompt in `prompts.py`, versioned and reviewable independently of application code
- **Compliance routing** — urgent escalations logged with full context; supervisors notified before SLA breach
- **Transcript storage** — full turn-by-turn transcript passed to human agent at handoff; stored for CFPB audit trail
- **PII handling** — account numbers and card details should be masked in logs (redaction middleware before log sink)
- **Retry/fallback** — STT failure → fallback prompt; LLM timeout → safe canned response + escalate
- **Rate limiting** — per-call token budget to prevent runaway LLM costs on adversarial inputs
- **Monitoring** — per-turn latency already logged; add p50/p95 alerting and escalation-rate anomaly detection
