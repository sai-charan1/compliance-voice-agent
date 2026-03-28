# Demo Script — Wise Transfer Support Voice Agent

> **Audience:** SeiAI hiring team
> **Goal:** Show the three layers — zero-dependency logic, browser UI, PSTN phone call

---

## Section 1 — Terminal demo (no API keys, 60 sec)

```bash
python simulate.py
```

**Scenario A — in-scope FAQ:**

    You: my transfer says complete but the money hasn't arrived
         [intent: in_scope | urgency: normal]
    Agent: 'Complete' means we've sent the money to your recipient's bank...

**Scenario B — out-of-scope (normal escalation):**

    You: what is the exchange rate for USD to EUR?
         [intent: out_of_scope | urgency: normal]
    Agent: That's outside my area — let me connect you with someone who can help...
    -- ESCALATION -- Priority: NORMAL

**Scenario C — urgent escalation (key differentiator):**

    You: I've been waiting 8 days, this is unacceptable
         [intent: in_scope | urgency: urgent (matched: 'unacceptable')]
    Agent: I can hear that this is really stressful...
    == URGENT ESCALATION == Priority: URGENT <- route to senior agent

The same in-scope message gets escalated because it carries urgency signals.
This mirrors the LLM's escalate_to_human(priority='urgent') in production.

---

## Section 2 — Streamlit UI (API keys needed, 2 min)

```bash
streamlit run app.py
# open http://localhost:8501
```

### 2a — Single-turn FAQ (text input)

| Message | Expected |
|---|---|
| when will my money arrive? | FAQ answer, latency chip appears |
| what is the exchange rate? | yellow ESCALATED badge |
| I've been waiting 8 days, I need this for rent | red URGENT ESCALATION badge |

After each turn: latency chip shows STT/LLM/TTS breakdown; sidebar updates averages.

### 2b — Multi-turn conversation (context carries across turns)

Type these without clearing:

    Turn 1: "hi, I sent money yesterday"
    Turn 2: "it says the transfer is complete"
    Turn 3: "but my sister says she hasn't received anything"

Agent walks through the "complete but not arrived" FAQ across turns — conversation
history is passed to the LLM each call. Then add urgency:

    Turn 4: "I've called before and no one helped, this is ridiculous"

Triggers URGENT escalation even though the topic is in-scope — urgency layer
overrides FAQ layer, same as the LLM does in production.

### 2c — Voice input

1. Click "Speak your question" in the sidebar
2. Say: "when will my money arrive?"
3. Click Stop — sidebar shows "Heard: when will my money arrive?" with STT latency
4. Agent speaks the answer back (audio auto-plays)

---

## Section 3 — Twilio PSTN (real phone, 2 min setup)

```bash
pip install fastapi uvicorn deepgram-sdk twilio
ngrok http 8080
# Set Twilio number Voice webhook to POST https://<ngrok-url>/twiml
uvicorn twilio_webhook:app --host 0.0.0.0 --port 8080
```

Call your Twilio number. Server logs:

    INFO:  [LATENCY] turn=1 llm=203ms total_agent=241ms call_age=4.2s
    WARNING: [ESCALATION] call_sid=CA... priority=URGENT topic='financial stress'
             latency_ms=198 call_duration_s=22.4

mulaw 8kHz, Deepgram streaming SDK, structured logs ready for CRM webhook.

---

## Test suite

```bash
pytest tests/ -v
# 59 tests, 0 failures, no API keys required, runs in < 1s
```

| Class | Tests | Covers |
|---|---|---|
| TestFAQRetrieval | 14 | All 6 FAQs, case insensitivity, typos, edge cases |
| TestIntentClassifier | 14 | Greeting, in-scope, out-of-scope, farewell, ordering |
| TestUrgencyDetection | 10 | All urgency signal categories + normal baselines |
| TestAgentResponseRouting | 12 | Full routing including urgent-in-scope escalation |
| TestMultiTurnScenarios | 4 | End-to-end caller journeys across multiple turns |

---

## What makes this stand out

| Feature | Most submissions | This submission |
|---|---|---|
| Escalation trigger | Keyword list | LLM function call (escalate_to_human) |
| Urgency routing | No | Yes — priority=urgent for at-risk callers |
| Latency visibility | No | Per-turn STT/LLM/TTS + sidebar dashboard |
| PSTN support | No | Twilio Media Streams, mulaw 8kHz |
| Compliance logging | No | Structured events with call_sid + duration |
| Test suite | No | 59 pytest tests, no API keys required |
| Production framework | No | Pipecat 0.0.108 real-time pipeline (bot.py) |
| Multi-turn context | No | Full history passed to LLM each turn |
| FAQ injection | Static prompt | Per-turn keyword retrieval (lightweight RAG) |
