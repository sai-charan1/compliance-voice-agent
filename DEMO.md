# Demo script

> Three layers: terminal logic with no keys, the browser app, and a phone call.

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

    INFO:  [LATENCY] turn=1 llm=...ms total_agent=...ms call_age=...s
    WARNING: [ESCALATION] call_sid=CA... priority=URGENT topic='financial stress'
             latency_ms=... call_duration_s=...

mulaw 8kHz, Deepgram streaming SDK, structured logs (this section needs real keys and a phone number; it was not run in the build environment).

---

## Test suite

```bash
pytest tests/ -v
# 65 tests, no API keys required
```

| Class | Tests | Covers |
|---|---|---|
| TestFAQRetrieval | 14 | All 6 FAQs, case insensitivity, typos, edge cases |
| TestIntentClassifier | 14 | Greeting, in-scope, out-of-scope, farewell, ordering |
| TestUrgencyDetection | 10 | All urgency signal categories + normal baselines |
| TestAgentResponseRouting | 12 | Full routing including urgent-in-scope escalation |
| TestMultiTurnScenarios | 4 | End-to-end caller journeys across multiple turns |
| test_branding_and_ui | 6 | Company-name config, no stray brand names, headless run of the app, HTML escaping |

---

