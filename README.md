# Transfer Support Voice Agent

A voice and chat agent for "Where is my money?" questions. It answers six transfer-tracking FAQs from a small knowledge base and hands everything else to a human, with a higher priority when the caller sounds frustrated, has waited a long time, or mentions a dispute.

The company name is configuration, not code: set `COMPANY_NAME` and the greeting, system prompt, FAQ answers and UI all use it (default `Acme Pay`). The FAQ content is generic example material.

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py          # http://localhost:8501
python simulate.py            # terminal demo, no keys
```

Without `GROQ_API_KEY` the app starts in **demo mode**: rule-based replies, text only, using the same intent and urgency rules as `simulate.py`. With `GROQ_API_KEY` (LLM) and `DEEPGRAM_API_KEY` (speech) it runs the full pipeline.

| Variable | Purpose |
|---|---|
| `COMPANY_NAME` | Name used in prompts, answers and UI (default `Acme Pay`) |
| `GROQ_API_KEY` | LLM (Llama 3.3 70B on Groq) |
| `DEEPGRAM_API_KEY` | Speech to text and text to speech |
| `TWILIO_*`, `NGROK_URL` | Phone-call mode only, see `.env.example` |

## Interfaces

| Interface | File | Use |
|---|---|---|
| Browser chat and mic | `app.py` | Quickest way to try it (demo mode needs no keys) |
| Real-time pipeline | `bot.py` + `run.py` | Pipecat over WebSocket |
| Phone call | `twilio_webhook.py` | Twilio Media Streams, mulaw 8 kHz |

## How a turn works

```
speech or text -> (Deepgram STT) -> keyword-retrieved FAQ text added to the message
  -> LLM with tools: answer from the FAQ, or call escalate_to_human(topic, priority)
  -> reply (Deepgram TTS) or hand-off with priority normal / urgent
```

- **Escalation is a function call**, so paraphrases like "how much are you charging me?" are routed by the model instead of a keyword list.
- **Urgency overrides scope.** A frustrated caller asking an in-scope question is escalated as urgent. Signals: frustration, long waits, threats to dispute or complain, financial stress, repeat contact.
- **FAQ text is injected per turn** (keyword scoring in `knowledge.py`) instead of putting everything in the system prompt. Swapping in vector search later does not change the agent code.
- **`prompts.py` is kept separate** so a change to escalation behaviour shows up as its own reviewable diff.
- **Escalation logs** carry `call_sid`, `priority`, `topic`, `latency_ms` and `call_duration_s` in the phone mode.

Covered topics: check transfer status, arrival time, "complete but not arrived", delays, proof of payment, banking partner reference number. Anything else (rates, fees, cards, accounts) escalates.

## Tests

```bash
pip install -r requirements.txt pytest ruff
pytest -q        # 86 tests, no API keys
```

What they cover: FAQ retrieval, the rule-based intent classifier and urgency detector in `simulate.py`, brand configuration (including a check that no third-party brand name is left in the source), the Streamlit app run headlessly in demo mode (greeting, in-scope answer, escalation, and HTML escaping of chat text), and the Twilio phone server.

The phone-server tests (`tests/test_twilio_webhook.py`) drive the real FastAPI routes with a fake Twilio client: the `/twiml` response, the `/stream` Media Stream handshake, a full caller turn (audio in, transcript to the LLM, mulaw audio back with the right `streamSid`), the escalation hang-up, an STT failure that must not drop the call, and a model that fails, times out or returns nothing usable, which must hand the caller to a person. Deepgram and Groq are replaced with fakes in those tests. The Pipecat pipeline in `bot.py` was also constructed by hand with placeholder keys to confirm the processors link together; that check is not part of the suite.

## Routing evaluation

60 hand-written caller messages, 20 for each correct outcome: answer from the FAQ, hand off, or hand off as urgent. They were committed before any version of the agent was run on them.

```bash
python -m evals.run --backend rules                      # no keys
GROQ_API_KEY=... python -m evals.run --backend llm --write   # the phone agent itself
```

| | Keyword rules (demo mode) | LLM agent |
|---|---|---|
| Routed correctly | 25/60 | not measured yet |
| Urgent callers caught | 4/20 | not measured yet |
| Calm callers wrongly marked urgent | 0/40 | not measured yet |

The rules miss most urgent callers because people rarely use the listed words: "I'm going to lose my flat if this money doesn't land today" contains none of them. That is why the phone agent lets the model decide. The messages are written by one person and are single turns, so treat the result as a comparison between versions, not as accuracy on real calls.

## When the model fails

The language model gets 8 seconds and no retry. If it fails, times out or returns nothing usable, the caller hears an apology and is handed to a person as urgent. Before this, the caller heard silence.

## Known limits

- **Run with real services by the author on 12 December 2026:** a voice question through Deepgram and the Groq model, and a real phone call through Twilio including the escalation hang-up. The automated tests still use fakes for those services (so CI needs no keys), and no latency or accuracy figures were recorded from these runs.
- **The tests check routing logic, not model behavior.** They show the intended routing; they do not show how the model words its replies.
- **Phone mode transcribes in about 2 second chunks** through Deepgram's REST endpoint, so a sentence can be split across two turns. Streaming transcription is the natural next step.
- **No latency figures are published here.** Latency is measured per turn at runtime and shown in the UI, but nothing from a production run is claimed.
- FAQ retrieval is keyword matching over six entries, so it does not scale to a large knowledge base without a vector or hybrid search.
- Demo-mode replies are rule-based and short.

## Layout

```
app.py              Streamlit UI
bot.py, run.py      Pipecat real-time pipeline
twilio_webhook.py   FastAPI phone-call server
config.py           COMPANY_NAME setting
knowledge.py        FAQs + retrieval
prompts.py          system prompt and greeting
simulate.py         rule-based demo engine and terminal demo
tests/              pytest suite
```

MIT [LICENSE](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) and [DEMO.md](DEMO.md).
