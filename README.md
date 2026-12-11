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
pytest -q        # 65 tests, no API keys
```

What they cover: FAQ retrieval, the rule-based intent classifier and urgency detector in `simulate.py`, brand configuration (including a check that no third-party brand name is left in the source), and the Streamlit app run headlessly in demo mode (greeting, in-scope answer, escalation, and HTML escaping of chat text).

## Known limits

- **The LLM, Deepgram and Twilio paths were not run end to end in the environment this was built in** (no API keys, no phone number). They follow each vendor's documented interface but have no automated tests here.
- **The tests exercise the rule-based demo logic, not the LLM.** They show the intended routing; they do not prove the model follows it.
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
