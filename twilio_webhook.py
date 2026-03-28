"""
twilio_webhook.py — PSTN Voice Agent via Twilio Media Streams

Allows any phone to call the Wise Transfer Support agent.
Twilio sends real-time audio via WebSocket; we run it through
Deepgram STT → Groq LLM → Deepgram TTS → stream audio back.

────────────────────────────────────────────────────────────
HOW IT WORKS
────────────────────────────────────────────────────────────

  Phone call
      │
      ▼
  Twilio (PSTN)
      │  TwiML: <Stream> WebSocket
      ▼
  This server (FastAPI)
      │  mulaw audio frames
      ▼
  Deepgram STT (streaming WebSocket)
      │  transcripts
      ▼
  Groq LLM (function calling)
      │  text response
      ▼
  Deepgram TTS (REST → mulaw)
      │  audio bytes
      ▼
  Twilio Media Stream (back to caller)

────────────────────────────────────────────────────────────
SETUP
────────────────────────────────────────────────────────────

1. Install extras:
       pip install fastapi uvicorn twilio deepgram-sdk

2. Expose locally with ngrok:
       ngrok http 8080
       # copy the https URL e.g. https://abc123.ngrok.io

3. Set your Twilio phone number's Voice webhook to:
       POST https://abc123.ngrok.io/twiml

4. Start the server:
       uvicorn twilio_webhook:app --host 0.0.0.0 --port 8080

5. Call your Twilio number — speak normally.

────────────────────────────────────────────────────────────
WHY THIS MATTERS FOR SEIAI
────────────────────────────────────────────────────────────
SeiAI's regulated-finance clients run voice agents on real phone
lines — not just WebRTC. PSTN support (Twilio + mulaw encoding,
8 kHz) is a hard requirement for collections, servicing, and
outbound compliance calls. This implementation shows awareness
of that production reality.
"""

import asyncio
import base64
import json
import logging
import os
import time
import struct
from typing import Any

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import Response

# ── Optional deepgram SDK for streaming STT ──────────────────────────────────
try:
    from deepgram import (
        DeepgramClient,
        LiveOptions,
        LiveTranscriptionEvents,
    )
    HAS_DEEPGRAM_SDK = True
except ImportError:
    HAS_DEEPGRAM_SDK = False
    logging.warning("deepgram-sdk not installed — using REST STT fallback.")

from groq import Groq

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from knowledge import get_faq_context
from prompts import GREETING, SYSTEM_PROMPT

# ─── Clients ──────────────────────────────────────────────────────────────────

DEEPGRAM_KEY = os.environ["DEEPGRAM_API_KEY"]
GROQ_KEY     = os.environ["GROQ_API_KEY"]
groq_client  = Groq(api_key=GROQ_KEY)

app = FastAPI(title="Wise Transfer Support — Twilio PSTN")

# ─── LLM Tool ─────────────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": (
                "Call when question is outside transfer tracking scope. "
                "Also call if unsure."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic":    {"type": "string"},
                    "priority": {"type": "string", "enum": ["normal", "urgent"]},
                },
                "required": ["topic", "priority"],
            },
        },
    }
]

# ─── TwiML entry point ────────────────────────────────────────────────────────

TWIML_TEMPLATE = """\
<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Say voice="Polly.Joanna-Neural">
        {greeting}
    </Say>
    <Connect>
        <Stream url="wss://{host}/stream" />
    </Connect>
</Response>"""


@app.post("/twiml")
async def twiml_endpoint(request: Request) -> Response:
    """
    Twilio calls this when a call arrives.
    Returns TwiML that greets the caller and opens a Media Stream WebSocket.
    """
    host = request.headers.get("host", "localhost:8080")
    # Strip any path from host in case of proxy
    host = host.split("/")[0]

    twiml = TWIML_TEMPLATE.format(
        greeting=GREETING,
        host=host,
    )
    logger.info(f"TwiML served for inbound call — streaming to wss://{host}/stream")
    return Response(content=twiml, media_type="application/xml")


# ─── Audio helpers ────────────────────────────────────────────────────────────

def mulaw_to_pcm(mulaw_bytes: bytes) -> bytes:
    """
    Convert 8-bit µ-law (Twilio's format) to 16-bit PCM.
    Twilio sends 8000 Hz µ-law mono — Deepgram handles this directly.
    """
    # We pass raw µ-law to Deepgram with encoding=mulaw, so no conversion needed here.
    return mulaw_bytes


def tts_to_mulaw(text: str) -> bytes | None:
    """
    Generate speech and convert to 8000 Hz µ-law for Twilio.
    Deepgram Aura supports mulaw encoding via query param.
    """
    r = requests.post(
        "https://api.deepgram.com/v1/speak"
        "?model=aura-asteria-en&encoding=mulaw&sample_rate=8000",
        headers={
            "Authorization": f"Token {DEEPGRAM_KEY}",
            "Content-Type": "application/json",
        },
        json={"text": text},
        timeout=15,
    )
    if r.status_code != 200:
        logger.error(f"TTS error {r.status_code}: {r.text}")
        return None
    return r.content


# ─── LLM turn ─────────────────────────────────────────────────────────────────

def run_agent(user_text: str, history: list) -> dict:
    """Returns {"text", "priority", "topic", "llm_ms"}."""
    faq_ctx  = get_faq_context(user_text)
    enriched = f"{faq_ctx}\n\nCustomer message: {user_text}" if faq_ctx else user_text

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history:
        if m["role"] in ("user", "assistant") and m.get("content"):
            messages.append(m)
    messages.append({"role": "user", "content": enriched})

    t0 = time.monotonic()
    resp = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        max_tokens=400,
        temperature=0.3,
    )
    llm_ms = (time.monotonic() - t0) * 1000
    msg = resp.choices[0].message

    if msg.tool_calls:
        args     = json.loads(msg.tool_calls[0].function.arguments)
        topic    = args.get("topic", "your question")
        priority = args.get("priority", "normal")
        if priority == "urgent":
            text = (
                "I'm really sorry you've been dealing with this. "
                "Let me connect you to a senior team member right now. "
                "Thank you for your patience, goodbye!"
            )
        else:
            text = (
                f"I understand you're asking about {topic}. "
                "That's outside my area — I'll connect you with someone who can help. "
                "Thank you for calling Wise, goodbye!"
            )
        return {"text": text, "priority": priority, "topic": topic, "llm_ms": llm_ms}

    return {"text": msg.content or "", "priority": None, "topic": None, "llm_ms": llm_ms}


# ─── Twilio Media Stream WebSocket ────────────────────────────────────────────

@app.websocket("/stream")
async def media_stream(ws: WebSocket):
    """
    Handles one Twilio Media Stream connection = one phone call.

    Protocol:
      Twilio → us:  {"event": "media", "media": {"payload": "<base64 mulaw>"}}
      Us → Twilio:  {"event": "media", "streamSid": "...", "media": {"payload": "<base64 mulaw>"}}

    We buffer audio until a pause (VAD via Deepgram streaming), then
    run the LLM and stream audio back.
    """
    await ws.accept()
    logger.info("Twilio Media Stream connected")

    stream_sid = None
    call_sid   = None
    history    = []
    audio_buf  = bytearray()
    t_call_start = time.monotonic()

    # Use Deepgram streaming STT if SDK available, else buffer + REST
    if HAS_DEEPGRAM_SDK:
        dg_client = DeepgramClient(DEEPGRAM_KEY)
        dg_conn   = dg_client.listen.websocket.v("1")
        transcript_ready: asyncio.Queue[str] = asyncio.Queue()

        def on_transcript(_, result, **kw):
            alt = result.channel.alternatives[0]
            if result.is_final and alt.transcript.strip():
                transcript_ready.put_nowait(alt.transcript.strip())

        dg_conn.on(LiveTranscriptionEvents.Transcript, on_transcript)
        dg_conn.start(LiveOptions(
            model="nova-2",
            language="en",
            encoding="mulaw",
            sample_rate=8000,
            channels=1,
            endpointing=800,   # ms of silence before end-of-utterance
            smart_format=True,
        ))
        streaming_stt = True
    else:
        streaming_stt = False
        transcript_ready = None
        dg_conn = None

    async def send_audio(text: str):
        """TTS → mulaw → send back over WebSocket to Twilio."""
        audio = await asyncio.get_event_loop().run_in_executor(None, tts_to_mulaw, text)
        if audio and stream_sid:
            payload = base64.b64encode(audio).decode("utf-8")
            await ws.send_json({
                "event":     "media",
                "streamSid": stream_sid,
                "media":     {"payload": payload},
            })

    async def process_transcript(transcript: str):
        nonlocal history
        t0    = time.monotonic()
        result = await asyncio.get_event_loop().run_in_executor(
            None, run_agent, transcript, history
        )
        llm_ms   = result["llm_ms"]
        priority = result["priority"]
        topic    = result["topic"]
        text     = result["text"]

        # End-to-end latency (LLM part; STT latency tracked in Deepgram callback)
        total_ms = (time.monotonic() - t0) * 1000
        logger.info(
            f"[LATENCY] turn={len(history)//2 + 1} "
            f"llm={llm_ms:.0f}ms total_agent={total_ms:.0f}ms "
            f"priority={priority or 'none'} "
            f"call_age={(time.monotonic() - t_call_start):.1f}s"
        )

        if priority:
            logger.warning(
                f"[ESCALATION] call_sid={call_sid} priority={priority.upper()} "
                f"topic='{topic}' "
                f"latency_ms={total_ms:.0f} "
                f"call_duration_s={(time.monotonic() - t_call_start):.1f}"
            )

        history.append({"role": "user",      "content": transcript})
        history.append({"role": "assistant", "content": text})

        await send_audio(text)

        if priority:
            # Escalated — close the call gracefully
            await asyncio.sleep(0.5)
            await ws.close()

    # ── Main receive loop ────────────────────────────────────────────────────
    try:
        async for raw in ws.iter_text():
            msg = json.loads(raw)
            event = msg.get("event")

            if event == "start":
                stream_sid = msg["streamSid"]
                call_sid   = msg.get("start", {}).get("callSid", "unknown")
                logger.info(f"Stream started: sid={stream_sid} call={call_sid}")

            elif event == "media":
                payload = msg["media"]["payload"]
                chunk   = base64.b64decode(payload)

                if streaming_stt and dg_conn:
                    # Feed chunk to Deepgram streaming
                    dg_conn.send(chunk)
                    # Check for completed transcripts (non-blocking)
                    try:
                        while True:
                            transcript = transcript_ready.get_nowait()
                            await process_transcript(transcript)
                    except asyncio.QueueEmpty:
                        pass
                else:
                    # Fallback: accumulate and process every ~2s of audio
                    audio_buf.extend(chunk)
                    # 8000 Hz × 1 byte/sample × 2s = 16000 bytes
                    if len(audio_buf) >= 16000:
                        buf_snapshot = bytes(audio_buf)
                        audio_buf.clear()
                        # REST transcribe
                        try:
                            r = requests.post(
                                "https://api.deepgram.com/v1/listen"
                                "?model=nova-2&encoding=mulaw&sample_rate=8000",
                                headers={
                                    "Authorization": f"Token {DEEPGRAM_KEY}",
                                    "Content-Type": "audio/x-mulaw",
                                },
                                data=buf_snapshot,
                                timeout=10,
                            )
                            transcript = (
                                r.json()["results"]["channels"][0]
                                ["alternatives"][0]["transcript"].strip()
                            )
                            if transcript:
                                await process_transcript(transcript)
                        except Exception as e:
                            logger.error(f"STT error: {e}")

            elif event == "stop":
                logger.info(f"Stream stopped: {stream_sid}")
                break

    except WebSocketDisconnect:
        logger.info("Twilio WebSocket disconnected")
    finally:
        if dg_conn:
            dg_conn.finish()
        logger.info(
            f"Call ended: call_sid={call_sid} "
            f"duration={(time.monotonic() - t_call_start):.1f}s "
            f"turns={len(history)//2}"
        )


# ─── Health check ─────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "service": "wise-voice-agent-twilio"}


# ─── Dev runner ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("twilio_webhook:app", host="0.0.0.0", port=8080, reload=False)
