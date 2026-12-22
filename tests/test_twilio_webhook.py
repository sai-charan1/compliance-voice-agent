"""
tests/test_twilio_webhook.py — drives the Twilio PSTN webhook with a fake Twilio client.

Deepgram (speech to text / text to speech) and Groq (LLM) are replaced with fakes, so
no API keys or network are needed. This exercises the real FastAPI routes, the Media
Stream message handling, the escalation path, and the audio sent back to Twilio.
It does not prove that Deepgram, Groq or Twilio accept these requests; that needs keys.
"""

import base64
import json
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import twilio_webhook as tw

CHUNK = base64.b64encode(b"\xff" * 16000).decode()  # 2 s of 8 kHz mulaw silence


def fake_llm(tool=None, content="Your transfer is on its way."):
    """Build a stand-in for the Groq chat completion response."""
    if tool:
        call = SimpleNamespace(function=SimpleNamespace(arguments=json.dumps(tool)))
        msg = SimpleNamespace(tool_calls=[call], content=None)
    else:
        msg = SimpleNamespace(tool_calls=None, content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeGroq:
    def __init__(self, response):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self._response = response

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._response


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(tw, "rest_transcribe", lambda audio: "where is my transfer")
    monkeypatch.setattr(tw, "tts_to_mulaw", lambda text: b"\x7f" * 800)
    return TestClient(tw.app)


def run_call(client, events):
    received = []
    with client.websocket_connect("/stream") as ws:
        for ev in events:
            ws.send_text(json.dumps(ev))
            if ev["event"] == "media":
                try:
                    received.append(ws.receive_json())
                except WebSocketDisconnect:  # server hung up after escalation
                    break
    return received


START = {"event": "start", "streamSid": "MZ123", "start": {"callSid": "CA456"}}
MEDIA = {"event": "media", "media": {"payload": CHUNK}}
STOP = {"event": "stop"}


def test_module_imports_without_api_keys():
    # The module is already imported without keys by this test file; keys must not be required.
    assert tw.app.title.endswith("Twilio PSTN")


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_twiml_points_stream_at_request_host(client):
    r = client.post("/twiml", headers={"host": "example.ngrok.app"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("application/xml")
    assert 'wss://example.ngrok.app/stream' in r.text
    assert "<Say" in r.text and "<Connect>" in r.text


def test_normal_turn_sends_audio_back_to_twilio(client, monkeypatch):
    fake = FakeGroq(fake_llm())
    monkeypatch.setattr(tw, "_groq_client", fake)
    out = run_call(client, [START, MEDIA, STOP])
    assert out, "no media message came back to Twilio"
    msg = out[0]
    assert msg["event"] == "media"
    assert msg["streamSid"] == "MZ123"
    assert base64.b64decode(msg["media"]["payload"]) == b"\x7f" * 800
    # The caller's words reached the LLM
    assert "where is my transfer" in fake.calls[0]["messages"][-1]["content"]


def test_escalation_replies_then_closes(client, monkeypatch):
    fake = FakeGroq(fake_llm(tool={"topic": "a card problem", "priority": "urgent"}))
    monkeypatch.setattr(tw, "_groq_client", fake)
    out = run_call(client, [START, MEDIA])
    assert out and out[0]["event"] == "media"
    # The server hung up after the handoff message
    with client.websocket_connect("/stream") as ws:
        ws.send_text(json.dumps(START))
        ws.send_text(json.dumps(MEDIA))
        ws.receive_json()
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_stt_failure_does_not_drop_the_call(client, monkeypatch):
    def boom(_):
        raise RuntimeError("deepgram down")

    monkeypatch.setattr(tw, "rest_transcribe", boom)
    monkeypatch.setattr(tw, "_groq_client", FakeGroq(fake_llm()))
    with client.websocket_connect("/stream") as ws:
        ws.send_text(json.dumps(START))
        ws.send_text(json.dumps(MEDIA))  # STT raises; the call must stay up
        ws.send_text(json.dumps(STOP))


def test_tts_requests_raw_mulaw_without_wav_header(monkeypatch):
    seen = {}

    def fake_post(url, **kw):
        seen["url"] = url
        return SimpleNamespace(status_code=200, content=b"\x00", text="")

    monkeypatch.setattr(tw.requests, "post", fake_post)
    assert tw.tts_to_mulaw("hi") == b"\x00"
    assert "encoding=mulaw" in seen["url"]
    assert "container=none" in seen["url"]


def test_get_groq_requires_key(monkeypatch):
    monkeypatch.setattr(tw, "_groq_client", None)
    monkeypatch.setattr(tw, "GROQ_KEY", "")
    with pytest.raises(RuntimeError):
        tw.get_groq()


class BrokenGroq(FakeGroq):
    def _create(self, **kwargs):
        raise TimeoutError("groq did not answer")


def test_llm_failure_hands_the_caller_to_a_person_instead_of_silence(client, monkeypatch):
    spoken = []
    monkeypatch.setattr(tw, "_groq_client", BrokenGroq(None))
    monkeypatch.setattr(tw, "tts_to_mulaw", lambda text: spoken.append(text) or b"\x7f" * 800)
    with client.websocket_connect("/stream") as ws:
        ws.send_text(json.dumps(START))
        ws.send_text(json.dumps(MEDIA))
        assert ws.receive_json()["event"] == "media"  # the caller hears something
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    assert "connect you with someone" in spoken[0]


@pytest.mark.parametrize("content", [None, "", "  "])
def test_empty_reply_is_a_handoff(monkeypatch, content):
    monkeypatch.setattr(tw, "_groq_client", FakeGroq(fake_llm(content=content)))
    result = tw.run_agent("where is my transfer", [])
    assert result["failed"] and result["priority"] == "urgent"


@pytest.mark.parametrize("tool", [{}, {"topic": None, "priority": "very"}, ["not", "a", "dict"]])
def test_bad_tool_arguments_still_hand_off(monkeypatch, tool):
    monkeypatch.setattr(tw, "_groq_client", FakeGroq(fake_llm(tool=tool or {"x": 1})))
    result = tw.run_agent("what are your fees", [])
    assert result["priority"] == "normal" and result["topic"] == "your question"


def test_truncated_tool_arguments_still_hand_off(monkeypatch):
    response = fake_llm(tool={"topic": "fees"})
    response.choices[0].message.tool_calls[0].function.arguments = '{"topic": "fe'
    monkeypatch.setattr(tw, "_groq_client", FakeGroq(response))
    assert tw.run_agent("what are your fees", [])["priority"] == "normal"


def test_llm_call_has_a_timeout(monkeypatch):
    fake = FakeGroq(fake_llm())
    monkeypatch.setattr(tw, "_groq_client", fake)
    tw.run_agent("where is my transfer", [])
    assert fake.calls[0]["timeout"] == tw.LLM_TIMEOUT_S
