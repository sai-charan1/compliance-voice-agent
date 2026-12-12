"""
app.py — Transfer Support Voice Agent  (Streamlit UI)

    streamlit run app.py

Two input modes:
  • Voice  — sidebar microphone → Deepgram STT → agent
  • Text   — chat bar (always works, great for demos)

Agent logic: FAQ context injection, Groq LLM function-calling,
urgency-aware escalation. Latency is measured and displayed for
every turn so reviewers can see real performance numbers.
"""

import html
import json
import os
import time

import requests
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from config import COMPANY
from knowledge import get_faq_context
from prompts import GREETING, SYSTEM_PROMPT

load_dotenv()

# ─── Clients (cached so they survive reruns) ──────────────────────────────────

@st.cache_resource
def get_groq():
    return Groq(api_key=os.environ["GROQ_API_KEY"])

DEEPGRAM_KEY = os.environ.get("DEEPGRAM_API_KEY", "")
# Without a Groq key the app runs in demo mode: the same intent and urgency rules as
# simulate.py, no LLM, no voice. Add GROQ_API_KEY (and DEEPGRAM_API_KEY for voice) for the full pipeline.
DEMO_MODE = not os.environ.get("GROQ_API_KEY")

# ─── LLM Tool ─────────────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": (
                "Call this ONLY when the customer asks about something that is "
                "clearly outside transfer tracking — for example: exchange rates, "
                "fees, debit/credit cards, opening or closing an account, identity "
                "verification, investments, or any topic not in the FAQ list. "
                "Do NOT call this for questions about transfer status, arrival time, "
                "delayed transfers, proof of payment, or 'where is my money' — those "
                "are in-scope and must be answered using the FAQ context provided."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Brief description of what the customer asked about.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["normal", "urgent"],
                        "description": (
                            "Set to 'urgent' if the customer is frustrated, mentions "
                            "waiting many days, raises a dispute or complaint, or "
                            "has financial stress. Otherwise 'normal'."
                        ),
                    },
                },
                "required": ["topic", "priority"],
            },
        },
    }
]

# ─── Deepgram STT ─────────────────────────────────────────────────────────────

def transcribe(audio_bytes: bytes) -> tuple[str, float]:
    """Returns (transcript, latency_ms)."""
    if len(audio_bytes) < 500:
        return "", 0.0
    t0 = time.monotonic()
    r = requests.post(
        "https://api.deepgram.com/v1/listen"
        "?model=nova-2&smart_format=true&language=en",
        headers={
            "Authorization": f"Token {DEEPGRAM_KEY}",
            "Content-Type": "audio/wav",
        },
        data=audio_bytes,
        timeout=20,
    )
    r.raise_for_status()
    ms = (time.monotonic() - t0) * 1000
    text = (
        r.json()["results"]["channels"][0]["alternatives"][0]["transcript"].strip()
    )
    return text, ms

# ─── Deepgram TTS ─────────────────────────────────────────────────────────────

def speak(text: str) -> tuple[bytes | None, float]:
    """Returns (mp3_bytes, latency_ms)."""
    if not text or not DEEPGRAM_KEY:
        return None, 0.0
    t0 = time.monotonic()
    r = requests.post(
        "https://api.deepgram.com/v1/speak?model=aura-asteria-en",
        headers={
            "Authorization": f"Token {DEEPGRAM_KEY}",
            "Content-Type": "application/json",
        },
        json={"text": text},
        timeout=20,
    )
    r.raise_for_status()
    ms = (time.monotonic() - t0) * 1000
    return r.content, ms

# ─── Agent turn ───────────────────────────────────────────────────────────────

def demo_turn(user_text: str) -> dict:
    """Rule-based turn used when no LLM key is configured."""
    from simulate import agent_response, classify

    t0 = time.monotonic()
    intent = classify(user_text)
    text, _end, priority = agent_response(user_text, intent)
    if priority is None and intent == "out_of_scope":
        priority = "normal"
    return {"text": text, "priority": priority, "topic": intent.replace("_", " "), "llm_ms": (time.monotonic() - t0) * 1000}


def agent_turn(user_text: str, history: list) -> dict:
    """One LLM turn. Returns dict with keys: text, priority, topic, llm_ms"""
    if DEMO_MODE:
        return demo_turn(user_text)
    faq_ctx  = get_faq_context(user_text)
    enriched = f"{faq_ctx}\n\nCustomer message: {user_text}" if faq_ctx else user_text

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in history:
        if m["role"] in ("user", "assistant") and m.get("content"):
            messages.append({"role": m["role"], "content": m["content"]})
    messages.append({"role": "user", "content": enriched})

    t0 = time.monotonic()
    resp = get_groq().chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        max_tokens=512,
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
                "Let me connect you with a senior team member right now — "
                "they'll have the full context of our conversation. "
                "Thank you for your patience, goodbye!"
            )
        else:
            text = (
                f"I understand you're asking about {topic}. "
                "That's outside my area — I specialise in transfer tracking. "
                "Let me connect you with someone who can help. "
                f"Thank you for calling {COMPANY}, goodbye!"
            )
        return {"text": text, "priority": priority, "topic": topic, "llm_ms": llm_ms}

    return {"text": msg.content or "", "priority": None, "topic": None, "llm_ms": llm_ms}

# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title=f"{COMPANY} · Transfer Support",
    page_icon="🌿",
    layout="wide",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ── Global reset ── */
* { font-family: 'Inter', sans-serif !important; box-sizing: border-box; }

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stDecoration"] { display: none; }
.stDeployButton { display: none; }

/* ── Page background ── */
[data-testid="stAppViewContainer"] {
    background: #F0F4F8;
}
[data-testid="stAppViewContainer"] > .main {
    background: #F0F4F8;
    padding: 0 !important;
}
.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0D1F3C !important;
    border-right: 1px solid #1a3057;
}
[data-testid="stSidebar"] * { color: #E2EAF4 !important; }
[data-testid="stSidebar"] .stMarkdown h2 {
    font-size: 13px !important;
    font-weight: 600 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: #6B8CAE !important;
    margin: 0 0 10px !important;
}
[data-testid="stSidebar"] .stButton > button {
    background: #1a3057 !important;
    border: 1px solid #2a4a77 !important;
    color: #93B4D4 !important;
    border-radius: 8px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    padding: 8px 0 !important;
    transition: all 0.2s !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: #2a4a77 !important;
    color: #fff !important;
}
[data-testid="stSidebar"] [data-testid="stMetric"] {
    background: #132848 !important;
    border-radius: 10px !important;
    padding: 10px 14px !important;
    border: 1px solid #1e3d6b !important;
}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    font-size: 22px !important;
    font-weight: 700 !important;
    color: #37D17E !important;
}
[data-testid="stSidebar"] [data-testid="stMetricLabel"] {
    font-size: 11px !important;
    color: #6B8CAE !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
[data-testid="stSidebar"] hr { border-color: #1a3057 !important; }

/* ── Chat container ── */
.chat-wrap {
    display: flex;
    flex-direction: column;
    gap: 0;
    padding: 24px 32px 180px;
    max-width: 860px;
    margin: 0 auto;
}

/* ── Message rows ── */
.msg-row {
    display: flex;
    align-items: flex-end;
    gap: 10px;
    margin-bottom: 16px;
}
.msg-row.user  { flex-direction: row-reverse; }
.msg-row.agent { flex-direction: row; }

/* Avatars */
.avatar {
    width: 34px; height: 34px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 16px; flex-shrink: 0;
}
.avatar.agent { background: #0D1F3C; }
.avatar.user  { background: #37D17E; }

/* Bubbles */
.bubble {
    max-width: 72%;
    padding: 13px 17px;
    border-radius: 18px;
    font-size: 14.5px;
    line-height: 1.55;
    box-shadow: 0 1px 4px rgba(0,0,0,0.08);
}
.bubble.agent {
    background: #ffffff;
    border-bottom-left-radius: 4px;
    color: #1a2942;
}
.bubble.user {
    background: #0D1F3C;
    border-bottom-right-radius: 4px;
    color: #ffffff;
}

/* Badges */
.badge {
    display: flex; align-items: center; gap: 8px;
    padding: 9px 14px;
    border-radius: 10px;
    font-size: 13px; font-weight: 500;
    margin-top: 8px;
    max-width: 72%;
    margin-left: 44px;
}
.badge.urgent {
    background: #FFF0F0;
    border: 1px solid #FECACA;
    color: #991B1B;
}
.badge.normal {
    background: #FFFBEB;
    border: 1px solid #FDE68A;
    color: #92400E;
}
.badge .dot {
    width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0;
}
.badge.urgent .dot { background: #EF4444; }
.badge.normal .dot { background: #F59E0B; }

/* Latency chip */
.lat-chip {
    display: inline-flex; align-items: center; gap: 6px;
    background: #F0FDF4;
    border: 1px solid #BBF7D0;
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 11px; font-weight: 500;
    color: #166534;
    margin-top: 6px;
    margin-left: 44px;
    font-family: 'JetBrains Mono', 'Courier New', monospace !important;
}
.lat-chip span { color: #15803D; font-weight: 600; }

/* Audio player compact */
.audio-wrap {
    margin-top: 6px; margin-left: 44px;
}
.audio-wrap audio {
    height: 32px !important;
    border-radius: 20px !important;
}

/* Heard transcript bubble */
.heard-box {
    background: #EEF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 10px;
    padding: 8px 12px;
    font-size: 13px;
    color: #1E40AF;
    margin-top: 6px;
}
.heard-box span { font-weight: 600; }

/* Metric card in sidebar */
.metric-row { display: flex; gap: 8px; margin-bottom: 8px; }
.metric-card {
    flex: 1;
    background: #132848;
    border: 1px solid #1e3d6b;
    border-radius: 10px;
    padding: 10px 12px;
    text-align: center;
}
.metric-card .val {
    font-size: 18px; font-weight: 700; color: #37D17E;
    display: block;
}
.metric-card .lbl {
    font-size: 10px; color: #6B8CAE;
    text-transform: uppercase; letter-spacing: 0.06em;
    display: block; margin-top: 2px;
}

/* Status dot */
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:.4} }
.status-dot {
    display: inline-block;
    width: 7px; height: 7px;
    background: #37D17E;
    border-radius: 50%;
    margin-right: 6px;
    animation: pulse 2s infinite;
}
</style>
""", unsafe_allow_html=True)

# ─── Session state ────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": GREETING}]
if "latencies" not in st.session_state:
    st.session_state.latencies = []
if "turn" not in st.session_state:
    st.session_state.turn = 0

# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    if DEMO_MODE:
        st.markdown(
            '<div style="background:#16335f;color:#dbe7ff;padding:10px 12px;border-radius:8px;font-size:13px;">'
            "Demo mode: rule-based replies, text only. Set GROQ_API_KEY (and DEEPGRAM_API_KEY for voice) "
            "to use the full LLM and voice pipeline.</div>",
            unsafe_allow_html=True,
        )
    # Brand
    st.markdown("""
    <div style="padding: 20px 4px 16px; border-bottom: 1px solid #1a3057; margin-bottom: 20px;">
        <div style="font-size:22px; font-weight:800; color:#fff; letter-spacing:-0.5px;">
            ◆ __COMPANY__
        </div>
        <div style="font-size:12px; color:#6B8CAE; margin-top:3px;">
            Transfer Support · AI Agent
        </div>
        <div style="margin-top:10px; font-size:12px; color:#3B9E6A;">
            <span class="status-dot"></span>Agent Online
        </div>
    </div>
    """.replace("__COMPANY__", html.escape(COMPANY)), unsafe_allow_html=True)

    # Voice input
    st.markdown("## 🎤 Voice Input")
    st.caption("Record → Stop → auto-sends")

    audio_value = st.audio_input(
        "Speak your question",
        sample_rate=16000,
        key="mic",
    )

    if audio_value is not None:
        audio_bytes = audio_value.read()
        audio_hash  = hash(audio_bytes)
        if st.session_state.get("_last_audio") != audio_hash and len(audio_bytes) > 500:
            st.session_state["_last_audio"] = audio_hash
            with st.spinner("Transcribing…"):
                try:
                    transcript, stt_ms = transcribe(audio_bytes)
                except Exception as e:  # noqa: BLE001 - show any STT failure in the UI
                    st.error(f"STT error: {e}")
                    transcript, stt_ms = "", 0.0
            if transcript:
                st.markdown(
                    f'<div class="heard-box"><span>Heard:</span> "{transcript}"</div>',
                    unsafe_allow_html=True,
                )
                st.session_state["_voice_text"]   = transcript
                st.session_state["_voice_stt_ms"] = stt_ms
                st.rerun()
            else:
                st.warning("No speech detected — try again.")

    st.markdown("<div style='margin:18px 0 10px;border-top:1px solid #1a3057'></div>", unsafe_allow_html=True)

    # Latency dashboard
    st.markdown("## ⚡ Latency")
    if st.session_state.latencies:
        lats      = st.session_state.latencies
        avg_total = sum(x["total_ms"] for x in lats) / len(lats)
        avg_stt   = sum(x["stt_ms"]   for x in lats) / len(lats)
        avg_llm   = sum(x["llm_ms"]   for x in lats) / len(lats)
        avg_tts   = sum(x["tts_ms"]   for x in lats) / len(lats)
        n_esc     = sum(1 for x in lats if x["escalated"])

        st.markdown(
            f"""
            <div class="metric-card" style="margin-bottom:8px;text-align:left;padding:12px 16px;">
                <span class="val" style="font-size:26px">{avg_total:.0f}<span style="font-size:13px;color:#6B8CAE"> ms</span></span>
                <span class="lbl">avg end-to-end</span>
            </div>
            <div class="metric-row">
                <div class="metric-card"><span class="val">{avg_stt:.0f}</span><span class="lbl">STT ms</span></div>
                <div class="metric-card"><span class="val">{avg_llm:.0f}</span><span class="lbl">LLM ms</span></div>
            </div>
            <div class="metric-row">
                <div class="metric-card"><span class="val">{avg_tts:.0f}</span><span class="lbl">TTS ms</span></div>
                <div class="metric-card"><span class="val" style="color:{'#EF4444' if n_esc else '#37D17E'}">{n_esc}</span><span class="lbl">escalated</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.caption("Latency data appears after the first turn.")

    st.markdown("<div style='margin:18px 0 10px;border-top:1px solid #1a3057'></div>", unsafe_allow_html=True)

    # Scope info
    st.markdown("## 📋 In scope")
    for topic in [
        "Transfer status", "Arrival time", "Complete but not arrived",
        "Delayed transfer", "Proof of payment", "Banking partner ref",
    ]:
        st.markdown(
            f'<div style="font-size:12px;color:#6B8CAE;padding:3px 0;">✓ {topic}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div style="font-size:12px;color:#EF4444;padding:6px 0 0;">↗ Everything else → human agent</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='margin:18px 0 10px;border-top:1px solid #1a3057'></div>", unsafe_allow_html=True)

    if st.button("🗑  Clear conversation", use_container_width=True):
        st.session_state.messages  = [{"role": "assistant", "content": GREETING}]
        st.session_state.latencies = []
        st.session_state.turn      = 0
        st.session_state.pop("_last_audio", None)
        st.rerun()

# ─── Top bar ──────────────────────────────────────────────────────────────────

st.markdown("""
<div style="
    background: #0D1F3C;
    padding: 14px 32px;
    display: flex; align-items: center; justify-content: space-between;
    position: sticky; top: 0; z-index: 100;
    border-bottom: 1px solid #1a3057;
">
    <div style="display:flex; align-items:center; gap:14px;">
        <div style="font-size:20px; font-weight:800; color:#fff; letter-spacing:-0.5px;">◆ __COMPANY__</div>
        <div style="width:1px;height:20px;background:#1e3d6b"></div>
        <div style="font-size:13px; color:#6B8CAE; font-weight:500;">Transfer Support Agent</div>
    </div>
    <div style="display:flex; align-items:center; gap:20px;">
        <div style="font-size:12px; color:#37D17E; font-weight:500;">
            <span class="status-dot"></span>Deepgram Nova-2 · Groq Llama 3.3 70B
        </div>
        <div style="background:#132848; border:1px solid #1e3d6b; border-radius:8px; padding:5px 12px; font-size:12px; color:#6B8CAE;">
            6 FAQs · Urgency detection · Smart escalation
        </div>
    </div>
</div>
""".replace("__COMPANY__", html.escape(COMPANY)), unsafe_allow_html=True)

# ─── Chat history ─────────────────────────────────────────────────────────────

st.markdown('<div class="chat-wrap">', unsafe_allow_html=True)

for msg in st.session_state.messages:
    role = msg["role"]
    content = html.escape(msg.get("content", ""))  # user and model text is untrusted HTML

    if role == "assistant":
        st.markdown(f"""
        <div class="msg-row agent">
            <div class="avatar agent">💬</div>
            <div class="bubble agent">{content}</div>
        </div>""", unsafe_allow_html=True)

        if msg.get("badge_html"):
            st.markdown(msg["badge_html"], unsafe_allow_html=True)
        if msg.get("audio"):
            st.markdown('<div class="audio-wrap">', unsafe_allow_html=True)
            st.audio(msg["audio"], format="audio/mpeg")
            st.markdown('</div>', unsafe_allow_html=True)
        if msg.get("latency_html"):
            st.markdown(msg["latency_html"], unsafe_allow_html=True)

    else:
        st.markdown(f"""
        <div class="msg-row user">
            <div class="avatar user">👤</div>
            <div class="bubble user">{content}</div>
        </div>""", unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# ─── Core: process one turn ───────────────────────────────────────────────────

def process(user_text: str, stt_ms: float = 0.0):
    st.session_state.turn += 1
    turn_n = st.session_state.turn

    # Append + render user bubble
    st.session_state.messages.append({"role": "user", "content": user_text})
    st.markdown(f"""
    <div class="msg-row user">
        <div class="avatar user">👤</div>
        <div class="bubble user">{user_text}</div>
    </div>""", unsafe_allow_html=True)

    # Agent response
    with st.spinner(""):
        try:
            result = agent_turn(user_text, st.session_state.messages)
        except Exception as e:  # noqa: BLE001 - show any LLM failure in the UI
            st.error(f"LLM error: {e}")
            return

    agent_text = result["text"]
    priority   = result["priority"]
    topic      = result["topic"]
    llm_ms     = result["llm_ms"]

    # Agent bubble
    st.markdown(f"""
    <div class="msg-row agent">
        <div class="avatar agent">💬</div>
        <div class="bubble agent">{agent_text}</div>
    </div>""", unsafe_allow_html=True)

    # Escalation badge
    badge_html = ""
    if priority == "urgent":
        badge_html = (
            f'<div class="badge urgent">'
            f'<div class="dot"></div>'
            f'<div><strong>Urgent escalation</strong> — Routed to senior agent'
            f'<br><span style="font-weight:400;opacity:.8">Topic: {topic}</span></div>'
            f'</div>'
        )
    elif priority == "normal":
        badge_html = (
            f'<div class="badge normal">'
            f'<div class="dot"></div>'
            f'<div><strong>Escalated to human</strong>'
            f'<br><span style="font-weight:400;opacity:.8">Topic: {topic}</span></div>'
            f'</div>'
        )
    if badge_html:
        st.markdown(badge_html, unsafe_allow_html=True)

    # TTS
    tts_ms = 0.0
    audio_bytes = None
    try:
        audio_bytes, tts_ms = speak(agent_text)
        if audio_bytes:
            st.markdown('<div class="audio-wrap">', unsafe_allow_html=True)
            st.audio(audio_bytes, format="audio/mpeg", autoplay=True)
            st.markdown('</div>', unsafe_allow_html=True)
    except Exception as e:  # noqa: BLE001 - voice reply is optional, text is already shown
        st.caption(f"Voice reply unavailable: {e}")

    # Latency chip
    total_ms = stt_ms + llm_ms + tts_ms
    latency_html = (
        f'<div class="lat-chip">'
        f'⚡ STT <span>{stt_ms:.0f}ms</span>'
        f' · LLM <span>{llm_ms:.0f}ms</span>'
        f' · TTS <span>{tts_ms:.0f}ms</span>'
        f' · Total <span>{total_ms:.0f}ms</span>'
        f'</div>'
    )
    st.markdown(latency_html, unsafe_allow_html=True)

    # Store
    msg_entry = {
        "role": "assistant",
        "content": agent_text,
        "badge_html": badge_html,
        "latency_html": latency_html,
    }
    if audio_bytes:
        msg_entry["audio"] = audio_bytes
    st.session_state.messages.append(msg_entry)

    st.session_state.latencies.append({
        "turn":      turn_n,
        "stt_ms":    stt_ms,
        "llm_ms":    llm_ms,
        "tts_ms":    tts_ms,
        "total_ms":  total_ms,
        "priority":  priority,
        "escalated": priority is not None,
    })

    # Rerun so sidebar latency dashboard updates, and all rendered content
    # goes through the history loop inside chat-wrap (which has 180px bottom
    # padding to stay above the pinned chat input bar).
    st.rerun()

# ─── Route voice input ────────────────────────────────────────────────────────

if "_voice_text" in st.session_state:
    text   = st.session_state.pop("_voice_text")
    stt_ms = st.session_state.pop("_voice_stt_ms", 0.0)
    process(text, stt_ms=stt_ms)

# ─── Text input ───────────────────────────────────────────────────────────────

if prompt := st.chat_input(f"Ask about your {COMPANY} transfer…"):
    process(prompt)
