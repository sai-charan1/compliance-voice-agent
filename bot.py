"""
bot.py — Voice Agent Pipeline

Wires together the Pipecat pipeline:
  Browser (WebSocket) → Deepgram STT → Groq LLM → Deepgram TTS → Browser

Two design choices worth noting:

1. LLM function calling for handoff — the model itself calls
   `escalate_to_human(topic, priority)` rather than a hardcoded classifier.
   This handles edge cases naturally and is the pattern used in production
   voice agents.

2. Urgency-aware escalation — the LLM also classifies caller frustration
   level ("normal" vs "urgent") and passes it as a priority flag. The human
   agent receives this context before picking up, so they know whether they're
   walking into a routine question or an upset customer threatening a dispute.
   In regulated financial services, that distinction matters — an unresolved
   frustrated caller is a potential CFPB complaint.

Transport: WebsocketServerTransport (pure Python, works on Windows/macOS/Linux).
The browser client connects via client.html using the pipecat-ai JS SDK.
"""

import asyncio
import logging
import os

from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    LLMContextFrame,
    LLMMessagesFrame,
    TextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.services.groq.llm import GroqLLMService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.transports.websocket.server import (
    WebsocketServerParams,
    WebsocketServerTransport,
)

from knowledge import get_faq_context
from prompts import GREETING, SYSTEM_PROMPT

logger = logging.getLogger(__name__)


# ─── LLM Tool Definition ────────────────────────────────────────────────────

TOOLS = ToolsSchema(
    standard_tools=[
        FunctionSchema(
            name="escalate_to_human",
            description=(
                "Call this when the customer asks about something outside your "
                "scope: exchange rates, fees, card issues, account setup, "
                "identity verification, or anything unrelated to transfer tracking. "
                "Also call this if you are not confident in your answer."
            ),
            properties={
                "topic": {
                    "type": "string",
                    "description": "Brief description of what the customer asked about.",
                },
                "priority": {
                    "type": "string",
                    "enum": ["normal", "urgent"],
                    "description": (
                        "Set to 'urgent' if the customer is frustrated, has been "
                        "waiting many days, mentions a dispute or complaint, or "
                        "expresses financial stress. Otherwise 'normal'."
                    ),
                },
            },
            required=["topic", "priority"],
        )
    ]
)


# ─── FAQ Context Injector ────────────────────────────────────────────────────

class FAQContextInjector(FrameProcessor):
    """
    Sits between the user context aggregator and the LLM.

    When a LLMContextFrame arrives, it finds the last user message and
    prepends any relevant FAQ text retrieved from the knowledge base.
    This is a lightweight RAG pattern — the system prompt stays lean
    and context is only added when there's a relevant match.
    """

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMContextFrame):
            messages = frame.context.get_messages()
            # Find the last user turn and inject FAQ context
            for i in range(len(messages) - 1, -1, -1):
                msg = messages[i]
                if msg.get("role") == "user":
                    user_text = msg.get("content", "")
                    if isinstance(user_text, str):
                        faq_ctx = get_faq_context(user_text)
                        if faq_ctx:
                            messages[i] = {
                                **msg,
                                "content": f"{faq_ctx}\n\nCustomer message: {user_text}",
                            }
                    break

        await self.push_frame(frame, direction)


# ─── Pipeline Factory ────────────────────────────────────────────────────────

async def create_bot(host: str = "0.0.0.0", port: int = 8765) -> tuple[PipelineRunner, PipelineTask]:
    """Build and return the configured voice pipeline."""

    # Transport — WebSocket server (pure Python, cross-platform)
    transport = WebsocketServerTransport(
        host=host,
        port=port,
        params=WebsocketServerParams(
            audio_out_enabled=True,
            add_wav_header=True,
            audio_in_enabled=True,
        ),
    )

    # Speech-to-Text — Deepgram Nova-2, streaming
    stt = DeepgramSTTService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        settings=DeepgramSTTService.Settings(
            model="nova-2",
            language="en",
            smart_format=True,
        ),
    )

    # Text-to-Speech — Deepgram Aura, streaming
    tts = DeepgramTTSService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        settings=DeepgramTTSService.Settings(voice="aura-asteria-en"),
    )

    # LLM — Groq (Llama 3.3 70B), very low latency
    llm = GroqLLMService(
        api_key=os.environ["GROQ_API_KEY"],
        settings=GroqLLMService.Settings(model="llama-3.3-70b-versatile"),
    )

    # FAQ injector — lightweight per-turn RAG
    faq_injector = FAQContextInjector()

    # Conversation context — starts with the system prompt
    # Using the universal LLMContext + LLMContextAggregatorPair API.
    # VAD is configured here on the user aggregator (correct placement in 0.0.108+).
    context = LLMContext(
        messages=[{"role": "system", "content": SYSTEM_PROMPT}],
        tools=TOOLS,
    )
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    # Build the pipeline
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            context_aggregator.user(),   # collects user speech into context
            faq_injector,                # injects FAQ context before LLM call
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),  # collects LLM replies into context
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(allow_interruptions=True),
    )

    # ── LLM function call → human handoff ───────────────────────────────────
    async def handle_escalation(params: FunctionCallParams):
        """
        Speak an appropriate handoff message and end the call.

        Priority changes the tone of the farewell and signals to the receiving
        human agent whether they're handling a routine query or an at-risk
        customer. In regulated financial services that distinction matters —
        an unresolved frustrated caller is a potential CFPB complaint.

        In a real deployment this would also push a handoff event to a queue:
            {
              "topic": topic,
              "priority": priority,  # routes to senior agent if urgent
              "transcript": [...],   # so agent has full context
            }
        """
        topic    = params.arguments.get("topic", "your question")
        priority = params.arguments.get("priority", "normal")
        is_urgent = priority == "urgent"

        logger.info(f"Escalating to human | topic={topic!r} | priority={priority.upper()}")

        if is_urgent:
            message = (
                "I'm really sorry you've been dealing with this — "
                "I want to make sure you get the help you need right away. "
                "Let me connect you with a senior team member who can resolve this for you. "
                "They'll have the full context of our conversation. "
                "Thank you for your patience, goodbye!"
            )
        else:
            message = (
                f"I understand you're asking about {topic}. "
                "That's outside my area — I handle transfer tracking. "
                "Let me connect you with a team member who can help. "
                "I'll make sure they have the context of our conversation. "
                "Thank you for calling Wise, goodbye!"
            )

        # Signal the function result to the LLM before we shut down
        await params.result_callback({"status": "transferring", "priority": priority})

        # Speak the handoff message then end the call
        await task.queue_frames([TextFrame(text=message)])
        await asyncio.sleep(4)  # allow TTS to finish speaking
        await task.queue_frames([EndFrame()])

    llm.register_function("escalate_to_human", handle_escalation)

    # ── Event: first caller joins → greet them ───────────────────────────────
    @transport.event_handler("on_client_connected")
    async def on_connected(transport, client):
        logger.info(f"Client connected: {client}")
        context.add_message({"role": "system", "content": f"Greet the caller: {GREETING}"})
        await task.queue_frames([LLMMessagesFrame(context.get_messages())])

    # ── Event: caller leaves → clean shutdown ────────────────────────────────
    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(transport, client):
        logger.info(f"Client disconnected: {client}")
        await task.queue_frames([EndFrame()])

    runner = PipelineRunner()
    return runner, task
