#!/usr/bin/env python3
"""
run.py — Entry Point

Starts the voice agent as a local WebSocket server AND serves client.html
over HTTP so the browser can load it without CORS issues.

Usage:
    python run.py

    # Custom ports (optional):
    WS_PORT=8765 HTTP_PORT=7860 python run.py

Then open:  http://localhost:7860
"""

import asyncio
import logging
import os
import sys
from pathlib import Path

from aiohttp import web
from dotenv import load_dotenv

from config import COMPANY

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

REQUIRED_VARS = ["DEEPGRAM_API_KEY", "GROQ_API_KEY"]
HERE = Path(__file__).parent


async def serve_client(request):
    """Serve client.html."""
    return web.FileResponse(HERE / "client.html")


async def start_http_server(http_port: int):
    """Tiny HTTP server that serves client.html."""
    app = web.Application()
    app.router.add_get("/", serve_client)
    app.router.add_get("/client.html", serve_client)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", http_port)
    await site.start()
    return runner


async def main():
    # Validate environment
    missing = [v for v in REQUIRED_VARS if not os.getenv(v)]
    if missing:
        logger.error(f"Missing required environment variables: {', '.join(missing)}")
        logger.error("Copy .env.example → .env and fill in your API keys.")
        sys.exit(1)

    ws_port   = int(os.getenv("WS_PORT", "8765"))
    http_port = int(os.getenv("HTTP_PORT", "7860"))

    # Start HTTP server first
    http_runner = await start_http_server(http_port)

    print("\n" + "═" * 55)
    print(f"  {COMPANY} Transfer Support — Voice Agent")
    print("═" * 55)
    print("  Open this in your browser:")
    print(f"  → http://localhost:{http_port}")
    print(f"  WebSocket server : ws://localhost:{ws_port}")
    print("  Press Ctrl+C to stop.")
    print("═" * 55 + "\n")

    from bot import create_bot
    bot_runner, task = await create_bot(host="0.0.0.0", port=ws_port)
    await bot_runner.run(task)

    await http_runner.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nShutting down.")
