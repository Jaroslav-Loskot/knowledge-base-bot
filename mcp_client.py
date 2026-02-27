"""Terminal chat client for the kb MCP server.

Connects to the MCP server via streamable-http, loads tools into a
LangGraph ReAct agent, and starts an interactive conversation with
streaming output.  MCP log notifications (ctx.info / ctx.error) are
printed to the terminal in real time so you can follow tool progress.

Usage:
    uv run python mcp_client.py
"""

from __future__ import annotations

import asyncio
import logging

from fastmcp import Client

from utils.settings import get_settings
from utils.agent import run_conversation


from utils.logging_config import setup_logging

setup_logging()
logger = logging.getLogger("kb.client")


def _setup_notification_display(client: Client) -> None:
    """Hook into the MCP session to print server log messages to terminal.

    The MCP server sends ``notifications/message`` whenever a tool calls
    ``ctx.info()`` or ``ctx.error()``.  The ``mcp`` library's
    ``ClientSession`` invokes ``_logging_callback(params)`` for each one.
    We set that callback here so progress appears in the terminal.
    """
    session = client.session
    if session is None:
        return

    async def _on_log(params) -> None:
        level = getattr(params, "level", "info")
        data = getattr(params, "data", str(params))
        prefix = "  !!" if level in ("error", "critical") else "  .."
        print(f"\n{prefix} {data}", end="", flush=True)

    try:
        session._logging_callback = _on_log
    except Exception:
        logger.debug("Could not register logging callback on MCP session")


async def main() -> None:
    s = get_settings()
    url = f"http://{s.mcp_host}:{s.mcp_port}{s.mcp_path}"
    logger.info("Connecting to MCP server at %s", url)

    client = Client(url)
    async with client:
        _setup_notification_display(client)
        logger.info("Connected — starting conversation")
        await run_conversation(client)


if __name__ == "__main__":
    asyncio.run(main())
