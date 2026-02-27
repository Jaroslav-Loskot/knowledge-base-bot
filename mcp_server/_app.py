"""FastMCP application instance and shared helpers.

All tool modules import ``mcp`` from here to register their tools.
This avoids circular imports since _app.py never imports tool modules.
"""

from __future__ import annotations

import logging

from fastmcp import FastMCP

logger = logging.getLogger("kb.mcp_server")

mcp = FastMCP(name="kb")
