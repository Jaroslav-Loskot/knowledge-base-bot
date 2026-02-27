"""kb MCP server.

Importing this module triggers ``@mcp.tool`` registration for every tool.
"""

from __future__ import annotations

from ._app import mcp, logger  # noqa: F401

# Side-effect import: registers every @mcp.tool in the tools/ package
from . import tools as _tools  # noqa: F401

from .tools.slack_reader import read_slack_threads  # noqa: F401
from .tools.slack_ingestion import ingest_slack_threads  # noqa: F401
from .tools.search import search_threads, search_knowledge_base  # noqa: F401
from .tools.retry_failed import retry_failed_threads  # noqa: F401
from .tools.channels import manage_channels  # noqa: F401
from .tools.stats import get_stats  # noqa: F401
from .tools.confluence_pages import manage_confluence_pages  # noqa: F401
from .tools.confluence_ingestion import ingest_confluence_page  # noqa: F401


if __name__ == "__main__":
    from utils.logging_config import setup_logging
    setup_logging()

    from utils.settings import get_settings
    from utils.health_server import start_health_server

    s = get_settings()
    start_health_server()

    transport = s.mcp_transport
    host = s.mcp_host
    port = s.mcp_port
    path = s.mcp_path

    logger.info(
        "Starting MCP server: transport=%s host=%s port=%d path=%s",
        transport, host, port, path,
    )

    mcp.run(
        transport=transport,
        host=host,
        port=port,
        path=path,
    )
