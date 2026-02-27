"""Tool sub-package for kb MCP server.

Importing this package triggers ``@mcp.tool`` registration for every
domain module.
"""

from . import slack_reader  # noqa: F401
from . import slack_ingestion  # noqa: F401
from . import search  # noqa: F401
from . import retry_failed  # noqa: F401
from . import channels  # noqa: F401
from . import stats  # noqa: F401
from . import confluence_pages  # noqa: F401
from . import confluence_ingestion  # noqa: F401
from . import confluence_reingest  # noqa: F401
