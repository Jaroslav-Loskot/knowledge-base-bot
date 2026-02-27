# Importing server triggers all @mcp.tool() registrations.
from .server import mcp  # noqa: F401

__all__ = ["mcp"]
