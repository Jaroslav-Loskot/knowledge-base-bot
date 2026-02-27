"""Stats dashboard tool — knowledge base metrics and health."""

from __future__ import annotations

from collections import Counter
from typing import Any

from fastmcp import Context

from .._app import mcp, logger


@mcp.tool(name="get_stats")
async def get_stats(
    ctx: Context,
    channel_id: str | None = None,
) -> dict[str, Any]:
    """Get statistics about the knowledge base.

    Returns thread counts by status, per-channel breakdown, token usage
    totals, and last ingestion timestamps.

    Args:
        channel_id: Optional channel ID to scope stats. If omitted, returns global stats.
    """
    from utils.db import get_db_client

    db = get_db_client()
    await ctx.info("Gathering stats...")

    # --- Thread stats ---
    filters: dict[str, Any] | None = None
    if channel_id:
        filters = {"channel_id": channel_id.strip()}

    threads = db.select(
        "kb_threads",
        columns="id,status,channel_id,created_at,updated_at",
        filters=filters,
    )

    total = len(threads)
    by_status = dict(Counter(t.get("status", "unknown") for t in threads))
    by_channel = dict(Counter(t.get("channel_id") for t in threads))

    timestamps = [t.get("created_at") for t in threads if t.get("created_at")]
    oldest_thread = min(timestamps) if timestamps else None
    newest_thread = max(timestamps) if timestamps else None

    updated = [t.get("updated_at") for t in threads if t.get("updated_at")]
    last_updated = max(updated) if updated else None

    # --- LLM run stats ---
    llm_runs = db.select(
        "kb_llm_runs",
        columns="id,success,prompt_tokens,completion_tokens,total_tokens,created_at",
    )

    total_llm_calls = len(llm_runs)
    successful_calls = sum(1 for r in llm_runs if r.get("success"))
    total_prompt_tokens = sum(r.get("prompt_tokens") or 0 for r in llm_runs)
    total_completion_tokens = sum(r.get("completion_tokens") or 0 for r in llm_runs)
    total_tokens = sum(r.get("total_tokens") or 0 for r in llm_runs)

    llm_timestamps = [r.get("created_at") for r in llm_runs if r.get("created_at")]
    last_llm_call = max(llm_timestamps) if llm_timestamps else None

    # --- Channel stats ---
    channels = db.select("kb_channels")
    channel_names = {
        ch["channel_id"]: ch.get("channel_name") or ch["channel_id"]
        for ch in channels
    }
    by_channel_named = {
        channel_names.get(cid, cid): count
        for cid, count in by_channel.items()
    }

    # --- Confluence stats ---
    confluence_pages = db.select(
        "kb_confluence_pages",
        columns="id,status,is_active",
    )
    confluence_chunks = db.select(
        "kb_confluence_chunks",
        columns="id,status",
    )

    await ctx.info(
        f"Stats: {total} threads ({by_status.get('processed', 0)} processed, "
        f"{by_status.get('failed', 0)} failed), "
        f"{len(confluence_pages)} Confluence pages, "
        f"{total_llm_calls} LLM calls ({total_tokens} tokens)"
    )

    return {
        "threads": {
            "total": total,
            "by_status": by_status,
            "by_channel": by_channel_named if not channel_id else None,
            "oldest": oldest_thread,
            "newest": newest_thread,
            "last_updated": last_updated,
        },
        "llm_runs": {
            "total_calls": total_llm_calls,
            "successful": successful_calls,
            "failed": total_llm_calls - successful_calls,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
            "last_call": last_llm_call,
        },
        "channels": {
            "total": len(channels),
            "active": sum(1 for c in channels if c.get("is_active")),
        },
        "confluence": {
            "pages": {
                "total": len(confluence_pages),
                "active": sum(1 for p in confluence_pages if p.get("is_active")),
                "by_status": dict(Counter(
                    p.get("status", "unknown") for p in confluence_pages
                )),
            },
            "chunks": {
                "total": len(confluence_chunks),
                "by_status": dict(Counter(
                    c.get("status", "unknown") for c in confluence_chunks
                )),
            },
        },
    }
