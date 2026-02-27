"""Retry failed thread ingestion — re-process using stored raw text."""

from __future__ import annotations

from typing import Any

from fastmcp import Context

from .._app import mcp, logger


@mcp.tool(name="retry_failed_threads")
async def retry_failed_threads(
    ctx: Context,
    channel_id: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Re-process threads that failed during previous ingestion.

    Uses the raw text already stored in the database, so no Slack API
    calls are made.  Useful for recovering from transient LLM or
    embedding errors.  Embeddings are batched for efficiency.

    Args:
        channel_id: Optional channel ID to filter. If omitted, retries all failed threads.
        limit: Maximum number of failed threads to retry (1-500). Default 50.
    """
    if limit < 1 or limit > 500:
        raise ValueError("limit must be between 1 and 500")

    from utils.db import get_db_client
    from utils.pipeline import process_threads_batch

    db = get_db_client()

    # 1. Query failed threads
    filters: dict[str, Any] = {"status": "failed"}
    if channel_id:
        filters["channel_id"] = channel_id.strip()

    await ctx.info("Querying failed threads...")
    failed_threads = db.select(
        "kb_threads",
        columns="id,channel_id,thread_ts,source_link,raw_text,message_count",
        filters=filters,
        order_by="created_at.desc",
        limit=limit,
    )

    if not failed_threads:
        await ctx.info("No failed threads found")
        return {"retried": 0, "results": []}

    await ctx.info(f"Found {len(failed_threads)} failed thread(s) to retry")

    # 2. Batch re-process with batch embedding
    thread_inputs = [
        {
            "thread_ts": row["thread_ts"],
            "channel_id": row["channel_id"],
            "raw_text": row["raw_text"],
            "source_link": row.get("source_link"),
            "message_count": row.get("message_count", 0),
        }
        for row in failed_threads
    ]

    progress_messages: list[str] = []
    results = process_threads_batch(
        db=db,
        threads=thread_inputs,
        on_progress=lambda msg: progress_messages.append(msg),
    )
    for msg in progress_messages:
        await ctx.info(f"  -> {msg}")

    counts = {"created": 0, "updated": 0, "unchanged": 0, "failed": 0, "duplicate": 0}
    errors: list[str] = []
    for r in results:
        status = r.get("status", "failed")
        counts[status] = counts.get(status, 0) + 1
        if status == "failed":
            errors.append(f"Thread {r.get('thread_ts')}: {r.get('error', 'unknown')}")

    await ctx.info(
        f"Done: {counts.get('updated', 0)} recovered, "
        f"{counts.get('unchanged', 0)} unchanged, "
        f"{counts.get('failed', 0)} still failing"
    )

    return {
        "retried": len(failed_threads),
        **counts,
        "results": results,
        "errors": errors if errors else None,
    }
