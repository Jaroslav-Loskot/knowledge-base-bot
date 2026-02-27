"""Slack thread reading tool."""

from __future__ import annotations

from typing import Any

from fastmcp import Context

from .._app import mcp, logger


@mcp.tool(name="read_slack_threads")
async def read_slack_threads(
    channel_id: str,
    ctx: Context,
    top_k: int = 5,
) -> dict[str, Any]:
    """Read the most recent Slack threads from a channel.

    Fetches the top_k most recent messages (threads and standalone messages)
    from a Slack channel, expands threads to include all replies, resolves
    user IDs to display names, and returns formatted text for each thread.

    Requires the SLACK_BOT_TOKEN environment variable to be set.
    The Slack bot needs scopes: channels:history, channels:read, users:read.

    Args:
        channel_id: Slack channel ID (e.g. 'C01ABCDEF23').
        top_k: Number of recent threads/messages to fetch (1-50). Default 5.
    """
    if not channel_id or not channel_id.strip():
        raise ValueError("channel_id must be non-empty")
    if top_k < 1 or top_k > 50:
        raise ValueError("top_k must be between 1 and 50")

    channel_id = channel_id.strip()

    from utils.slack import (
        fetch_recent_threads,
        fetch_thread_messages,
        format_thread_for_llm,
        get_thread_permalink,
    )

    # 1. Fetch recent messages from Slack
    await ctx.info(f"Fetching top {top_k} messages from channel {channel_id}...")
    try:
        threads = fetch_recent_threads(channel_id, top_k)
    except Exception as exc:
        await ctx.error(f"Failed to fetch Slack messages: {exc}")
        raise

    await ctx.info(f"Found {len(threads)} message(s)")
    await ctx.report_progress(0, len(threads))

    # 2. Expand each thread and format
    results: list[dict[str, Any]] = []
    errors: list[str] = []

    for idx, thread_msg in enumerate(threads):
        thread_ts = thread_msg.get("ts", "")
        reply_count = thread_msg.get("reply_count", 0)
        preview = (thread_msg.get("text") or "")[:80]
        kind = "thread" if reply_count > 0 else "message"

        await ctx.info(
            f"[{idx + 1}/{len(threads)}] {kind.capitalize()} {thread_ts} "
            f"({reply_count} replies): {preview}..."
        )

        try:
            # Fetch full thread or use standalone message
            if reply_count > 0:
                messages = fetch_thread_messages(channel_id, thread_ts)
                await ctx.info(f"  -> Loaded {len(messages)} message(s)")
            else:
                messages = [thread_msg]

            # Format for LLM (resolves user IDs -> display names)
            formatted_text = format_thread_for_llm(messages)

            # Get permalink
            permalink = get_thread_permalink(channel_id, thread_ts)

            results.append({
                "thread_ts": thread_ts,
                "reply_count": reply_count,
                "message_count": len(messages),
                "permalink": permalink,
                "formatted_text": formatted_text,
            })

        except Exception as exc:
            logger.warning("Failed to process thread %s: %s", thread_ts, exc)
            await ctx.error(f"  -> Failed: {exc}")
            errors.append(f"Thread {thread_ts}: {exc}")

        await ctx.report_progress(idx + 1, len(threads))

    await ctx.info(
        f"Done: {len(results)} threads read, {len(errors)} errors"
    )

    return {
        "channel_id": channel_id,
        "thread_count": len(results),
        "threads": results,
        "errors": errors if errors else None,
    }
