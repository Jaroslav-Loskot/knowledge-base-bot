"""Slack thread ingestion tool — fetch, extract, embed, store."""

from __future__ import annotations

from typing import Any

from fastmcp import Context

from .._app import mcp, logger


@mcp.tool(name="ingest_slack_threads")
async def ingest_slack_threads(
    channel_id: str,
    ctx: Context,
    top_k: int = 5,
) -> dict[str, Any]:
    """Ingest recent Slack threads into the RAG database.

    Fetches the top_k most recent threads from a Slack channel, checks each
    against the database for changes (via content hash), and for new or
    updated threads: extracts a problem/resolution pair via LLM, embeds it,
    and stores/updates the record.

    Unchanged threads are skipped (no LLM calls).
    Embeddings are batched for efficiency when processing multiple threads.

    Requires SLACK_BOT_TOKEN, SUPABASE_URL, SUPABASE_SERVICE_KEY,
    LITELLM_URL, and LITELLM_MODEL in .env.

    Args:
        channel_id: Slack channel ID (e.g. 'C01ABCDEF23').
        top_k: Number of recent threads to check (1-5000). Default 5.
    """
    if not channel_id or not channel_id.strip():
        raise ValueError("channel_id must be non-empty")
    if top_k < 1 or top_k > 5000:
        raise ValueError("top_k must be between 1 and 5000")

    channel_id = channel_id.strip()

    from utils.slack import (
        fetch_recent_threads,
        fetch_thread_messages,
        format_thread_for_llm,
        get_thread_permalink,
    )
    from utils.db import get_db_client
    from utils.pipeline import process_threads_batch

    db = get_db_client()

    # Look up cursor for incremental ingestion
    oldest_ts = None
    existing_channel = db.select(
        "kb_channels", filters={"channel_id": channel_id}, limit=1
    )
    if existing_channel:
        oldest_ts = existing_channel[0].get("last_ingested_thread_ts")

    # 1. Fetch recent threads from Slack
    if oldest_ts:
        await ctx.info(
            f"Incremental mode: fetching up to {top_k} threads "
            f"newer than {oldest_ts} from {channel_id}..."
        )
    else:
        await ctx.info(f"Fetching top {top_k} threads from channel {channel_id}...")
    try:
        threads = fetch_recent_threads(channel_id, top_k, oldest=oldest_ts)
    except Exception as exc:
        await ctx.error(f"Failed to fetch Slack messages: {exc}")
        raise

    await ctx.info(f"Found {len(threads)} message(s)")
    await ctx.report_progress(0, len(threads))

    # 2. Prepare thread data for batch processing
    thread_inputs: list[dict[str, Any]] = []
    errors: list[str] = []

    for idx, thread_msg in enumerate(threads):
        thread_ts = thread_msg.get("ts", "")
        reply_count = thread_msg.get("reply_count", 0)
        preview = (thread_msg.get("text") or "")[:80]
        kind = "thread" if reply_count > 0 else "message"

        await ctx.info(
            f"[{idx + 1}/{len(threads)}] Fetching {kind} {thread_ts} "
            f"({reply_count} replies): {preview}..."
        )

        try:
            # Fetch full thread or use standalone message
            if reply_count > 0:
                messages = fetch_thread_messages(channel_id, thread_ts)
                await ctx.info(f"  -> Loaded {len(messages)} message(s)")
            else:
                messages = [thread_msg]

            raw_text = format_thread_for_llm(messages)
            permalink = get_thread_permalink(channel_id, thread_ts)

            thread_inputs.append({
                "thread_ts": thread_ts,
                "channel_id": channel_id,
                "raw_text": raw_text,
                "source_link": permalink,
                "message_count": len(messages),
            })

        except Exception as exc:
            logger.warning("Failed to fetch thread %s: %s", thread_ts, exc)
            await ctx.error(f"  -> Failed to fetch: {exc}")
            errors.append(f"Thread {thread_ts}: {exc}")

        await ctx.report_progress(idx + 1, len(threads))

    # 3. Batch process: LLM extract all, then batch embed
    if thread_inputs:
        progress_messages: list[str] = []
        await ctx.info(
            f"Processing {len(thread_inputs)} thread(s) with batch embedding..."
        )
        results = process_threads_batch(
            db=db,
            threads=thread_inputs,
            on_progress=lambda msg: progress_messages.append(msg),
        )
        for msg in progress_messages:
            await ctx.info(f"  -> {msg}")
    else:
        results = []

    # Tally results
    counts = {"created": 0, "updated": 0, "unchanged": 0, "failed": 0, "duplicate": 0}
    for r in results:
        status = r.get("status", "failed")
        counts[status] = counts.get(status, 0) + 1
        if status == "failed":
            errors.append(f"Thread {r.get('thread_ts')}: {r.get('error', 'unknown')}")

    counts["failed"] += len(errors) - sum(
        1 for r in results if r.get("status") == "failed"
    )

    # Update channel cursor and last_ingested_at
    try:
        newest_ts = max(
            (t.get("ts", "0") for t in threads), default=None
        ) if threads else None

        channel_update: dict[str, Any] = {"last_ingested_at": "now()"}
        if newest_ts:
            channel_update["last_ingested_thread_ts"] = newest_ts

        if existing_channel:
            # Backfill channel_name if missing or set to the channel ID
            stored_name = existing_channel[0].get("channel_name")
            if not stored_name or stored_name == channel_id:
                try:
                    from utils.slack import get_slack_client
                    resp = get_slack_client().conversations_info(channel=channel_id)
                    name = resp.get("channel", {}).get("name")
                    if name:
                        channel_update["channel_name"] = name
                except Exception:
                    pass
            db.update(
                "kb_channels",
                channel_update,
                filters={"channel_id": channel_id},
            )
        else:
            # Resolve channel name for new entries
            channel_name = None
            try:
                from utils.slack import get_slack_client
                resp = get_slack_client().conversations_info(channel=channel_id)
                channel_name = resp.get("channel", {}).get("name")
            except Exception:
                pass
            db.insert("kb_channels", {
                "channel_id": channel_id,
                "channel_name": channel_name,
                "is_active": False,
                **channel_update,
            })
    except Exception as exc:
        logger.warning("Failed to update channel tracking: %s", exc)

    await ctx.info(
        f"Done: {counts['created']} created, {counts['updated']} updated, "
        f"{counts['unchanged']} unchanged, {counts['duplicate']} duplicate, "
        f"{counts['failed']} failed"
    )

    # Resolve channel name for the response
    resolved_name = channel_update.get("channel_name")
    if not resolved_name and existing_channel:
        stored = existing_channel[0].get("channel_name")
        if stored and stored != channel_id:
            resolved_name = stored

    return {
        "channel_id": channel_id,
        "channel_name": resolved_name or channel_id,
        "threads_found": len(threads),
        **counts,
        "results": results,
        "errors": errors if errors else None,
    }
