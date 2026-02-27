"""Channel management tool — list, add, remove, toggle tracked channels."""

from __future__ import annotations

from typing import Any

from fastmcp import Context

from .._app import mcp, logger


@mcp.tool(name="manage_channels")
async def manage_channels(
    action: str,
    ctx: Context,
    channel_id: str | None = None,
    channel_name: str | None = None,
    is_bot_channel: bool | None = None,
    top_k: int = 50,
) -> dict[str, Any]:
    """Manage tracked Slack channels for ingestion.

    Args:
        action: One of 'list', 'add', 'remove', 'edit', 'activate', 'deactivate',
                'set_bot_channel', 'unset_bot_channel', 'ingest_all'.
        channel_id: Required for add/remove/edit/activate/deactivate/set_bot_channel/unset_bot_channel.
        channel_name: Human-readable name (used with 'add' and 'edit').
        is_bot_channel: Set bot channel mode (used with 'add' and 'edit').
        top_k: Threads per channel for 'ingest_all' (default 50).
    """
    valid_actions = (
        "list", "add", "remove", "edit", "activate", "deactivate",
        "set_bot_channel", "unset_bot_channel", "ingest_all",
    )
    action = action.strip().lower()
    if action not in valid_actions:
        raise ValueError(f"action must be one of {valid_actions}")

    from utils.db import get_db_client

    db = get_db_client()

    # ---- list ----
    if action == "list":
        channels = db.select("kb_channels", order_by="created_at")
        # Enrich with thread counts per channel
        for ch in channels:
            threads = db.select(
                "kb_threads",
                columns="id,status",
                filters={"channel_id": ch["channel_id"]},
            )
            ch["thread_count"] = len(threads)
            ch["processed"] = sum(1 for t in threads if t.get("status") == "processed")
            ch["failed"] = sum(1 for t in threads if t.get("status") == "failed")
        return {"channels": channels}

    # ---- actions requiring channel_id ----
    if action in ("add", "remove", "edit", "activate", "deactivate",
                  "set_bot_channel", "unset_bot_channel"):
        if not channel_id or not channel_id.strip():
            raise ValueError(f"channel_id is required for '{action}'")
        channel_id = channel_id.strip()

    # Resolve current channel name from DB for responses
    _resolved_name: str = channel_id or ""
    if channel_id and action != "add":
        _ch_row = db.select(
            "kb_channels", columns="channel_name",
            filters={"channel_id": channel_id}, limit=1,
        )
        if _ch_row:
            _n = _ch_row[0].get("channel_name")
            if _n and _n != channel_id:
                _resolved_name = _n

    # ---- add ----
    if action == "add":
        # Validate via Slack API and auto-populate name if not provided
        from utils.slack import get_slack_client
        try:
            client = get_slack_client()
            resp = client.conversations_info(channel=channel_id)
            slack_name = resp.get("channel", {}).get("name")
            if not channel_name and slack_name:
                channel_name = slack_name
            await ctx.info(f"Validated channel: #{channel_name or channel_id}")
        except Exception as exc:
            await ctx.error(f"Could not validate channel via Slack: {exc}")
            # Continue anyway — channel_id might still be valid

        insert_data: dict[str, Any] = {
            "channel_id": channel_id,
            "channel_name": channel_name,
            "is_active": False,
        }
        if is_bot_channel is not None:
            insert_data["is_bot_channel"] = is_bot_channel
        db.insert("kb_channels", insert_data)
        await ctx.info(f"Added channel {channel_id} (#{channel_name})")
        return {"action": "add", "channel_id": channel_id, "channel_name": channel_name}

    # ---- edit ----
    if action == "edit":
        update_data: dict[str, Any] = {}
        if channel_name is not None:
            update_data["channel_name"] = channel_name
        if is_bot_channel is not None:
            update_data["is_bot_channel"] = is_bot_channel
        if not update_data:
            raise ValueError("Nothing to edit — provide channel_name or is_bot_channel")
        db.update("kb_channels", update_data, filters={"channel_id": channel_id})
        name = update_data.get("channel_name") or _resolved_name
        await ctx.info(f"Updated channel #{name}: {update_data}")
        return {"action": "edit", "channel_id": channel_id, "channel_name": name, **update_data}

    # ---- remove ----
    if action == "remove":
        db.delete("kb_channels", filters={"channel_id": channel_id})
        await ctx.info(
            f"Removed channel #{_resolved_name} from tracking. "
            "Ingested threads are preserved in kb_threads."
        )
        return {"action": "remove", "channel_id": channel_id, "channel_name": _resolved_name}

    # ---- activate / deactivate ----
    if action in ("activate", "deactivate"):
        is_active = action == "activate"
        db.update(
            "kb_channels",
            {"is_active": is_active},
            filters={"channel_id": channel_id},
        )
        await ctx.info(f"Channel #{_resolved_name} {'activated' if is_active else 'deactivated'}")
        return {"action": action, "channel_id": channel_id, "channel_name": _resolved_name, "is_active": is_active}

    # ---- set_bot_channel / unset_bot_channel ----
    if action in ("set_bot_channel", "unset_bot_channel"):
        is_bot = action == "set_bot_channel"
        db.update(
            "kb_channels",
            {"is_bot_channel": is_bot},
            filters={"channel_id": channel_id},
        )
        await ctx.info(f"Channel #{_resolved_name} bot mode {'enabled' if is_bot else 'disabled'}")
        return {"action": action, "channel_id": channel_id, "channel_name": _resolved_name, "is_bot_channel": is_bot}

    # ---- ingest_all ----
    if action == "ingest_all":
        from utils.slack import (
            fetch_recent_threads,
            fetch_thread_messages,
            format_thread_for_llm,
            get_thread_permalink,
        )
        from utils.pipeline import process_threads_batch

        active_channels = db.select(
            "kb_channels",
            filters={"is_active": True, "is_bot_channel": False},
        )
        if not active_channels:
            await ctx.info("No active channels to ingest")
            return {"action": "ingest_all", "channels_processed": 0}

        await ctx.info(f"Ingesting {len(active_channels)} active channel(s)...")
        summary: list[dict[str, Any]] = []

        for ch_idx, ch in enumerate(active_channels):
            ch_id = ch["channel_id"]
            ch_name = ch.get("channel_name") or ch_id
            oldest_ts = ch.get("last_ingested_thread_ts")

            await ctx.info(f"\n--- Channel #{ch_name} ({ch_id}) ---")

            try:
                threads = fetch_recent_threads(ch_id, top_k, oldest=oldest_ts)
            except Exception as exc:
                await ctx.error(f"Failed to fetch from {ch_id}: {exc}")
                summary.append({"channel_id": ch_id, "error": str(exc)})
                continue

            await ctx.info(f"Found {len(threads)} thread(s)")

            # Prepare thread data
            thread_inputs: list[dict[str, Any]] = []
            fetch_errors = 0
            for thread_msg in threads:
                thread_ts = thread_msg.get("ts", "")
                reply_count = thread_msg.get("reply_count", 0)
                try:
                    if reply_count > 0:
                        messages = fetch_thread_messages(ch_id, thread_ts)
                    else:
                        messages = [thread_msg]
                    thread_inputs.append({
                        "thread_ts": thread_ts,
                        "channel_id": ch_id,
                        "raw_text": format_thread_for_llm(messages),
                        "source_link": get_thread_permalink(ch_id, thread_ts),
                        "message_count": len(messages),
                    })
                except Exception as exc:
                    logger.warning("Failed thread %s in %s: %s", thread_ts, ch_id, exc)
                    fetch_errors += 1

            # Batch process with batch embedding
            counts = {"created": 0, "updated": 0, "unchanged": 0, "failed": 0, "duplicate": 0}
            if thread_inputs:
                results = process_threads_batch(db=db, threads=thread_inputs)
                for r in results:
                    s = r.get("status", "failed")
                    counts[s] = counts.get(s, 0) + 1
            counts["failed"] += fetch_errors

            # Update channel cursor
            if threads:
                newest_ts = max(t.get("ts", "0") for t in threads)
                db.update(
                    "kb_channels",
                    {"last_ingested_at": "now()", "last_ingested_thread_ts": newest_ts},
                    filters={"channel_id": ch_id},
                )

            await ctx.info(
                f"  {counts['created']} created, {counts['updated']} updated, "
                f"{counts['unchanged']} unchanged, {counts['duplicate']} duplicate, "
                f"{counts['failed']} failed"
            )
            summary.append({"channel_id": ch_id, "channel_name": ch_name, **counts})

        return {"action": "ingest_all", "channels_processed": len(summary), "summary": summary}

    return {"error": f"Unknown action: {action}"}
