"""Slack client utilities for thread ingestion.

Provides helpers to fetch threads from Slack channels, resolve user names,
and format thread conversations for LLM summarisation.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Any

from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError

logger = logging.getLogger("poi_db_server.slack")

# ---------------------------------------------------------------------------
# Lazy singleton
# ---------------------------------------------------------------------------
_client: WebClient | None = None
_user_cache: dict[str, str] = {}


def get_slack_client() -> WebClient:
    """Return (or create) a shared Slack WebClient."""
    global _client
    if _client is None:
        from .settings import get_settings
        token = get_settings().slack_bot_token
        if not token:
            raise ValueError(
                "SLACK_BOT_TOKEN environment variable is required for Slack integration"
            )
        _client = WebClient(token=token)
    return _client


# ---------------------------------------------------------------------------
# User name resolution
# ---------------------------------------------------------------------------
def _resolve_user_name(client: WebClient, user_id: str) -> str:
    """Resolve a Slack user ID to a display name (cached)."""
    if user_id in _user_cache:
        return _user_cache[user_id]

    try:
        resp = client.users_info(user=user_id)
        user_obj = resp.get("user", {})
        profile = user_obj.get("profile", {})

        # Slack can return empty strings for these fields, so strip + falsy check
        display_name = (profile.get("display_name") or "").strip()
        real_name_profile = (profile.get("real_name") or "").strip()
        real_name_top = (user_obj.get("real_name") or "").strip()

        name = display_name or real_name_profile or real_name_top or user_id

        logger.info(
            "resolve_user OK: %s -> '%s' "
            "(display_name='%s', profile.real_name='%s', user.real_name='%s')",
            user_id, name, display_name, real_name_profile, real_name_top,
        )
        _user_cache[user_id] = name
        return name
    except SlackApiError as exc:
        error_code = getattr(exc.response, 'data', {}).get('error', 'unknown') if hasattr(exc, 'response') else 'unknown'
        logger.warning(
            "resolve_user FAILED: %s -> keeping raw ID "
            "(error='%s', detail='%s')",
            user_id, error_code, exc,
        )
        _user_cache[user_id] = user_id
        return user_id
    except Exception as exc:
        logger.warning(
            "resolve_user UNEXPECTED: %s -> keeping raw ID (error='%s')",
            user_id, exc,
        )
        _user_cache[user_id] = user_id
        return user_id


# ---------------------------------------------------------------------------
# Slack markup → human-readable text
# ---------------------------------------------------------------------------
# Slack encodes special references in angle brackets:
#   <@U03E35QJLTB>           → user mention
#   <#C01ABCDEF|general>     → channel reference
#   <!subteam^S04E3|@team>   → user group mention
#   <!here>, <!channel>, <!everyone> → broadcast mentions
#   <https://example.com>    → bare URL
#   <https://example.com|label> → labelled URL

_USER_MENTION_RE = re.compile(r"<@([UW][A-Za-z0-9]+)>")
_CHANNEL_REF_RE = re.compile(r"<#(C[A-Za-z0-9]+)\|([^>]+)>")
_BROADCAST_RE = re.compile(r"<!(\w+)>")
_URL_LABELLED_RE = re.compile(r"<(https?://[^|>]+)\|([^>]+)>")
_URL_BARE_RE = re.compile(r"<(https?://[^>]+)>")
# Bare user IDs not wrapped in angle brackets (safety net)
_BARE_USER_ID_RE = re.compile(r"\b([UW][A-Z0-9]{8,12})\b")


def _pre_resolve_users(
    client: WebClient,
    messages: list[dict[str, Any]],
) -> None:
    """Batch-resolve all user IDs found in messages into the cache.

    Scans both the ``user`` field of each message and ``<@U...>``
    mentions inside message text. Resolves every unique ID once upfront
    so that subsequent formatting never hits the API per-message.
    """
    user_ids: set[str] = set()

    for msg in messages:
        # Author
        uid = msg.get("user")
        if uid:
            user_ids.add(uid)
        # Mentions in text
        text = msg.get("text", "")
        user_ids.update(m.group(1) for m in _USER_MENTION_RE.finditer(text))
        # Also catch bare IDs that might appear
        user_ids.update(m.group(1) for m in _BARE_USER_ID_RE.finditer(text))

    already_cached = {uid for uid in user_ids if uid in _user_cache}
    to_resolve = user_ids - already_cached
    logger.info(
        "pre_resolve: found %d unique user IDs, %d cached, %d to resolve: %s",
        len(user_ids), len(already_cached), len(to_resolve), sorted(to_resolve),
    )

    # Resolve any IDs not yet cached
    resolved_ok = 0
    resolved_fail = 0
    for uid in to_resolve:
        name = _resolve_user_name(client, uid)
        if name != uid:
            resolved_ok += 1
        else:
            resolved_fail += 1

    logger.info(
        "pre_resolve done: %d resolved OK, %d still raw IDs",
        resolved_ok, resolved_fail,
    )


def get_user_resolution_report() -> dict[str, Any]:
    """Return a summary of the user cache for diagnostics."""
    resolved = {k: v for k, v in _user_cache.items() if v != k}
    unresolved = {k: v for k, v in _user_cache.items() if v == k}
    return {
        "total_cached": len(_user_cache),
        "resolved": len(resolved),
        "unresolved": len(unresolved),
        "unresolved_ids": sorted(unresolved.keys()),
        "mappings": {k: v for k, v in sorted(_user_cache.items())},
    }


def _humanise_text(client: WebClient, text: str) -> str:
    """Replace Slack markup in message text with human-readable equivalents.

    Resolves ``<@U...>`` user mentions to display names (cached),
    ``<#C...|name>`` channel refs to ``#name``, broadcast mentions to
    readable labels, and unwraps URL angle brackets.

    As a final safety net, replaces any remaining bare user IDs
    (e.g. ``U03E35QJLTB``) that weren't wrapped in angle brackets.
    """
    # 1. User mentions  <@U03E35QJLTB> → "Jane Doe"
    def _replace_user(match: re.Match) -> str:
        uid = match.group(1)
        return _resolve_user_name(client, uid)

    text = _USER_MENTION_RE.sub(_replace_user, text)

    # 2. Channel references  <#C01ABC|general> → "#general"
    text = _CHANNEL_REF_RE.sub(r"#\2", text)

    # 3. Broadcast mentions  <!here> → "@here"
    text = _BROADCAST_RE.sub(r"@\1", text)

    # 4. Labelled URLs  <https://x.com|Click here> → "Click here (https://x.com)"
    text = _URL_LABELLED_RE.sub(r"\2 (\1)", text)

    # 5. Bare URLs  <https://x.com> → "https://x.com"
    text = _URL_BARE_RE.sub(r"\1", text)

    # 6. Safety net — replace any remaining bare user IDs with cached names
    def _replace_bare_id(match: re.Match) -> str:
        uid = match.group(1)
        return _user_cache.get(uid, uid)

    text = _BARE_USER_ID_RE.sub(_replace_bare_id, text)

    return text


# ---------------------------------------------------------------------------
# Strip Slack messages to essential fields
# ---------------------------------------------------------------------------

# Fields we actually use downstream:
#   user        — author ID (resolved to name)
#   text        — message content (humanised)
#   ts          — timestamp (sorting, dedup, display)
#   reply_count — distinguish threads from standalone messages
#   subtype     — filter out non-user messages (join/leave/bot)
#   files       — detect attachments (name + mimetype only)
_KEEP_FIELDS = frozenset({
    "user", "text", "ts", "reply_count", "subtype",
})


def _strip_message(msg: dict[str, Any]) -> dict[str, Any]:
    """Return a minimal copy of a Slack message with only essential fields.

    Drops blocks, reactions, edited metadata, team, client_msg_id,
    attachments JSON, and other bulky API fields that are never used
    by the LLM pipeline.  If the message has ``files``, only the
    file name and mimetype are preserved.
    """
    slim: dict[str, Any] = {k: msg[k] for k in _KEEP_FIELDS if k in msg}

    # Extract useful text from blocks if the top-level text is empty.
    # Rich messages (section blocks, header blocks) may carry content
    # only inside blocks[].text.text that Slack doesn't duplicate into
    # the top-level "text" field.
    if not slim.get("text") and "blocks" in msg:
        block_texts: list[str] = []
        for block in msg["blocks"]:
            # Section / header blocks
            bt = block.get("text")
            if isinstance(bt, dict):
                block_texts.append(bt.get("text", ""))
            elif isinstance(bt, str):
                block_texts.append(bt)
            # Rich-text blocks (rich_text_section → elements → text)
            for element in block.get("elements", []):
                for inner in element.get("elements", []):
                    if inner.get("type") == "text":
                        block_texts.append(inner.get("text", ""))
        if block_texts:
            slim["text"] = " ".join(t for t in block_texts if t)

    # Preserve file names so the LLM knows attachments exist
    if "files" in msg:
        slim["files"] = [
            {"name": f.get("name", ""), "mimetype": f.get("mimetype", "")}
            for f in msg["files"]
        ]

    return slim


def _strip_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip a list of Slack messages to essential fields."""
    return [_strip_message(m) for m in messages]


# ---------------------------------------------------------------------------
# Fetch threads from a channel
# ---------------------------------------------------------------------------
def fetch_recent_threads(
    channel_id: str,
    count: int = 5,
    oldest: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch the most recent messages from a channel.

    Returns up to ``count`` messages sorted newest-first by timestamp.
    Includes both threaded conversations (reply_count > 0) and standalone
    messages (reply_count == 0). Standalone messages are ingested as
    single-message notes.

    Args:
        channel_id: Slack channel ID.
        count: Maximum number of messages to return.
        oldest: If provided, only return messages newer than this Slack
            timestamp (exclusive). Used for incremental ingestion.
    """
    client = get_slack_client()
    messages: list[dict[str, Any]] = []
    cursor: str | None = None

    # Scale page count based on requested count (200 msgs/page, with buffer).
    max_pages = max(5, count // 100 + 2)
    for _ in range(max_pages):
        kwargs: dict[str, Any] = {
            "channel": channel_id,
            "limit": 200,
        }
        if cursor:
            kwargs["cursor"] = cursor
        if oldest:
            kwargs["oldest"] = oldest

        try:
            resp = client.conversations_history(**kwargs)
        except SlackApiError as exc:
            logger.error("Failed to fetch channel history: %s", exc)
            raise

        for msg in resp.get("messages", []):
            # Skip non-user messages (channel join/leave, bot metadata, etc.)
            if msg.get("subtype") is not None:
                continue
            messages.append(_strip_message(msg))

        # Stop paging once we have at least 2x the requested count
        # (enough buffer to ensure we've captured the true top-k)
        if len(messages) >= count * 2:
            break

        # Check for more pages
        metadata = resp.get("response_metadata", {})
        cursor = metadata.get("next_cursor")
        if not cursor:
            break

    # Sort newest-first by timestamp, take top count
    messages.sort(key=lambda m: float(m.get("ts", "0")), reverse=True)
    return messages[:count]


# ---------------------------------------------------------------------------
# Fetch full thread replies
# ---------------------------------------------------------------------------
def fetch_thread_messages(
    channel_id: str,
    thread_ts: str,
) -> list[dict[str, Any]]:
    """Fetch all messages in a thread (including the parent).

    Returns messages sorted chronologically.
    """
    client = get_slack_client()
    all_messages: list[dict[str, Any]] = []
    cursor: str | None = None

    while True:
        kwargs: dict[str, Any] = {
            "channel": channel_id,
            "ts": thread_ts,
            "limit": 200,
        }
        if cursor:
            kwargs["cursor"] = cursor

        try:
            resp = client.conversations_replies(**kwargs)
        except SlackApiError as exc:
            logger.error("Failed to fetch thread replies: %s", exc)
            raise

        all_messages.extend(_strip_message(m) for m in resp.get("messages", []))

        metadata = resp.get("response_metadata", {})
        cursor = metadata.get("next_cursor")
        if not cursor:
            break

    # Sort by timestamp
    all_messages.sort(key=lambda m: float(m.get("ts", "0")))
    return all_messages


# ---------------------------------------------------------------------------
# Format thread for LLM consumption
# ---------------------------------------------------------------------------
def format_thread_for_llm(messages: list[dict[str, Any]]) -> str:
    """Format a list of Slack messages into readable text for LLM processing.

    First batch-resolves every user ID found across all messages (authors
    and in-text mentions) so that the cache is warm. Then formats each
    message with human-readable names, timestamps, and clean text.
    """
    client = get_slack_client()

    # Batch-resolve all user IDs upfront (authors + mentions)
    _pre_resolve_users(client, messages)

    lines: list[str] = []
    for msg in messages:
        user_id = msg.get("user", "unknown")
        raw_text = msg.get("text", "")
        name = _resolve_user_name(client, user_id)

        ts = float(msg.get("ts", "0"))
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        time_str = dt.strftime("%Y-%m-%d %H:%M UTC")

        text = _humanise_text(client, raw_text)

        # Log if any user-ID-like tokens remain after humanisation
        remaining_ids = _BARE_USER_ID_RE.findall(text)
        if remaining_ids or name == user_id:
            logger.warning(
                "format_thread: author '%s' (raw=%s), "
                "remaining IDs in text after humanise: %s, "
                "raw_text_preview='%s', humanised_preview='%s'",
                name, user_id, remaining_ids,
                raw_text[:200], text[:200],
            )

        line = f"[{time_str}] {name}: {text}"

        # Append file attachment names so the LLM knows about shared docs
        files = msg.get("files")
        if files:
            file_names = ", ".join(f.get("name", "?") for f in files)
            line += f" [attached: {file_names}]"

        lines.append(line)

    result = "\n".join(lines)
    logger.info(
        "format_thread: %d messages formatted, total %d chars, "
        "preview='%s'",
        len(messages), len(result), result[:300],
    )
    return result


# ---------------------------------------------------------------------------
# Permalink
# ---------------------------------------------------------------------------
def get_thread_permalink(channel_id: str, thread_ts: str) -> str | None:
    """Get the permalink URL for a Slack thread."""
    client = get_slack_client()
    try:
        resp = client.chat_getPermalink(
            channel=channel_id,
            message_ts=thread_ts,
        )
        return resp.get("permalink")
    except SlackApiError as exc:
        logger.warning("Failed to get permalink: %s", exc)
        return None
