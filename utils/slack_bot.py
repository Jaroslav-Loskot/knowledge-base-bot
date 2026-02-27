"""Slack Socket Mode bot — auto-respond to questions and auto-ingest threads.

Feature 9:  When a new top-level message appears in a watched channel, embed
            the text, search the RAG DB, and reply in-thread with matches if
            the similarity exceeds the configured threshold.

Feature 10: When a message or reply arrives in a watched channel, schedule a
            debounced ingestion of that thread.  After the delay elapses with
            no new activity, the thread is processed through the full pipeline.

Feature 11: Admin users can DM the bot with commands to manage pages and
            channels (ingest, watch/unwatch, answer in channel, etc.).

Requires:
    SLACK_BOT_TOKEN  — Bot OAuth token  (xoxb-...)
    SLACK_APP_TOKEN  — App-level token  (xapp-...) for Socket Mode
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
from typing import Any

from slack_sdk import WebClient
from slack_sdk.socket_mode import SocketModeClient
from slack_sdk.socket_mode.request import SocketModeRequest
from slack_sdk.socket_mode.response import SocketModeResponse

logger = logging.getLogger("kb.slack_bot")

# ---------------------------------------------------------------------------
# Debounce tracker for Feature 10
# ---------------------------------------------------------------------------
# Key: "channel_id:thread_ts" → asyncio.TimerHandle
_pending_ingestions: dict[str, asyncio.TimerHandle] = {}
_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Default RAG system prompt core instructions
# ---------------------------------------------------------------------------
_DEFAULT_RAG_PROMPT = (
    "You are a helpful support assistant. Answer questions "
    "based solely on the provided knowledge base sources. "
    "Combine information from multiple sources into one clear, "
    "coherent answer. Be concise and direct."
)

_DEFAULT_RAG_PROMPT_CONVERSATIONAL = (
    "You are a helpful support assistant. Answer questions "
    "based on the conversation history and any provided "
    "knowledge base sources. Combine information from multiple "
    "sources into one clear, coherent answer. Be concise and direct."
)

_RAG_PROMPT_MAX_LENGTH = 2000

# Prefix to suppress bot auto-response in bot channels
SKIP_RESPONSE_PREFIX = "##"

_SLACK_MRKDWN_RULES = (
    "FORMAT YOUR RESPONSE USING SLACK MRKDWN SYNTAX ONLY:\n"
    "• *bold* for emphasis (NOT **bold**)\n"
    "• _italic_ for terms\n"
    "• `code` for inline code\n"
    "• Use bullet points with • or numbered lists (1. 2. 3.)\n"
    "• >quote for blockquotes\n"
    "• For tabular data, wrap an ASCII table in a code block "
    "so it renders in monospace and columns align:\n"
    "  ```\\n"
    "  | Col A    | Col B    |\\n"
    "  |----------|----------|\\n"
    "  | value    | value    |\\n"
    "  ```\n"
    "• Do NOT use markdown headings (## or #), bare markdown tables "
    "outside code blocks, or [text](url) links — Slack cannot render them."
)


def _get_custom_rag_prompt(db: Any) -> str | None:
    """Load the custom RAG system prompt from kb_metadata, or *None* if unset."""
    try:
        rows = db.select(
            "kb_metadata",
            columns="value",
            filters={"key": "rag_system_prompt"},
            limit=1,
        )
        return rows[0]["value"] if rows else None
    except Exception as exc:
        logger.debug("Failed to load custom RAG prompt: %s", exc)
        return None


def _build_rag_system_prompt(db: Any, *, conversational: bool = False) -> str:
    """Assemble the full RAG system prompt.

    Structure:
        [date/time] + [core instruction] + [mrkdwn rules] + [confluence tree]

    The core instruction is loaded from ``kb_metadata`` (key
    ``rag_system_prompt``).  Falls back to the built-in default when unset.
    """
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).strftime("%A, %Y-%m-%d %H:%M UTC")

    custom = _get_custom_rag_prompt(db)
    if custom:
        core = custom
        if conversational:
            core += (
                "\n\nYou also have access to the conversation "
                "history from this thread. Use it for context when relevant."
            )
    else:
        core = (
            _DEFAULT_RAG_PROMPT_CONVERSATIONAL
            if conversational
            else _DEFAULT_RAG_PROMPT
        )

    system_prompt = f"Current date and time: {now}\n\n{core}\n\n{_SLACK_MRKDWN_RULES}"

    try:
        from .confluence_pipeline import get_confluence_tree

        tree = get_confluence_tree(db)
        if tree:
            system_prompt += f"\n\nConfluence knowledge base structure:\n{tree}"
    except Exception:
        pass  # tree is optional context

    return system_prompt


# ---------------------------------------------------------------------------
# @mention helper
# ---------------------------------------------------------------------------
_BOT_MENTION_RE: re.Pattern | None = None  # compiled lazily


def _strip_bot_mention(text: str, bot_user_id: str) -> str:
    """Remove ``<@bot_user_id>`` from *text* and strip extra whitespace."""
    global _BOT_MENTION_RE
    if _BOT_MENTION_RE is None:
        _BOT_MENTION_RE = re.compile(rf"<@{re.escape(bot_user_id)}>")
    return _BOT_MENTION_RE.sub("", text).strip()


# ---------------------------------------------------------------------------
# Watched channels helper
# ---------------------------------------------------------------------------
def _get_watched_channels() -> dict[str, bool]:
    """Return a mapping of active channel IDs to their is_bot_channel flag."""
    try:
        from .db import get_db_client

        db = get_db_client()
        channels = db.select(
            "kb_channels",
            columns="channel_id,is_bot_channel",
            filters={"is_active": True},
        )
        return {ch["channel_id"]: ch.get("is_bot_channel", False) for ch in channels}
    except Exception as exc:
        logger.warning("Failed to load watched channels: %s", exc)
        return {}


# ---------------------------------------------------------------------------
# RAG context builder (shared by auto-respond and bot-channel reply)
# ---------------------------------------------------------------------------

def _build_rag_context(
    db: Any,
    results: list[dict[str, Any]],
) -> tuple[list[str], list[tuple[str, str]], dict[int, str]]:
    """Build context parts and source links from search results.

    For Confluence chunks, also fetches neighboring chunks (±1) from the
    same page so the LLM sees surrounding context even when the matching
    chunk is mid-table or mid-section.

    Returns:
        (context_parts, sources, source_num_to_link) where:
        - sources is a deduplicated list of (link, label) tuples
        - source_num_to_link maps 1-based source number → link URL
    """
    import json

    context_parts: list[str] = []
    sources: list[tuple[str, str]] = []  # (url, label) deduplicated
    source_num_to_link: dict[int, str] = {}  # 1-based source num → link
    # Track which page+chunk combos we've already included to avoid dupes
    seen_chunks: set[tuple[str, int]] = set()

    seen_links: set[str] = set()  # deduplicate source URLs

    for i, row in enumerate(results, 1):
        source_type = row.get("source_type", "slack")
        similarity = row.get("similarity", 0)
        content = row.get("content") or {}
        if isinstance(content, str):
            content = json.loads(content)
        link = row.get("source_link")

        if source_type == "confluence":
            heading = content.get("heading", "")
            chunk_text = content.get("chunk_text", "")
            title = row.get("title", "")
            path = content.get("path", "")
            page_id = row.get("source_id", "")
            label = f"Confluence: {path}" if path else f"Confluence page: {title}"
            if heading:
                label += f" > {heading}"

            # Fetch neighbor chunks from the same page for more context
            full_text = _get_chunk_with_neighbors(
                db, page_id, chunk_text, seen_chunks,
            )

            context_parts.append(
                f"Source {i} ({label}):\n{full_text}"
            )
        else:
            problem = content.get("problem", "")
            resolution = content.get("resolution", "")
            context_parts.append(
                f"Source {i} (Slack thread):\n"
                f"  Problem: {problem}\n"
                f"  Resolution: {resolution or 'No resolution yet'}"
            )

        # Track per-source-number link (for SOURCES_USED parsing)
        if link:
            source_num_to_link[i] = link

        # Deduplicate source links (multiple chunks from same page)
        if link and link not in seen_links:
            seen_links.add(link)
            if source_type == "confluence":
                label = content.get("path") or row.get("title") or "Confluence page"
            else:
                label = "Slack thread"
            sources.append((link, label))

    return context_parts, sources, source_num_to_link


def _get_chunk_with_neighbors(
    db: Any,
    page_id: str,
    matched_chunk_text: str,
    seen_chunks: set[tuple[str, int]],
) -> str:
    """Return the matched chunk plus its neighbors from the same page.

    Fetches all chunks for the page, finds the one matching
    ``matched_chunk_text``, and returns it with ±1 neighbor chunks
    concatenated.  For table-row chunks (text starting with ``|``),
    the window expands to include **all** chunks that share the same
    heading, effectively reconstructing the full table for context.

    Skips chunks already included via ``seen_chunks``.
    """
    if not page_id:
        return matched_chunk_text

    try:
        all_chunks = db.select(
            "kb_confluence_chunks",
            columns="chunk_index,heading,chunk_text",
            filters={"page_id": page_id, "status": "processed"},
            order="chunk_index",
        )
    except Exception:
        return matched_chunk_text

    if not all_chunks:
        return matched_chunk_text

    # Find the matched chunk's index and heading
    matched_idx: int | None = None
    matched_heading: str = ""
    for ch in all_chunks:
        if ch["chunk_text"] == matched_chunk_text:
            matched_idx = ch["chunk_index"]
            matched_heading = ch.get("heading", "")
            break

    if matched_idx is None:
        return matched_chunk_text

    # Determine if matched chunk is a table row (starts with "|")
    is_table_row = matched_chunk_text.lstrip().startswith("|")

    # Gather neighbors — skip already-seen
    parts: list[str] = []
    for ch in all_chunks:
        idx = ch["chunk_index"]
        heading = ch.get("heading", "")

        if is_table_row:
            # For table rows: include all chunks with the same heading
            # (reconstructs the full table for LLM context)
            if heading != matched_heading:
                continue
        else:
            # Normal chunks: ±1 neighbor window
            if abs(idx - matched_idx) > 1:
                continue

        key = (page_id, idx)
        if key in seen_chunks:
            continue
        seen_chunks.add(key)

        text = ch["chunk_text"]
        if heading and idx != matched_idx and not is_table_row:
            parts.append(f"[{heading}]\n{text}")
        else:
            parts.append(text)

    return "\n\n".join(parts) if parts else matched_chunk_text


def _extract_used_sources(
    reply_text: str,
    all_sources: list[tuple[str, str]],
    source_num_to_link: dict[int, str] | None = None,
) -> tuple[str, list[tuple[str, str]]]:
    """Parse the SOURCES_USED line from the LLM response.

    The LLM is instructed to end its response with a line like:
    ``SOURCES_USED: 1, 3, 5``

    This function strips that line from the reply and returns only
    the cited (link, label) pairs, deduplicated.

    Args:
        reply_text: Raw LLM response including the SOURCES_USED line.
        all_sources: Deduplicated (link, label) pairs from RAG context.
        source_num_to_link: Maps 1-based source number → link URL
            (from ``_build_rag_context``). Used to resolve which
            deduplicated source each number refers to.

    If the SOURCES_USED marker is missing entirely (e.g. LLM forgot or
    streaming was truncated), falls back to returning all sources so the
    user always sees attribution. If the marker is present but empty
    (``SOURCES_USED:`` with no numbers), respects that as "no sources."
    """
    lines = reply_text.rstrip().split("\n")
    used_indices: set[int] = set()
    clean_lines = lines
    marker_found = False

    # Search last few lines for the SOURCES_USED marker
    for j in range(len(lines) - 1, max(len(lines) - 4, -1), -1):
        line = lines[j].strip()
        if line.upper().startswith("SOURCES_USED:"):
            marker_found = True
            raw = line.split(":", 1)[1]
            for part in raw.split(","):
                part = part.strip()
                if part.isdigit():
                    used_indices.add(int(part))
            clean_lines = lines[:j]
            break

    clean_text = "\n".join(clean_lines).rstrip()

    if not used_indices:
        # Marker found but empty → LLM explicitly says "no sources"
        if marker_found:
            return clean_text, []
        # Marker missing entirely → fall back to all sources
        return clean_text, list(all_sources)

    # Resolve cited source numbers → links, then find the matching
    # (link, label) pair from the deduplicated sources list.
    used_links: set[str] = set()

    if source_num_to_link:
        for idx in used_indices:
            link = source_num_to_link.get(idx)
            if link:
                used_links.add(link)

    # Build final list preserving original order, only for cited links
    used: list[tuple[str, str]] = []
    for link, label in all_sources:
        if link in used_links:
            used.append((link, label))

    # All cited numbers were invalid (hallucinated) → fall back to all
    if not used and all_sources:
        return clean_text, list(all_sources)

    return clean_text, used


# ---------------------------------------------------------------------------
# Shared helpers: RAG search, degraded message throttle
# ---------------------------------------------------------------------------

_DEGRADED_MESSAGE = (
    ":warning: I'm having trouble connecting to my knowledge base right now. "
    "Please try again in a few minutes, or ask a teammate for help."
)
_last_degraded_notice: dict[str, float] = {}  # channel_id -> monotonic time
_DEGRADED_COOLDOWN = 300  # 5 minutes between degradation notices per channel


def _should_post_degraded_notice(channel_id: str) -> bool:
    """Return True if enough time has elapsed since the last degradation notice."""
    import time as _time
    now = _time.monotonic()
    last = _last_degraded_notice.get(channel_id, 0)
    if now - last >= _DEGRADED_COOLDOWN:
        _last_degraded_notice[channel_id] = now
        return True
    return False


def _save_feedback_context(
    db: Any,
    channel_id: str,
    message_ts: str,
    query: str,
    results: list[dict[str, Any]] | None,
) -> None:
    """Save query + result IDs for later feedback attribution."""
    result_ids = [r.get("id") for r in (results or []) if r.get("id")]
    if not result_ids:
        return
    try:
        db.insert("kb_feedback_context", {
            "channel_id": channel_id,
            "message_ts": message_ts,
            "query": query[:500],
            "search_result_ids": result_ids,
        })
    except Exception as exc:
        logger.warning("Failed to save feedback context: %s", exc)


def _record_knowledge_gap(
    db: Any,
    query_text: str,
    query_embedding: list[float],
    best_similarity: float | None,
    channel_id: str,
) -> None:
    """Record or increment a knowledge gap entry.

    Uses vector similarity on gap embeddings to deduplicate — semantically
    similar queries cluster into the same gap automatically.
    """
    from datetime import datetime, timezone

    from .settings import get_settings

    s = get_settings()

    # Check for an existing similar open gap
    similar = db.call_rpc("kb_find_similar_gap", {
        "query_embedding": str(query_embedding),
        "similarity_threshold": s.gap_dedup_threshold,
    })

    if similar:
        # Increment existing gap
        gap = similar[0]
        db.update(
            "kb_gaps",
            data={
                "hit_count": gap["hit_count"] + 1,
                "last_seen_at": datetime.now(timezone.utc).isoformat(),
            },
            filters={"id": gap["id"]},
        )
        logger.debug("Incremented gap %s (hit_count=%d)", gap["id"], gap["hit_count"] + 1)
    else:
        # Create new gap
        db.insert("kb_gaps", {
            "query_text": query_text[:500],
            "embedding": str(query_embedding),
            "best_similarity": best_similarity,
            "channel_id": channel_id,
            "sample_queries": [query_text[:500]],
        })
        logger.debug("Created new knowledge gap for: %s", query_text[:80])

    try:
        from .metrics import GAPS_RECORDED_TOTAL
        GAPS_RECORDED_TOTAL.inc()
    except Exception:
        pass


def _search_rag(
    db: Any,
    query_text: str,
    query_embedding: list[float],
    match_count: int,
    threshold: float,
) -> list[dict[str, Any]]:
    """Execute a RAG search using the configured search strategy.

    Uses hybrid search (vector + full-text) when enabled, otherwise
    pure vector search.
    """
    from .settings import get_settings
    s = get_settings()

    rpc_params: dict[str, Any] = {
        "query_embedding": str(query_embedding),
        "match_count": match_count,
        "similarity_threshold": threshold,
    }

    if s.hybrid_search_enabled:
        rpc_params["query_text"] = query_text.strip()
        rpc_params["vector_weight"] = s.hybrid_search_vector_weight
        rpc_name = "kb_search_hybrid"
    else:
        rpc_name = "kb_search_all"

    results = db.call_rpc(rpc_name, rpc_params)

    # Apply feedback-driven boosting (if enabled)
    if s.feedback_boost_enabled and results:
        from .feedback_boost import apply_feedback_boost
        results = apply_feedback_boost(
            results, db,
            boost_weight=s.feedback_boost_weight,
            penalty_weight=s.feedback_penalty_weight,
            feedback_window_days=s.feedback_window_days,
        )

    return results


def _get_confidence_level(results: list[dict[str, Any]] | None) -> str:
    """Determine confidence level from RAG search results.

    Returns ``"high"``, ``"medium"``, or ``"low"`` based on the best
    similarity score among the results.
    """
    from .settings import get_settings

    s = get_settings()
    if not results:
        return "low"
    best_sim = max((r.get("similarity", 0) for r in results), default=0)
    if best_sim >= s.confidence_high_threshold:
        return "high"
    return "medium"


# ---------------------------------------------------------------------------
# Feature 9: Auto-respond
# ---------------------------------------------------------------------------
def _auto_respond(web_client: WebClient, channel_id: str, thread_ts: str, text: str) -> None:
    """Search the RAG DB and reply in-thread with a streamed response."""
    from .health import get_db_breaker, get_llm_breaker
    from .settings import get_settings

    db_breaker = get_db_breaker()
    llm_breaker = get_llm_breaker()

    # Circuit breaker: skip if services are known to be down
    if not db_breaker.allow_request() or not llm_breaker.allow_request():
        logger.warning(
            "Auto-respond skipped: circuit breaker open (db=%s, llm=%s)",
            db_breaker.state.value, llm_breaker.state.value,
        )
        try:
            from .metrics import AUTO_RESPOND_TOTAL
            AUTO_RESPOND_TOTAL.labels(status="circuit_open").inc()
        except Exception:
            pass
        return

    s = get_settings()
    threshold = s.slack_auto_respond_threshold
    match_count = s.slack_auto_respond_match_count

    # Post an initial status message so the user sees immediate activity
    msg_ts = _post_status(web_client, channel_id, thread_ts, _STATUS_THINKING)

    try:
        from .client import chat_completion_stream, get_embedding
        from .db import get_db_client

        try:
            db = get_db_client()
            db_breaker.record_success()
        except Exception as exc:
            db_breaker.record_failure()
            raise

        # Optionally rewrite query for better search
        search_text = text.strip()
        if s.query_rewrite_enabled:
            from .llm_utils import rewrite_search_query
            search_text = rewrite_search_query(search_text)

        try:
            query_embedding = get_embedding(text=search_text)
            llm_breaker.record_success()
        except Exception as exc:
            llm_breaker.record_failure()
            raise

        try:
            results = _search_rag(db, search_text, query_embedding, match_count, threshold)
        except Exception as exc:
            db_breaker.record_failure()
            raise

        has_results = bool(results)

        if not has_results:
            logger.debug("No matches above threshold for message in %s", channel_id)
            try:
                from .metrics import AUTO_RESPOND_TOTAL
                AUTO_RESPOND_TOTAL.labels(status="no_match").inc()
            except Exception:
                pass

        # Knowledge gap detection
        if s.gap_detection_enabled:
            best_sim = max((r.get("similarity", 0) for r in results), default=None) if results else None
            is_gap = not has_results or (best_sim is not None and best_sim < s.gap_similarity_threshold)
            if is_gap:
                try:
                    _record_knowledge_gap(
                        db=db,
                        query_text=text.strip(),
                        query_embedding=query_embedding,
                        best_similarity=best_sim,
                        channel_id=channel_id,
                    )
                except Exception as exc:
                    logger.debug("Failed to record knowledge gap: %s", exc)

        # Determine confidence level for the response
        confidence = _get_confidence_level(results)

        if has_results:
            context_parts, sources, source_num_to_link = _build_rag_context(db, results)
            context_block = "\n\n".join(context_parts)
            confidence_hint = ""
            if confidence == "medium":
                confidence_hint = (
                    "\n\nNote: the knowledge base sources are only a partial match "
                    "for this question. Be upfront about any uncertainty and let "
                    "the user know they may want to consult the team if the answer "
                    "doesn't fully resolve their question."
                )
            llm_prompt = (
                f"User question:\n{text}\n\n"
                f"Relevant knowledge base sources ({len(context_parts)} matches):\n{context_block}\n\n"
                "Synthesize a single, comprehensive answer using ONLY the "
                "sources that are relevant to the question. Ignore irrelevant "
                "sources entirely. Merge complementary details from relevant "
                "sources — don't repeat or list each source separately. "
                "If sources conflict, prefer the most specific one and note "
                "the discrepancy. If they don't fully answer the question, "
                "say what you can and note what's uncertain."
                f"{confidence_hint}\n\n"
                "IMPORTANT: On the very last line of your response, write "
                "exactly: SOURCES_USED: followed by the comma-separated "
                "numbers of sources you actually used (e.g. SOURCES_USED: 1, 3). "
                "Do not include sources you did not use."
            )
        else:
            context_parts, sources, source_num_to_link = [], [], {}
            llm_prompt = (
                f"User question:\n{text}\n\n"
                "No relevant results were found in the knowledge base for this question. "
                "Let the user know that you searched the knowledge base but couldn't find "
                "a matching answer. Briefly suggest they try rephrasing their question, "
                "using different keywords, or reaching out to the team directly for help. "
                "Keep the tone friendly and helpful.\n\n"
                "IMPORTANT: On the very last line write exactly: SOURCES_USED:"
            )

        # Build system prompt (uses custom prompt from kb_metadata if set)
        system_prompt = _build_rag_system_prompt(db, conversational=False)

        # Stream the LLM response
        try:
            stream = chat_completion_stream(
                user_prompt=llm_prompt,
                system_prompt=system_prompt,
                temperature=0.3,
                max_tokens=1024,
            )
            reply_text = _stream_llm_to_slack(
                web_client, channel_id, msg_ts, stream,
            )
            llm_breaker.record_success()
        except Exception as exc:
            llm_breaker.record_failure()
            logger.error("LLM streaming failed: %s", exc)
            _update_message(web_client, channel_id, msg_ts, _DEGRADED_MESSAGE)
            return

        # Extract cited source numbers and strip the SOURCES_USED line
        reply_text, used_sources = _extract_used_sources(reply_text, sources, source_num_to_link)

        if used_sources:
            source_lines = "\n".join(
                f"• <{link}|{label}>" for link, label in used_sources
            )
            reply_text += f"\n\n*Sources:*\n{source_lines}"

        # Final update: replace with blocks (properly split) + feedback buttons
        confidence_for_blocks = confidence if s.confidence_indicator_enabled else None
        blocks = _build_response_blocks(
            reply_text, include_feedback_buttons=True,
            confidence_level=confidence_for_blocks,
        )
        _update_message(web_client, channel_id, msg_ts, reply_text, blocks=blocks)

        # Save feedback context so button clicks can populate query + result IDs
        _save_feedback_context(db, channel_id, msg_ts, text.strip(), results)

        logger.info(
            "Auto-responded (streamed) in %s thread %s with %d match(es), %d sources cited, confidence=%s",
            channel_id, thread_ts, len(results or []), len(used_sources), confidence,
        )
        try:
            from .metrics import AUTO_RESPOND_TOTAL
            AUTO_RESPOND_TOTAL.labels(status="replied").inc()
        except Exception:
            pass

    except Exception as exc:
        logger.error("Auto-respond failed for %s/%s: %s", channel_id, thread_ts, exc)
        try:
            from .metrics import AUTO_RESPOND_TOTAL
            AUTO_RESPOND_TOTAL.labels(status="error").inc()
        except Exception:
            pass
        # Update the status message to show degradation
        try:
            _update_message(web_client, channel_id, msg_ts, _DEGRADED_MESSAGE)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Bot channel: thread history builder
# ---------------------------------------------------------------------------
def _build_thread_history(
    channel_id: str,
    thread_ts: str,
    bot_user_id: str,
) -> tuple[list[dict[str, str]], str, list[str]]:
    """Fetch thread messages and build a conversation history for the LLM.

    Returns (history, original_question, prior_sources) where history covers
    all messages except the latest user message, and prior_sources contains
    any Slack links found in the bot's previous messages.
    """
    import re

    from .slack import fetch_thread_messages, get_slack_client, _humanise_text, _pre_resolve_users

    messages = fetch_thread_messages(channel_id, thread_ts)
    if not messages:
        return [], "", []

    # Batch-resolve user IDs so _humanise_text can replace mentions
    client = get_slack_client()
    _pre_resolve_users(client, messages)

    original_question = _humanise_text(client, messages[0].get("text", ""))

    # All messages except the last one (the triggering follow-up)
    history: list[dict[str, str]] = []
    prior_sources: list[str] = []
    _slack_link_re = re.compile(r"<(https?://[^|>]+)\|[^>]+>")

    for msg in messages[:-1]:
        raw_text = msg.get("text", "")
        if not raw_text.strip():
            continue
        is_bot = msg.get("user") == bot_user_id

        # Extract source links BEFORE humanising (from raw Slack markup)
        if is_bot:
            prior_sources.extend(_slack_link_re.findall(raw_text))

        # Clean up Slack markup for the LLM
        clean_text = _humanise_text(client, raw_text)
        role = "assistant" if is_bot else "user"
        history.append({"role": role, "content": clean_text})

    return history, original_question, prior_sources


# ---------------------------------------------------------------------------
# Bot channel: conversational thread reply
# ---------------------------------------------------------------------------
def _bot_channel_reply(
    web_client: WebClient,
    channel_id: str,
    thread_ts: str,
    text: str,
    bot_user_id: str,
) -> None:
    """Handle a thread follow-up in a bot channel with streamed response."""
    from .client import chat_completion_stream, get_embedding
    from .db import get_db_client
    from .health import get_db_breaker, get_llm_breaker
    from .settings import get_settings

    db_breaker = get_db_breaker()
    llm_breaker = get_llm_breaker()

    if not db_breaker.allow_request() or not llm_breaker.allow_request():
        logger.warning(
            "Bot reply skipped: circuit breaker open (db=%s, llm=%s)",
            db_breaker.state.value, llm_breaker.state.value,
        )
        if _should_post_degraded_notice(channel_id):
            try:
                web_client.chat_postMessage(
                    channel=channel_id, thread_ts=thread_ts, text=_DEGRADED_MESSAGE,
                )
            except Exception:
                pass
        return

    s = get_settings()

    # Post an initial status message
    msg_ts = _post_status(web_client, channel_id, thread_ts, _STATUS_THINKING)

    try:
        # 1. Build conversation history from the thread
        history, _original_question, _prior_sources = _build_thread_history(
            channel_id, thread_ts, bot_user_id
        )

        # 2. Fresh RAG search on the latest user message
        try:
            db = get_db_client()
            db_breaker.record_success()
        except Exception as exc:
            db_breaker.record_failure()
            raise

        # Optionally rewrite query for better search
        search_text = text.strip()
        if s.query_rewrite_enabled:
            from .llm_utils import rewrite_search_query
            search_text = rewrite_search_query(search_text)

        try:
            query_embedding = get_embedding(text=search_text)
            llm_breaker.record_success()
        except Exception as exc:
            llm_breaker.record_failure()
            raise

        try:
            results = _search_rag(
                db, search_text, query_embedding,
                s.slack_auto_respond_match_count, s.slack_auto_respond_threshold,
            )
        except Exception as exc:
            db_breaker.record_failure()
            raise

        # 3. Determine confidence level
        confidence = _get_confidence_level(results)

        # 4. Build RAG context block (with neighbor chunks)
        context_parts, sources, source_num_to_link = _build_rag_context(db, results or [])

        # 5. Compose user prompt
        context_block = "\n\n".join(context_parts)
        if context_block:
            confidence_hint = ""
            if confidence == "medium":
                confidence_hint = (
                    "\n\nNote: the knowledge base sources are only a partial match "
                    "for this question. Be upfront about any uncertainty and let "
                    "the user know they may want to consult the team if the answer "
                    "doesn't fully resolve their question."
                )
            llm_prompt = (
                f"Follow-up question:\n{text}\n\n"
                f"Relevant knowledge base sources ({len(context_parts)} matches):\n{context_block}\n\n"
                "Based on the conversation history and the knowledge base "
                "sources above, synthesize a single, comprehensive answer "
                "using ONLY the sources that are relevant. Ignore irrelevant "
                "sources entirely. Combine information from relevant sources "
                "— don't list them separately."
                f"{confidence_hint}\n\n"
                "IMPORTANT: On the very last line of your response, write "
                "exactly: SOURCES_USED: followed by the comma-separated "
                "numbers of sources you actually used (e.g. SOURCES_USED: 1, 3). "
                "Do not include sources you did not use."
            )
        else:
            llm_prompt = (
                f"Follow-up question:\n{text}\n\n"
                "Based on the conversation history, write a concise, direct answer."
            )

        # 6. Build system prompt (uses custom prompt from kb_metadata if set)
        system_prompt = _build_rag_system_prompt(db, conversational=True)

        # 7. Stream the LLM response
        try:
            stream = chat_completion_stream(
                user_prompt=llm_prompt,
                system_prompt=system_prompt,
                history=history,
                temperature=0.3,
                max_tokens=1024,
            )
            reply_text = _stream_llm_to_slack(
                web_client, channel_id, msg_ts, stream,
            )
            llm_breaker.record_success()
        except Exception as exc:
            llm_breaker.record_failure()
            raise

        # 8. Extract only the sources the LLM actually cited
        reply_text, used_sources = _extract_used_sources(reply_text, sources, source_num_to_link)

        if used_sources:
            source_lines = "\n".join(
                f"• <{link}|{label}>" for link, label in used_sources
            )
            reply_text += f"\n\n*Sources:*\n{source_lines}"

        # 9. Final update with blocks + feedback buttons
        confidence_for_blocks = confidence if s.confidence_indicator_enabled else None
        blocks = _build_response_blocks(
            reply_text, include_feedback_buttons=True,
            confidence_level=confidence_for_blocks,
        )
        _update_message(web_client, channel_id, msg_ts, reply_text, blocks=blocks)

        # Save feedback context so button clicks can populate query + result IDs
        _save_feedback_context(db, channel_id, msg_ts, text.strip(), results)

        logger.info(
            "Bot channel reply (streamed) in %s thread %s (history=%d msgs, rag=%d matches, confidence=%s)",
            channel_id, thread_ts, len(history), len(results or []), confidence,
        )

    except Exception as exc:
        logger.error("Bot channel reply failed for %s/%s: %s", channel_id, thread_ts, exc)
        try:
            _update_message(web_client, channel_id, msg_ts, _DEGRADED_MESSAGE)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Feature 11: DM command interface
# ---------------------------------------------------------------------------

_CHANNEL_REF_RE = re.compile(r"<#(C[A-Za-z0-9]+)(?:\|([^>]+))?>")
_SLACK_URL_RE = re.compile(r"https?://[^/]+\.slack\.com/archives/(C[A-Za-z0-9]+)")


def _get_admin_user_ids() -> set[str]:
    """Return the set of Slack user IDs allowed to send DM commands."""
    from .settings import get_settings

    raw = get_settings().slack_admin_user_ids
    if not raw:
        return set()
    return {uid.strip() for uid in raw.split(",") if uid.strip()}


# Admin command detection — split into exact-match and prefix-match to avoid
# false positives like "status of my project?" being treated as the "status"
# command.  Only commands that take arguments use prefix matching.
def _is_admin_command(text: str) -> bool:
    """Return True if *text* starts with ``!`` (the command prefix).

    All admin commands use the ``!`` prefix (e.g. ``!sync``, ``!ingest <url>``).
    The only exception is ``help``, which is handled separately before this
    check so that users can type plain ``help`` without a prefix.
    """
    return text.strip().startswith("!")


def _handle_dm(
    web_client: WebClient,
    channel_id: str,
    user_id: str,
    text: str,
    message_ts: str = "",
    thread_ts: str | None = None,
    bot_user_id: str = "",
) -> None:
    """Handle an incoming DM — route to admin commands or RAG Q&A.

    Admin commands (ingest, watch, …) require the user to be in the
    admin list.  Everything else is treated as a knowledge-base question
    and answered the same way as in a bot channel.
    """
    stripped = text.strip()

    # ! commands work anywhere (top-level or in threads)
    if _is_admin_command(stripped):
        command_text = stripped[1:].strip()
        reply_ts = thread_ts or message_ts
        _handle_admin_command(
            web_client, channel_id, user_id, command_text, reply_ts,
        )
        return

    # Thread replies are treated as follow-up questions
    if thread_ts:
        _bot_channel_reply(web_client, channel_id, thread_ts, stripped, bot_user_id)
        return

    # Otherwise treat as a question — use the auto-respond flow
    _auto_respond(web_client, channel_id, message_ts, stripped)


def _handle_admin_command(
    web_client: WebClient,
    channel_id: str,
    user_id: str,
    text: str,
    message_ts: str = "",
) -> None:
    """Parse and execute a DM admin command (requires authorization)."""
    thread = message_ts or None
    lower = text.lower()

    # help and version are available to everyone (no admin check)
    if lower == "help":
        _dm_help(web_client, channel_id, message_ts)
        return
    if lower == "version":
        _dm_version(web_client, channel_id, message_ts)
        return

    admins = _get_admin_user_ids()
    if admins and user_id not in admins:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text="Sorry, you are not authorized to use admin commands.",
        )
        return

    try:
        if lower == "status":
            _dm_status(web_client, channel_id, message_ts)
        elif lower == "pages":
            _dm_pages(web_client, channel_id, message_ts)
        elif lower == "channels":
            _dm_channels(web_client, channel_id, message_ts=message_ts)
        elif lower == "channels all":
            _dm_channels(web_client, channel_id, message_ts=message_ts, show_all=True)
        elif lower.startswith("reingest tree "):
            _dm_reingest(web_client, channel_id, text[14:].strip(), include_descendants=True, message_ts=message_ts)
        elif lower.startswith("reingest "):
            _dm_reingest(web_client, channel_id, text[9:].strip(), include_descendants=False, message_ts=message_ts)
        elif lower.startswith("hard ingest "):
            _dm_hard_ingest_slack(web_client, channel_id, text[12:].strip(), message_ts)
        elif lower.startswith("ingest tree "):
            _dm_ingest_tree(web_client, channel_id, text[12:].strip(), message_ts)
        elif lower.startswith("ingest "):
            arg = text[7:].strip()
            if _parse_channel_ref(arg)[0]:
                _dm_ingest_slack(web_client, channel_id, arg, message_ts)
            else:
                _dm_ingest(web_client, channel_id, arg, message_ts)
        elif lower.startswith("unwatch tree "):
            _dm_unwatch_tree(web_client, channel_id, text[13:].strip(), message_ts)
        elif lower.startswith("unwatch "):
            arg = text[8:].strip()
            keep = arg.lower().endswith(" keep")
            clean_arg = arg[:-5].strip() if keep else arg
            if _parse_channel_ref(clean_arg)[0]:
                _dm_unwatch_channel(web_client, channel_id, clean_arg, keep=keep, message_ts=message_ts)
            else:
                _dm_unwatch(web_client, channel_id, clean_arg, message_ts)
        elif lower.startswith("stop watching tree "):
            _dm_unwatch_tree(web_client, channel_id, text[19:].strip(), message_ts)
        elif lower.startswith("stop watching "):
            arg = text[14:].strip()
            keep = arg.lower().endswith(" keep")
            clean_arg = arg[:-5].strip() if keep else arg
            if _parse_channel_ref(clean_arg)[0]:
                _dm_unwatch_channel(web_client, channel_id, clean_arg, keep=keep, message_ts=message_ts)
            else:
                _dm_unwatch(web_client, channel_id, clean_arg, message_ts)
        elif lower.startswith("watch "):
            _dm_watch_channel(web_client, channel_id, text[6:].strip(), message_ts)
        elif lower.startswith("answer in "):
            _dm_answer_in(web_client, channel_id, text[10:].strip(), message_ts)
        elif lower.startswith("stop answering in "):
            _dm_stop_answering(web_client, channel_id, text[18:].strip(), message_ts)
        elif lower == "health":
            _dm_health(web_client, channel_id, message_ts)
        elif lower == "feedback":
            _dm_feedback(web_client, channel_id, message_ts)
        elif lower.startswith("gaps dismiss "):
            num_str = text.split()[-1]
            if num_str.isdigit():
                _dm_gaps_dismiss(web_client, channel_id, user_id, int(num_str), message_ts)
            else:
                web_client.chat_postMessage(
                    channel=channel_id,
                    thread_ts=thread,
                    text="Usage: `!gaps dismiss <number>` (number from `!gaps` list)",
                )
        elif lower == "gaps" or lower.startswith("gaps "):
            parts = text.split(maxsplit=1)
            limit = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 10
            _dm_gaps(web_client, channel_id, message_ts, limit=limit)
        elif lower == "sync":
            _dm_sync(web_client, channel_id, message_ts)
        elif lower.startswith("broadcast "):
            _dm_broadcast(web_client, channel_id, text[10:].strip(), user_id, message_ts)
        elif lower.startswith("set prompt"):
            _dm_set_prompt(web_client, channel_id, text[11:].strip(), message_ts)
        elif lower == "get prompt":
            _dm_get_prompt(web_client, channel_id, message_ts)
        elif lower == "reset prompt":
            _dm_reset_prompt(web_client, channel_id, message_ts)
        else:
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread,
                text=(
                    f"Unknown command: `{text}`\n"
                    "Type *help* to see available commands."
                ),
            )
    except Exception as exc:
        logger.error("DM command failed (%s): %s", text, exc)
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=f"Oops, I ran into an error.\n```\n{exc}\n```",
        )


def _dm_set_prompt(
    web_client: WebClient,
    channel_id: str,
    prompt_text: str,
    message_ts: str = "",
) -> None:
    """Handle ``!set prompt <text>`` — store a custom RAG system prompt."""
    from .confluence_pipeline import _save_metadata
    from .db import get_db_client

    thread = message_ts or None

    if not prompt_text.strip():
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=(
                "Please provide the prompt text after the command.\n"
                "Usage: `!set prompt <your custom instructions>`\n\n"
                "Example:\n>`!set prompt You are a friendly IT helpdesk assistant. "
                "Answer questions using the provided knowledge base. Be thorough "
                "but keep answers under 3 paragraphs.`"
            ),
        )
        return

    prompt_text = prompt_text.strip()
    if len(prompt_text) > _RAG_PROMPT_MAX_LENGTH:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=(
                f"Prompt is too long ({len(prompt_text)} characters). "
                f"Maximum is {_RAG_PROMPT_MAX_LENGTH} characters."
            ),
        )
        return

    db = get_db_client()
    _save_metadata(db, "rag_system_prompt", prompt_text)

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread,
        text=(
            ":white_check_mark: Custom prompt saved.\n\n"
            f"*New prompt:*\n>{prompt_text}\n\n"
            "_This prompt will be used for all future responses. "
            "Use `!get prompt` to view it or `!reset prompt` to restore the default._"
        ),
    )


def _dm_get_prompt(
    web_client: WebClient,
    channel_id: str,
    message_ts: str = "",
) -> None:
    """Handle ``!get prompt`` — show the current RAG system prompt."""
    from .db import get_db_client

    thread = message_ts or None
    db = get_db_client()
    custom = _get_custom_rag_prompt(db)

    if custom:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=(
                "*Current custom prompt:*\n"
                f">{custom}\n\n"
                "_Use `!reset prompt` to restore the default._"
            ),
        )
    else:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=(
                "*Using default prompt (no custom prompt set):*\n"
                f">{_DEFAULT_RAG_PROMPT}\n\n"
                "_Use `!set prompt <text>` to customize._"
            ),
        )


def _dm_reset_prompt(
    web_client: WebClient,
    channel_id: str,
    message_ts: str = "",
) -> None:
    """Handle ``!reset prompt`` — revert to the built-in default prompt."""
    from .db import get_db_client

    thread = message_ts or None
    db = get_db_client()

    try:
        db.delete("kb_metadata", filters={"key": "rag_system_prompt"})
    except Exception:
        pass  # row may not exist; that's fine

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread,
        text=(
            ":white_check_mark: Prompt reset to default.\n\n"
            f"*Default prompt:*\n>{_DEFAULT_RAG_PROMPT}"
        ),
    )


def _dm_help(web_client: WebClient, channel_id: str, message_ts: str = "") -> None:
    """Send help message with available commands."""
    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=message_ts or None,
        text=(
            "*Knowledge Base Bot* :books:\n\n"
            "I'm a support knowledge base bot. I learn from Slack threads "
            "and Confluence pages — extracting problems, resolutions, and "
            "useful information — so you can search it all with a simple "
            "question.\n\n"
            "*How to use:*\n"
            "Just type your question and I'll search the knowledge base "
            "to find an answer. You can follow up in the same thread to "
            "continue the conversation.\n"
            "_Tip: Start a message with `##` in a bot channel to post "
            "without triggering a response._\n"
            "  `help` — Show this message\n"
            "  `version` — Show bot version\n\n"
            "_Admin commands below require admin access and use a `!` prefix._\n\n"
            "*Slack channels:*\n"
            "  `!watch #channel [N]` — Watch a channel and ingest N recent threads (default 50)\n"
            "  `!unwatch #channel` — Stop watching and hide threads (auto-deleted after 30d)\n"
            "  `!unwatch #channel keep` — Stop watching but keep threads in search\n"
            "  `!ingest #channel [N]` — Ingest the N newest threads (skips already-processed)\n"
            "  `!answer in #channel` — Start answering questions in a channel\n"
            "  `!stop answering in #channel` — Stop answering in a channel\n"
            "  `!channels` — List active channels\n"
            "  `!channels all` — List all channels (active + inactive with status)\n\n"
            "*Confluence pages:*\n"
            "  `!ingest <url>` — Ingest a single Confluence page (auto-adds to tracking)\n"
            "  `!ingest tree <url>` — Ingest a page and all its subpages\n"
            "  `!reingest <url>` — Delete chunks and re-ingest from scratch\n"
            "  `!reingest tree <url>` — Re-ingest a page and all its subpages from scratch\n"
            "  `!unwatch <url or page_id>` — Stop watching a page\n"
            "  `!unwatch tree <url>` — Stop watching a page and all its subpages\n"
            "  `!pages` — List tracked Confluence pages\n\n"
            "*Prompt customization:*\n"
            "  `!set prompt <text>` — Set a custom system prompt for bot responses\n"
            "  `!get prompt` — Show the current prompt (custom or default)\n"
            "  `!reset prompt` — Reset to the default prompt\n\n"
            "*General:*\n"
            "  `!status` — Show overview stats\n"
            "  `!health` — Run health checks (DB, LLM, circuit breakers)\n"
            "  `!feedback` — Show feedback summary stats (last 30 days)\n"
            "  `!gaps [N]` — Show top N knowledge gaps (default 10)\n"
            "  `!gaps dismiss <N>` — Dismiss gap number N from the list\n"
            "  `!sync` — Trigger an immediate Confluence sync\n\n"
            "*Broadcasts:*\n"
            "  `!broadcast <message>` — Announce to this bot's channels\n"
            "  `!broadcast all <message>` — Announce to ALL bots' channels"
        ),
    )


def _dm_version(web_client: WebClient, channel_id: str, message_ts: str = "") -> None:
    """Send the current bot version."""
    from . import __version__

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=message_ts or None,
        text=f"kb-bot v{__version__}",
    )


def _dm_status(web_client: WebClient, channel_id: str, message_ts: str = "") -> None:
    """Send a status overview."""
    from .db import get_db_client

    db = get_db_client()

    pages = db.select("kb_confluence_pages", columns="page_id,is_active")
    active_pages = sum(1 for p in pages if p.get("is_active"))

    channels = db.select("kb_channels", columns="channel_id,is_active,is_bot_channel")
    active_channels = sum(1 for c in channels if c.get("is_active"))
    bot_channels = sum(1 for c in channels if c.get("is_active") and c.get("is_bot_channel"))

    threads = db.select("kb_threads", columns="id,status")
    processed_threads = sum(1 for t in threads if t.get("status") == "processed")

    chunks = db.select("kb_confluence_chunks", columns="id,status")
    processed_chunks = sum(1 for c in chunks if c.get("status") == "processed")

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=message_ts or None,
        text=(
            "*Status Overview*\n\n"
            f"*Confluence:* {active_pages} active page(s), "
            f"{processed_chunks} embedded chunk(s)\n"
            f"*Slack:* {active_channels} active channel(s) "
            f"({bot_channels} bot channel(s)), "
            f"{processed_threads} ingested thread(s)"
        ),
    )


def _dm_pages(web_client: WebClient, channel_id: str, message_ts: str = "") -> None:
    """List tracked Confluence pages."""
    from .db import get_db_client

    db = get_db_client()
    pages = db.select(
        "kb_confluence_pages",
        columns="page_id,title,is_active,status,path,url",
        order_by="created_at",
    )

    if not pages:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=message_ts or None,
            text="No Confluence pages are being tracked.",
        )
        return

    from .confluence_pipeline import render_pages_tree

    tree = render_pages_tree(pages)
    text = f"*Tracked Confluence Pages*\n\n{tree}" if tree else "*Tracked Confluence Pages*\n\n_No page paths available._"

    web_client.chat_postMessage(channel=channel_id, thread_ts=message_ts or None, text=text)


def _dm_channels(web_client: WebClient, channel_id: str, *, message_ts: str = "", show_all: bool = False) -> None:
    """List watched channels.

    Args:
        show_all: If True, show all channels including inactive ones with
                  deletion countdown or 'kept' status.
    """
    import datetime as _dt

    from .db import get_db_client
    from .settings import get_settings

    db = get_db_client()
    s = get_settings()
    channels = db.select(
        "kb_channels",
        columns="channel_id,channel_name,is_active,is_bot_channel,deactivated_at",
        order_by="created_at",
    )

    thread = message_ts or None

    if not channels:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text="No channels are being tracked.",
        )
        return

    active_channels = [ch for ch in channels if ch.get("is_active")]
    inactive_channels = [ch for ch in channels if not ch.get("is_active")]

    def _resolve_and_backfill(ch: dict) -> str:
        """Return display name, resolving from Slack API + backfilling DB if needed."""
        name = ch.get("channel_name") or ch["channel_id"]
        needs_resolve = not ch.get("channel_name") or ch["channel_name"] == ch["channel_id"]
        if needs_resolve:
            name = _resolve_channel_name(ch["channel_id"])
            if name != ch["channel_id"]:
                try:
                    db.update("kb_channels", {"channel_name": name}, filters={"channel_id": ch["channel_id"]})
                except Exception:
                    pass
        return name

    if not show_all:
        # Default: show only active channels
        if not active_channels:
            msg = "No active channels."
            if inactive_channels:
                msg += f" {len(inactive_channels)} inactive channel(s) not shown — use `!channels all` to see all."
            web_client.chat_postMessage(channel=channel_id, thread_ts=thread, text=msg)
            return

        lines = [f"*Active Channels* ({len(active_channels)})\n"]
        for ch in active_channels:
            name = _resolve_and_backfill(ch)
            mode = "bot channel" if ch.get("is_bot_channel") else "ingest only"
            lines.append(f":white_check_mark: *#{name}* (`{ch['channel_id']}`) — {mode}")

        if inactive_channels:
            lines.append(f"\n_{len(inactive_channels)} inactive channel(s) not shown — use `!channels all` to see all._")

        web_client.chat_postMessage(channel=channel_id, thread_ts=thread, text="\n".join(lines))
    else:
        # Show all channels with status details
        now = _dt.datetime.now(_dt.timezone.utc)
        lines = [f"*All Channels* ({len(channels)})\n"]

        if active_channels:
            lines.append("*Active:*")
            for ch in active_channels:
                name = _resolve_and_backfill(ch)
                mode = "bot channel" if ch.get("is_bot_channel") else "ingest only"
                lines.append(f":white_check_mark: *#{name}* (`{ch['channel_id']}`) — {mode}")

        if inactive_channels:
            lines.append("\n*Inactive:*")
            for ch in inactive_channels:
                name = _resolve_and_backfill(ch)
                deactivated_at = ch.get("deactivated_at")

                if deactivated_at and s.channel_retention_days > 0:
                    if isinstance(deactivated_at, str):
                        dt = _dt.datetime.fromisoformat(deactivated_at.replace("Z", "+00:00"))
                    else:
                        dt = deactivated_at
                    delete_at = dt + _dt.timedelta(days=s.channel_retention_days)
                    days_left = max(0, (delete_at - now).days)
                    status = f":wastebasket: {days_left}d until delete"
                else:
                    status = ":lock: kept"

                lines.append(f":no_entry_sign: *#{name}* (`{ch['channel_id']}`) — {status}")

        web_client.chat_postMessage(channel=channel_id, thread_ts=thread, text="\n".join(lines))


def _dm_ingest(
    web_client: WebClient, channel_id: str, url_or_id: str, message_ts: str = "",
) -> None:
    """Ingest a Confluence page by URL or page ID.

    Automatically discovers and ingests descendant subpages when the root
    page is unchanged or has no content (i.e. is a container page).
    """
    from .confluence import extract_page_id_from_url, fetch_descendant_pages
    from .confluence_pipeline import process_page, rebuild_confluence_tree
    from .db import get_db_client

    # Strip angle brackets Slack wraps around URLs: <https://...>
    url_or_id = url_or_id.strip("<>")
    # Also handle Slack's labelled URL format: <https://...|Label>
    if "|" in url_or_id and url_or_id.startswith("http"):
        url_or_id = url_or_id.split("|", 1)[0]

    # Extract page ID from URL if needed
    page_id = url_or_id
    if url_or_id.startswith("http"):
        extracted = extract_page_id_from_url(url_or_id)
        if not extracted:
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=message_ts or None,
                text=f"Could not extract a page ID from: {url_or_id}",
            )
            return
        page_id = str(extracted)

    db = get_db_client()
    thread_ts = message_ts or None

    # Check if page is already tracked
    existing = db.select(
        "kb_confluence_pages",
        columns="page_id,title,is_active",
        filters={"page_id": page_id},
        limit=1,
    )
    is_new = not existing

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread_ts,
        text=f"Starting ingestion for page `{page_id}`...",
    )

    result = process_page(
        db=db,
        page_id=page_id,
        force=False,
        on_progress=lambda msg: logger.info("DM ingest %s: %s", page_id, msg),
    )

    status = result.get("status", "unknown")
    title = result.get("title", page_id)
    chunks = result.get("chunks_processed", 0)

    if is_new:
        rebuild_confluence_tree(db)

    # Auto-recurse into subpages when the root page is unchanged or empty
    should_recurse = status in ("unchanged", "created", "updated") and (
        status == "unchanged" or chunks == 0
    )
    if should_recurse:
        try:
            descendants = fetch_descendant_pages(str(page_id))
        except Exception as exc:
            logger.warning("Could not fetch descendants for %s: %s", page_id, exc)
            descendants = []

        if descendants:
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread_ts,
                text=(
                    f"Page *{title}* {'is unchanged' if status == 'unchanged' else 'has no content'}. "
                    f"Found {len(descendants)} subpage(s) — ingesting them..."
                ),
            )
            _ingest_page_list(web_client, channel_id, db, title, descendants, thread_ts=thread_ts)
            return

    # Report result for single page (no descendants found or not applicable)
    if status == "unchanged":
        msg = f"Page *{title}* is unchanged — skipped (no subpages found)."
    elif status == "deleted":
        msg = f"Page *{title}* no longer exists in Confluence."
    elif status == "failed":
        msg = f"Page *{title}* failed: {result.get('error', 'unknown')}"
    else:
        failed = result.get("chunks_failed", 0)
        msg = (
            f"Page *{title}* {status}: "
            f"{chunks} chunk(s) embedded"
        )
        if failed:
            msg += f", {failed} failed"
        if is_new:
            msg += " (added to tracking)"

    web_client.chat_postMessage(channel=channel_id, thread_ts=thread_ts, text=msg)


def _ingest_page_list(
    web_client: WebClient,
    channel_id: str,
    db: Any,
    root_title: str,
    pages: list[dict[str, Any]],
    *,
    thread_ts: str | None = None,
) -> None:
    """Ingest a list of Confluence pages, reporting progress via DM.

    Args:
        pages: List of dicts with at least ``page_id`` (and optionally ``title``).
        thread_ts: If set, all progress messages are posted as thread replies.
    """
    from .confluence_pipeline import process_page, rebuild_confluence_tree

    total = len(pages)
    counts: dict[str, int] = {
        "created": 0, "updated": 0, "unchanged": 0, "deleted": 0, "failed": 0,
    }

    for i, page in enumerate(pages):
        pid = str(page["page_id"])
        try:
            result = process_page(
                db=db,
                page_id=pid,
                on_progress=lambda msg, _pid=pid: logger.info(
                    "DM ingest tree %s: %s", _pid, msg
                ),
            )
            status = result.get("status", "failed")
            counts[status] = counts.get(status, 0) + 1
            title = result.get("title", pid)
            chunks = result.get("chunks_processed", 0)
            logger.info(
                "Ingest %d/%d: '%s' (%s) -> %s (%d chunks)",
                i + 1, total, title, pid, status, chunks,
            )
            # Per-page progress in DM (every 5 pages, or for non-unchanged)
            if status != "unchanged" or (i + 1) % 5 == 0 or i == 0:
                web_client.chat_postMessage(
                    channel=channel_id,
                    thread_ts=thread_ts,
                    text=f"  [{i + 1}/{total}] *{title}*: {status} ({chunks} chunks)",
                )
        except Exception as exc:
            logger.error("Ingest page %s failed: %s", pid, exc)
            counts["failed"] += 1
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread_ts,
                text=f"  [{i + 1}/{total}] Page `{pid}`: failed — {exc}",
            )

    rebuild_confluence_tree(db)

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread_ts,
        text=(
            f"Ingestion complete for *{root_title}* "
            f"({total} pages):\n"
            f"  {counts['created']} created, {counts['updated']} updated, "
            f"{counts['unchanged']} unchanged, {counts['failed']} failed"
        ),
    )


def _dm_ingest_tree(
    web_client: WebClient, channel_id: str, url_or_id: str, message_ts: str = "",
) -> None:
    """Ingest a Confluence page and all its descendant subpages."""
    from .confluence import extract_page_id_from_url, fetch_descendant_pages, fetch_page_content
    from .db import get_db_client

    # Strip Slack URL formatting
    url_or_id = url_or_id.strip("<>")
    if "|" in url_or_id and url_or_id.startswith("http"):
        url_or_id = url_or_id.split("|", 1)[0]

    thread_ts = message_ts or None

    root_page_id = url_or_id
    if url_or_id.startswith("http"):
        extracted = extract_page_id_from_url(url_or_id)
        if not extracted:
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread_ts,
                text=f"Could not extract a page ID from: {url_or_id}",
            )
            return
        root_page_id = extracted

    # Fetch the root page title
    try:
        root_data = fetch_page_content(root_page_id)
        root_title = root_data.get("title", root_page_id)
    except Exception:
        root_title = root_page_id

    # Fetch all descendant pages
    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread_ts,
        text=f"Fetching subpages under *{root_title}* (`{root_page_id}`)...",
    )

    try:
        descendants = fetch_descendant_pages(root_page_id)
    except Exception as exc:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread_ts,
            text=f"Failed to fetch subpages: {exc}",
        )
        return

    # Build full list: root + descendants (ensure all IDs are strings)
    all_pages = [{"page_id": str(root_page_id), "title": root_title}] + [
        {"page_id": str(d["page_id"]), "title": d.get("title", "")} for d in descendants
    ]

    # Log found descendants for debugging
    desc_names = [f"{d.get('title', '?')} ({d['page_id']})" for d in descendants]
    logger.info(
        "Ingest tree: root=%s, %d descendants: %s",
        root_page_id, len(descendants), desc_names,
    )

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread_ts,
        text=f"Found {len(descendants)} subpage(s). Ingesting {len(all_pages)} page(s) total...",
    )

    db = get_db_client()
    _ingest_page_list(web_client, channel_id, db, root_title, all_pages, thread_ts=thread_ts)


def _dm_reingest(
    web_client: WebClient,
    channel_id: str,
    url_or_id: str,
    *,
    include_descendants: bool = False,
    message_ts: str = "",
) -> None:
    """Hard re-ingest: delete existing chunks and re-process from scratch."""
    from .confluence import extract_page_id_from_url, fetch_descendant_pages, fetch_page_content
    from .confluence_pipeline import process_page, rebuild_confluence_tree
    from .db import get_db_client

    # Strip Slack URL formatting
    url_or_id = url_or_id.strip("<>")
    if "|" in url_or_id and url_or_id.startswith("http"):
        url_or_id = url_or_id.split("|", 1)[0]

    thread_ts = message_ts or None

    page_id = url_or_id
    if url_or_id.startswith("http"):
        extracted = extract_page_id_from_url(url_or_id)
        if not extracted:
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread_ts,
                text=f"Could not extract a page ID from: {url_or_id}",
            )
            return
        page_id = str(extracted)

    db = get_db_client()

    # Fetch root page title
    try:
        root_data = fetch_page_content(page_id)
        root_title = root_data.get("title", page_id)
    except Exception:
        root_title = page_id

    # Build page list
    page_ids = [page_id]
    if include_descendants:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread_ts,
            text=f"Fetching subpages under *{root_title}*...",
        )
        try:
            descendants = fetch_descendant_pages(page_id)
            page_ids += [str(d["page_id"]) for d in descendants]
        except Exception as exc:
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread_ts,
                text=f"Failed to fetch subpages: {exc}",
            )
            return

    total = len(page_ids)
    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread_ts,
        text=f"Hard re-ingesting {total} page(s) under *{root_title}* (deleting old chunks)...",
    )

    counts = {"created": 0, "updated": 0, "unchanged": 0, "deleted": 0, "failed": 0}

    logger.info("Reingest: tenant_id=%s, pages=%s", db.tenant_id, page_ids)

    for i, pid in enumerate(page_ids):
        # Delete existing chunks
        deleted_count = 0
        try:
            deleted = db.delete("kb_confluence_chunks", filters={"page_id": pid})
            deleted_count = len(deleted) if isinstance(deleted, list) else 0
            logger.info("Reingest %s: deleted %d chunk(s) (tenant=%s)", pid, deleted_count, db.tenant_id)
        except Exception as exc:
            logger.warning("Failed to delete chunks for %s: %s", pid, exc)

        # Reset content hash so process_page treats it as new
        try:
            db.update(
                "kb_confluence_pages",
                {"content_hash": None, "status": "pending"},
                filters={"page_id": pid},
            )
        except Exception:
            pass  # page may not be tracked yet

        # Re-process from scratch
        try:
            result = process_page(
                db=db,
                page_id=pid,
                force=True,
                on_progress=lambda msg, _pid=pid: logger.info(
                    "DM reingest %s: %s", _pid, msg
                ),
            )
            status = result.get("status", "failed")
            counts[status] = counts.get(status, 0) + 1
            title = result.get("title", pid)
            chunks = result.get("chunks_processed", 0)
            logger.info("Reingest %s: result=%s, chunks_created=%d, deleted=%d", pid, status, chunks, deleted_count)

            if status != "unchanged" or (i + 1) % 5 == 0 or i == 0:
                web_client.chat_postMessage(
                    channel=channel_id,
                    thread_ts=thread_ts,
                    text=f"  [{i + 1}/{total}] *{title}*: {status} ({chunks} chunks, {deleted_count} old deleted)",
                )
        except Exception as exc:
            logger.error("Reingest page %s failed: %s", pid, exc)
            counts["failed"] += 1
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread_ts,
                text=f"  [{i + 1}/{total}] Page `{pid}`: failed — {exc}",
            )

    rebuild_confluence_tree(db)

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread_ts,
        text=(
            f"Re-ingestion complete for *{root_title}* ({total} pages):\n"
            f"  {counts['created']} created, {counts['updated']} updated, "
            f"{counts['unchanged']} unchanged, {counts['failed']} failed"
        ),
    )


def _dm_unwatch(web_client: WebClient, channel_id: str, url_or_id: str, message_ts: str = "") -> None:
    """Deactivate a Confluence page (stop watching)."""
    from .confluence import extract_page_id_from_url
    from .confluence_pipeline import rebuild_confluence_tree
    from .db import get_db_client

    thread = message_ts or None

    # Strip angle brackets Slack wraps around URLs: <https://...>
    url_or_id = url_or_id.strip("<>")
    if "|" in url_or_id and url_or_id.startswith("http"):
        url_or_id = url_or_id.split("|", 1)[0]

    page_id = url_or_id
    if url_or_id.startswith("http"):
        extracted = extract_page_id_from_url(url_or_id)
        if not extracted:
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread,
                text=f"Could not extract a page ID from: {url_or_id}",
            )
            return
        page_id = extracted

    db = get_db_client()

    existing = db.select(
        "kb_confluence_pages",
        columns="page_id,title",
        filters={"page_id": page_id},
        limit=1,
    )
    if not existing:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=f"Page `{page_id}` is not being tracked.",
        )
        return

    title = existing[0].get("title") or page_id
    db.update(
        "kb_confluence_pages",
        {"is_active": False},
        filters={"page_id": page_id},
    )
    rebuild_confluence_tree(db)

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread,
        text=f"Stopped watching page *{title}* (`{page_id}`).",
    )


def _dm_unwatch_tree(web_client: WebClient, channel_id: str, url_or_id: str, message_ts: str = "") -> None:
    """Deactivate a Confluence page and all its descendant subpages."""
    from .confluence import extract_page_id_from_url, fetch_descendant_pages
    from .confluence_pipeline import rebuild_confluence_tree
    from .db import get_db_client

    thread = message_ts or None

    # Strip angle brackets Slack wraps around URLs: <https://...>
    url_or_id = url_or_id.strip("<>")
    if "|" in url_or_id and url_or_id.startswith("http"):
        url_or_id = url_or_id.split("|", 1)[0]

    root_page_id = url_or_id
    if url_or_id.startswith("http"):
        extracted = extract_page_id_from_url(url_or_id)
        if not extracted:
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread,
                text=f"Could not extract a page ID from: {url_or_id}",
            )
            return
        root_page_id = extracted

    # Fetch descendants from Confluence API
    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread,
        text=f"Fetching subpages under `{root_page_id}`...",
    )

    try:
        descendants = fetch_descendant_pages(root_page_id)
    except Exception as exc:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=f"Failed to fetch subpages: {exc}",
        )
        return

    # Build full list of page IDs: root + descendants
    all_page_ids = [str(root_page_id)] + [str(d["page_id"]) for d in descendants]

    db = get_db_client()

    # Find which of these pages are tracked
    tracked = db.select(
        "kb_confluence_pages",
        columns="page_id,title,is_active",
        filters={"page_id": f"in.({','.join(all_page_ids)})"},
    )
    tracked_map = {p["page_id"]: p for p in tracked}

    deactivated = 0
    already_inactive = 0
    not_tracked = 0

    for pid in all_page_ids:
        page = tracked_map.get(pid)
        if not page:
            not_tracked += 1
        elif not page["is_active"]:
            already_inactive += 1
        else:
            db.update(
                "kb_confluence_pages",
                {"is_active": False},
                filters={"page_id": pid},
            )
            deactivated += 1

    rebuild_confluence_tree(db)

    root_title = tracked_map.get(root_page_id, {}).get("title") or root_page_id
    parts = [f"Unwatched tree under *{root_title}*:"]
    parts.append(f"  {deactivated} page(s) deactivated")
    if already_inactive:
        parts.append(f"  {already_inactive} already inactive")
    if not_tracked:
        parts.append(f"  {not_tracked} not tracked (skipped)")

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread,
        text="\n".join(parts),
    )


def _parse_channel_ref(text: str) -> tuple[str | None, str | None]:
    """Extract channel ID and name from a Slack channel reference, URL, or raw ID.

    Handles formats:
    - ``<#C01ABCDEF|channel-name>`` → (C01ABCDEF, channel-name)
    - ``<#C01ABCDEF>`` → (C01ABCDEF, None)
    - ``https://workspace.slack.com/archives/C01ABCDEF`` → (C01ABCDEF, None)
    - ``<https://workspace.slack.com/archives/C01ABCDEF|label>`` → (C01ABCDEF, None)
    - ``C01ABCDEF`` → (C01ABCDEF, None)
    - ``#C01ABCDEF`` → (C01ABCDEF, None)
    """
    m = _CHANNEL_REF_RE.search(text)
    if m:
        return m.group(1), m.group(2)

    # Try Slack URL (with or without Slack's <url|label> wrapping)
    clean = text.strip("<>")
    if "|" in clean:
        clean = clean.split("|", 1)[0]
    m = _SLACK_URL_RE.search(clean)
    if m:
        return m.group(1), None

    # Try raw channel ID (with or without leading #)
    m = re.match(r"#?(C[A-Za-z0-9]+)", text.strip())
    if m:
        return m.group(1), None

    return None, None


def _dm_answer_in(web_client: WebClient, channel_id: str, text: str, message_ts: str = "") -> None:
    """Set up the bot to answer questions in a channel."""
    from .db import get_db_client

    thread = message_ts or None

    target_id, target_name = _parse_channel_ref(text)
    if not target_id:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text="Please specify a channel, e.g. `answer in #general`",
        )
        return

    target_name = _resolve_channel_name(target_id, target_name)
    db = get_db_client()

    existing = db.select(
        "kb_channels",
        columns="channel_id,is_active,is_bot_channel",
        filters={"channel_id": target_id},
        limit=1,
    )

    if existing:
        db.update(
            "kb_channels",
            {"is_active": True, "is_bot_channel": True, "channel_name": target_name},
            filters={"channel_id": target_id},
        )
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=f"Now answering questions in *#{target_name}*.",
        )
    else:
        db.insert("kb_channels", {
            "channel_id": target_id,
            "channel_name": target_name,
            "is_active": True,
            "is_bot_channel": True,
        })
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=f"Added *#{target_name}* as a bot channel. Now answering questions there.",
        )


def _dm_stop_answering(web_client: WebClient, channel_id: str, text: str, message_ts: str = "") -> None:
    """Stop the bot from answering in a channel."""
    from .db import get_db_client

    thread = message_ts or None

    target_id, target_name = _parse_channel_ref(text)
    if not target_id:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text="Please specify a channel, e.g. `stop answering in #general`",
        )
        return

    db = get_db_client()

    existing = db.select(
        "kb_channels",
        columns="channel_id,channel_name",
        filters={"channel_id": target_id},
        limit=1,
    )
    if not existing:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=f"Channel `{target_id}` is not being watched.",
        )
        return

    name = target_name or existing[0].get("channel_name") or target_id
    db.update(
        "kb_channels",
        {"is_bot_channel": False},
        filters={"channel_id": target_id},
    )

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread,
        text=f"Stopped answering in *#{name}*.",
    )


def _parse_channel_with_topk(text: str) -> tuple[str | None, str | None, int]:
    """Parse ``#channel [top_k]`` from command argument text.

    Handles channel references, Slack URLs, and raw IDs, each optionally
    followed by a number.

    Returns (channel_id, channel_name, top_k).
    """
    ch_id, ch_name = _parse_channel_ref(text)
    if not ch_id:
        return None, None, 50

    # Check if the last whitespace-separated token is a number (top_k)
    parts = text.strip().split()
    top_k = 50
    if len(parts) > 1 and parts[-1].isdigit():
        top_k = max(1, min(int(parts[-1]), 5000))

    return ch_id, ch_name, top_k


def _resolve_channel_name(channel_id: str, fallback: str | None = None) -> str:
    """Resolve a channel name via Slack API, falling back gracefully."""
    if fallback:
        logger.debug("_resolve_channel_name(%s): using fallback=%r", channel_id, fallback)
        return fallback
    try:
        from .slack import get_slack_client
        resp = get_slack_client().conversations_info(channel=channel_id)
        name = resp.get("channel", {}).get("name", channel_id)
        logger.debug("_resolve_channel_name(%s): Slack API returned name=%r", channel_id, name)
        return name
    except Exception as exc:
        logger.warning("_resolve_channel_name(%s): Slack API failed: %s", channel_id, exc)
        return channel_id


def _dm_watch_channel(
    web_client: WebClient, channel_id: str, text: str, message_ts: str = "",
) -> None:
    """Watch a Slack channel for periodic ingestion."""
    from .db import get_db_client

    target_id, target_name, top_k = _parse_channel_with_topk(text)
    if not target_id:
        web_client.chat_postMessage(
            channel=channel_id,
            text="Please specify a channel, e.g. `watch #general` or `watch #general 100`",
        )
        return

    target_name = _resolve_channel_name(target_id, target_name)
    db = get_db_client()

    existing = db.select(
        "kb_channels",
        filters={"channel_id": target_id},
        limit=1,
    )

    if existing:
        db.update(
            "kb_channels",
            {"is_active": True, "channel_name": target_name, "deactivated_at": None},
            filters={"channel_id": target_id},
        )
        # Reactivate any previously hidden threads for this channel
        db.update(
            "kb_threads",
            {"is_active": True},
            filters={"channel_id": target_id, "is_active": False},
        )
    else:
        db.insert("kb_channels", {
            "channel_id": target_id,
            "channel_name": target_name,
            "is_active": True,
            "is_bot_channel": False,
        })

    resp = web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=message_ts or None,
        text=f"Now watching *#{target_name}*. Ingesting {top_k} recent threads...",
    )
    status_ts = resp.get("ts", "")
    thread = message_ts or status_ts

    progress_cb = _make_progress_callback(web_client, channel_id, thread, status_ts)

    # Run initial ingestion
    try:
        result = _ingest_channel_threads(
            target_id, top_k=top_k, on_progress=progress_cb,
        )
        _update_message(
            web_client, channel_id, status_ts,
            text=(
                f"Initial ingestion of *#{target_name}* complete: "
                f"{result['threads_found']} found, "
                f"{result['created']} created, {result['updated']} updated, "
                f"{result['unchanged']} unchanged, {result['failed']} failed."
            ),
        )
    except Exception as exc:
        _update_message(
            web_client, channel_id, status_ts,
            text=f"Initial ingestion of *#{target_name}* failed: {exc}",
        )


def _dm_unwatch_channel(
    web_client: WebClient, channel_id: str, text: str, *, keep: bool = False, message_ts: str = "",
) -> None:
    """Stop watching a Slack channel.

    Args:
        keep: If True, stop watching but keep threads visible in search.
              If False (default), also hide threads from RAG search.
    """
    from .db import get_db_client

    thread = message_ts or None

    target_id, target_name = _parse_channel_ref(text)
    if not target_id:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text="Please specify a channel, e.g. `unwatch #general`",
        )
        return

    db = get_db_client()

    existing = db.select(
        "kb_channels",
        columns="channel_id,channel_name",
        filters={"channel_id": target_id},
        limit=1,
    )
    if not existing:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=f"Channel `{target_id}` is not being watched.",
        )
        return

    name = target_name or existing[0].get("channel_name") or target_id

    if keep:
        db.update(
            "kb_channels",
            {"is_active": False, "deactivated_at": None},
            filters={"channel_id": target_id},
        )
        msg = f"Stopped watching *#{name}*. Threads remain in search."
    else:
        from datetime import datetime, timezone
        from .settings import get_settings

        now_iso = datetime.now(timezone.utc).isoformat()
        db.update(
            "kb_channels",
            {"is_active": False, "deactivated_at": now_iso},
            filters={"channel_id": target_id},
        )
        # Deactivate all threads for this channel so they are excluded from RAG search
        deactivated = db.update(
            "kb_threads",
            {"is_active": False},
            filters={"channel_id": target_id, "is_active": True},
        )
        count = len(deactivated) if isinstance(deactivated, list) else 0
        retention = get_settings().channel_retention_days
        if retention > 0:
            msg = f"Stopped watching *#{name}*. {count} thread(s) hidden from search. Data will be deleted in {retention} days."
        else:
            msg = f"Stopped watching *#{name}*. {count} thread(s) hidden from search."

    web_client.chat_postMessage(channel=channel_id, thread_ts=thread, text=msg)


def _ensure_channel_tracked(channel_id: str, channel_name: str) -> None:
    """Ensure a channel exists in kb_channels with its resolved name.

    Creates the row if missing; updates channel_name if it was blank.
    """
    from .db import get_db_client

    db = get_db_client()
    existing = db.select(
        "kb_channels",
        columns="channel_id,channel_name",
        filters={"channel_id": channel_id},
        limit=1,
    )
    if existing:
        stored_name = existing[0].get("channel_name")
        if not stored_name or stored_name == channel_id:
            db.update(
                "kb_channels",
                {"channel_name": channel_name},
                filters={"channel_id": channel_id},
            )
    else:
        db.insert("kb_channels", {
            "channel_id": channel_id,
            "channel_name": channel_name,
            "is_active": False,
            "is_bot_channel": False,
        })


def _dm_ingest_slack(
    web_client: WebClient, channel_id: str, text: str, message_ts: str = "",
) -> None:
    """One-time ingestion of threads from a Slack channel."""
    target_id, target_name, top_k = _parse_channel_with_topk(text)
    if not target_id:
        web_client.chat_postMessage(
            channel=channel_id,
            text="Please specify a channel, e.g. `ingest #general 100`",
        )
        return

    target_name = _resolve_channel_name(target_id, target_name)
    _ensure_channel_tracked(target_id, target_name)

    resp = web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=message_ts or None,
        text=f"Ingesting {top_k} threads from *#{target_name}*...",
    )
    status_ts = resp.get("ts", "")
    thread = message_ts or status_ts

    progress_cb = _make_progress_callback(web_client, channel_id, thread, status_ts)

    try:
        result = _ingest_channel_threads(
            target_id, top_k=top_k, reset_cursor=True, on_progress=progress_cb,
        )
        _update_message(
            web_client, channel_id, status_ts,
            text=(
                f"Ingestion of *#{target_name}* complete: "
                f"{result['threads_found']} found, "
                f"{result['created']} created, {result['updated']} updated, "
                f"{result['unchanged']} unchanged, {result['failed']} failed."
            ),
        )
    except Exception as exc:
        _update_message(
            web_client, channel_id, status_ts,
            text=f"Ingestion of *#{target_name}* failed: {exc}",
        )


def _dm_hard_ingest_slack(
    web_client: WebClient, channel_id: str, text: str, message_ts: str = "",
) -> None:
    """Force re-ingestion of a Slack channel (ignores incremental cursor)."""
    target_id, target_name, top_k = _parse_channel_with_topk(text)
    if not target_id:
        web_client.chat_postMessage(
            channel=channel_id,
            text="Please specify a channel, e.g. `hard ingest #general 200`",
        )
        return

    target_name = _resolve_channel_name(target_id, target_name)
    _ensure_channel_tracked(target_id, target_name)

    resp = web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=message_ts or None,
        text=f"Hard-ingesting {top_k} threads from *#{target_name}* (ignoring cursor)...",
    )
    status_ts = resp.get("ts", "")
    thread = message_ts or status_ts

    progress_cb = _make_progress_callback(web_client, channel_id, thread, status_ts)

    try:
        result = _ingest_channel_threads(
            target_id, top_k=top_k, reset_cursor=True, on_progress=progress_cb,
        )
        _update_message(
            web_client, channel_id, status_ts,
            text=(
                f"Hard ingestion of *#{target_name}* complete: "
                f"{result['threads_found']} found, "
                f"{result['created']} created, {result['updated']} updated, "
                f"{result['unchanged']} unchanged, {result['failed']} failed."
            ),
        )
    except Exception as exc:
        _update_message(
            web_client, channel_id, status_ts,
            text=f"Hard ingestion of *#{target_name}* failed: {exc}",
        )


def _dm_health(web_client: WebClient, channel_id: str, message_ts: str = "") -> None:
    """Run health checks and report status."""
    from .health import check_all_health, get_db_breaker, get_llm_breaker

    results = check_all_health()
    db_state = get_db_breaker().state.value
    llm_state = get_llm_breaker().state.value

    lines = ["*Health Check*\n"]
    for service, (healthy, message) in results.items():
        emoji = ":white_check_mark:" if healthy else ":x:"
        lines.append(f"{emoji} *{service}*: {message}")

    lines.append("\n*Circuit Breakers:*")
    lines.append(f"  Database: `{db_state}`")
    lines.append(f"  LLM: `{llm_state}`")

    web_client.chat_postMessage(channel=channel_id, thread_ts=message_ts or None, text="\n".join(lines))


def _dm_feedback(web_client: WebClient, channel_id: str, message_ts: str = "") -> None:
    """Show feedback summary stats."""
    from .db import get_db_client

    thread = message_ts or None
    db = get_db_client()
    try:
        results = db.call_rpc("kb_feedback_summary", {})
        if results:
            r = results[0]
            total = r.get("total_feedback", 0)
            helpful = r.get("helpful_count", 0)
            not_helpful = r.get("not_helpful_count", 0)
            pct = r.get("helpful_pct", 0)
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread,
                text=(
                    "*Feedback Summary (last 30 days)*\n\n"
                    f"Total responses rated: *{total}*\n"
                    f":thumbsup: Helpful: *{helpful}*\n"
                    f":thumbsdown: Not helpful: *{not_helpful}*\n"
                    f"Satisfaction rate: *{pct}%*"
                ),
            )
        else:
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread,
                text="No feedback data available yet.",
            )
    except Exception as exc:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=f"Failed to fetch feedback stats: {exc}",
        )


def _dm_gaps(web_client: WebClient, channel_id: str, message_ts: str = "", limit: int = 10) -> None:
    """Show top knowledge gaps ranked by frequency."""
    from .db import get_db_client

    thread = message_ts or None
    db = get_db_client()

    gaps = db.call_rpc("kb_gaps_summary", {"max_results": limit})

    if not gaps:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text="No knowledge gaps recorded yet. This is good!",
        )
        return

    lines = [f"*Top {len(gaps)} Knowledge Gap(s)*\n"]
    for i, gap in enumerate(gaps, 1):
        query = gap.get("query_text", "?")
        count = gap.get("hit_count", 0)
        best_sim = gap.get("best_similarity")
        last_seen = str(gap.get("last_seen_at", ""))[:10]
        sim_str = f", best match: {best_sim:.0%}" if best_sim else ", no matches"

        lines.append(
            f"*{i}.* _{query[:80]}{'...' if len(query) > 80 else ''}_\n"
            f"     Asked *{count}* time(s){sim_str} | last seen: {last_seen}"
        )

    lines.append(f"\nUse `!gaps dismiss <number>` to dismiss a gap.")

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread,
        text="\n".join(lines),
    )


def _dm_gaps_dismiss(
    web_client: WebClient,
    channel_id: str,
    user_id: str,
    gap_number: int,
    message_ts: str = "",
) -> None:
    """Dismiss a knowledge gap by its number in the !gaps list."""
    from datetime import datetime, timezone

    from .db import get_db_client

    thread = message_ts or None
    db = get_db_client()

    gaps = db.call_rpc("kb_gaps_summary", {"max_results": 20})
    if not gaps or gap_number < 1 or gap_number > len(gaps):
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text=f"Invalid gap number. Run `!gaps` to see current gaps (1-{len(gaps) if gaps else 0}).",
        )
        return

    gap = gaps[gap_number - 1]
    db.update("kb_gaps", data={
        "status": "dismissed",
        "resolved_at": datetime.now(timezone.utc).isoformat(),
        "resolved_by": user_id,
    }, filters={"id": gap["id"]})

    try:
        from .metrics import GAPS_RESOLVED_TOTAL
        GAPS_RESOLVED_TOTAL.labels(method="manual").inc()
    except Exception:
        pass

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread,
        text=f"Dismissed gap: _{gap['query_text'][:80]}_",
    )


def _dm_sync(web_client: WebClient, channel_id: str, message_ts: str = "") -> None:
    """Trigger an immediate Confluence sync with per-page Slack reporting."""
    from .confluence_pipeline import process_page, rebuild_confluence_tree
    from .db import get_db_client

    thread_ts = message_ts or None
    db = get_db_client()

    pages = db.select(
        "kb_confluence_pages",
        filters={"is_active": True},
        order_by="last_synced_at",
    )

    if not pages:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread_ts,
            text="No active Confluence pages to sync.",
        )
        return

    total = len(pages)
    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread_ts,
        text=f"Starting Confluence sync ({total} active pages)...",
    )

    counts: dict[str, int] = {"created": 0, "updated": 0, "unchanged": 0, "deleted": 0, "failed": 0}

    for i, page in enumerate(pages):
        page_id = page["page_id"]
        title = page.get("title") or page_id
        try:
            result = process_page(
                db=db,
                page_id=page_id,
                on_progress=lambda msg, _t=title: logger.debug("  sync %s: %s", _t, msg),
            )
            status = result.get("status", "failed")
            counts[status] = counts.get(status, 0) + 1
            chunks = result.get("chunks_processed", 0)

            if status != "unchanged" or (i + 1) % 5 == 0 or i == 0:
                web_client.chat_postMessage(
                    channel=channel_id,
                    thread_ts=thread_ts,
                    text=f"  [{i + 1}/{total}] *{title}*: {status} ({chunks} chunks)",
                )
        except Exception as exc:
            logger.error("Sync page '%s' failed: %s", title, exc)
            counts["failed"] += 1
            web_client.chat_postMessage(
                channel=channel_id,
                thread_ts=thread_ts,
                text=f"  [{i + 1}/{total}] *{title}*: failed — {exc}",
            )

    if counts["created"] or counts["updated"] or counts["deleted"]:
        rebuild_confluence_tree(db)

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread_ts,
        text=(
            f"Confluence sync complete ({total} pages):\n"
            f"  {counts['created']} created, {counts['updated']} updated, "
            f"{counts['unchanged']} unchanged, {counts['failed']} failed"
        ),
    )


# ---------------------------------------------------------------------------
# Confluence background sync
# ---------------------------------------------------------------------------

def _run_confluence_sync() -> None:
    """Run the full Confluence sync (can be called from thread executor or DM command)."""
    from .confluence_pipeline import process_page, rebuild_confluence_tree
    from .db import get_db_client

    db = get_db_client()

    pages = db.select(
        "kb_confluence_pages",
        filters={"is_active": True},
        order_by="last_synced_at",
    )

    if not pages:
        logger.info("No active Confluence pages to sync")
        return

    logger.info("Background sync: processing %d active page(s)", len(pages))

    counts: dict[str, int] = {"created": 0, "updated": 0, "unchanged": 0, "deleted": 0, "failed": 0}

    for page in pages:
        page_id = page["page_id"]
        title = page.get("title") or page_id
        try:
            result = process_page(
                db=db,
                page_id=page_id,
                on_progress=lambda msg, _t=title: logger.debug("  sync %s: %s", _t, msg),
            )
            status = result.get("status", "failed")
            counts[status] = counts.get(status, 0) + 1
        except Exception as exc:
            logger.error("Background sync page '%s' failed: %s", title, exc)
            counts["failed"] += 1

    logger.info(
        "Background sync complete: %d created, %d updated, %d unchanged, %d failed",
        counts["created"], counts["updated"], counts["unchanged"], counts["failed"],
    )

    if counts["created"] or counts["updated"] or counts["deleted"]:
        rebuild_confluence_tree(db)


# ---------------------------------------------------------------------------
# Slack channel background sync
# ---------------------------------------------------------------------------

def _make_progress_callback(
    web_client: WebClient,
    channel_id: str,
    thread_ts: str,
    status_ts: str,
):
    """Create a progress callback that updates the status message in-place.

    Each call overwrites the status message with the latest progress text.
    """
    def _on_progress(msg: str) -> None:
        try:
            _update_message(web_client, channel_id, status_ts, text=msg)
        except Exception:
            pass  # non-fatal — don't break ingestion over a Slack update error
    return _on_progress


class _RotatingProgress:
    """Context manager that cycles through progress messages on a background thread.

    Used to give visual feedback during long blocking calls (e.g. Slack API pagination).
    First message fires after ``interval`` seconds so it doesn't overwrite the real
    milestone message posted just before the blocking call.
    No-op when ``callback`` is ``None``.
    """

    FETCH_MESSAGES = [
        "Still fetching threads from Slack...",
        "Hang tight, talking to Slack API...",
        "Working on it, pulling thread data...",
        "Still going, Slack has a lot to say...",
        "Almost there, fetching more pages...",
    ]

    REPLIES_MESSAGES = [
        "Fetching thread replies...",
        "Still pulling thread messages...",
        "Working through the thread list...",
        "Grabbing replies from Slack...",
        "Patience, reading conversations...",
    ]

    def __init__(self, callback, interval: float = 3.0, messages: list[str] | None = None):
        self._callback = callback
        self._interval = interval
        self._messages = messages or self.FETCH_MESSAGES
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self):
        if self._callback is None:
            return self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="rotating-progress",
        )
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _run(self):
        idx = 0
        while not self._stop.wait(timeout=self._interval):
            try:
                self._callback(self._messages[idx % len(self._messages)])
            except Exception:
                pass
            idx += 1


def _ingest_channel_threads(
    channel_id: str,
    top_k: int = 50,
    reset_cursor: bool = False,
    on_progress: Any = None,
) -> dict[str, Any]:
    """Ingest threads from a single Slack channel.

    Args:
        channel_id: Slack channel ID.
        top_k: Max threads to fetch.
        reset_cursor: If True, ignore the incremental cursor and fetch from
            the beginning (used by ``hard ingest``).
        on_progress: Optional callback ``(msg: str) -> None`` for progress
            updates (posted as Slack thread replies).

    Returns dict with threads_found + per-status counts.
    """
    from .db import get_db_client
    from .pipeline import process_threads_batch
    from .slack import (
        fetch_recent_threads,
        fetch_thread_messages,
        format_thread_for_llm,
        get_thread_permalink,
    )

    def _report(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    db = get_db_client()

    # Look up cursor for incremental ingestion
    oldest_ts = None
    if not reset_cursor:
        existing = db.select(
            "kb_channels", filters={"channel_id": channel_id}, limit=1,
        )
        if existing:
            oldest_ts = existing[0].get("last_ingested_thread_ts")

    _report("Fetching threads from Slack...")
    with _RotatingProgress(on_progress):
        threads = fetch_recent_threads(channel_id, top_k, oldest=oldest_ts)

    if not threads:
        return {
            "threads_found": 0,
            "created": 0, "updated": 0, "unchanged": 0,
            "failed": 0, "duplicate": 0,
        }

    _report(f"Found {len(threads)} thread(s). Fetching messages...")

    # Prepare thread data
    thread_inputs: list[dict[str, Any]] = []
    fetch_errors = 0
    with _RotatingProgress(on_progress, messages=_RotatingProgress.REPLIES_MESSAGES):
        for idx, thread_msg in enumerate(threads, 1):
            thread_ts = thread_msg.get("ts", "")
            reply_count = thread_msg.get("reply_count", 0)
            try:
                if reply_count > 0:
                    messages = fetch_thread_messages(channel_id, thread_ts)
                else:
                    messages = [thread_msg]
                thread_inputs.append({
                    "thread_ts": thread_ts,
                    "channel_id": channel_id,
                    "raw_text": format_thread_for_llm(messages),
                    "source_link": get_thread_permalink(channel_id, thread_ts),
                    "message_count": len(messages),
                })
            except Exception as exc:
                logger.warning("Failed thread %s in %s: %s", thread_ts, channel_id, exc)
                fetch_errors += 1

    _report(f"Fetched {len(thread_inputs)} thread(s). Processing...")

    # Batch process with progress reporting
    counts: dict[str, int] = {
        "created": 0, "updated": 0, "unchanged": 0,
        "failed": 0, "duplicate": 0,
    }
    if thread_inputs:
        results = process_threads_batch(
            db=db, threads=thread_inputs, on_progress=on_progress,
        )
        for r in results:
            st = r.get("status", "failed")
            counts[st] = counts.get(st, 0) + 1
    counts["failed"] += fetch_errors

    # Update channel cursor (non-fatal if it fails, e.g. schema cache lag)
    try:
        newest_ts = max(t.get("ts", "0") for t in threads)
        db.update(
            "kb_channels",
            {"last_ingested_at": "now()", "last_ingested_thread_ts": newest_ts},
            filters={"channel_id": channel_id},
        )
    except Exception as exc:
        logger.warning("Failed to update channel cursor for %s: %s", channel_id, exc)

    return {"threads_found": len(threads), **counts}


def _run_slack_sync() -> None:
    """Run periodic Slack channel sync — re-check newest threads for all active non-bot channels.

    Always fetches the N newest threads (ignores cursor) so that threads
    with new replies are detected.  The pipeline skips truly unchanged
    threads via content-hash comparison (no LLM cost).
    """
    from .db import get_db_client
    from .settings import get_settings

    db = get_db_client()
    top_k = get_settings().slack_sync_default_top_k

    channels = db.select(
        "kb_channels",
        filters={"is_active": True, "is_bot_channel": False},
    )

    if not channels:
        logger.info("No active Slack channels to sync")
        return

    logger.info("Slack sync: processing %d active channel(s)", len(channels))

    for ch in channels:
        ch_id = ch["channel_id"]
        ch_name = ch.get("channel_name")

        # Backfill missing or bad channel names (ID stored as name)
        if not ch_name or ch_name == ch_id:
            ch_name = _resolve_channel_name(ch_id)
            if ch_name != ch_id:
                try:
                    db.update(
                        "kb_channels",
                        {"channel_name": ch_name},
                        filters={"channel_id": ch_id},
                    )
                except Exception:
                    pass

        try:
            result = _ingest_channel_threads(ch_id, top_k=top_k, reset_cursor=True)
            logger.info(
                "Slack sync #%s: %d found, %d created, %d updated, "
                "%d unchanged, %d failed",
                ch_name, result["threads_found"],
                result["created"], result["updated"],
                result["unchanged"], result["failed"],
            )
        except Exception as exc:
            logger.error("Slack sync #%s failed: %s", ch_name, exc)


async def _slack_sync_loop(interval_minutes: int) -> None:
    """Background loop that periodically syncs Slack channels."""
    logger.info("Slack background sync started (interval=%d min)", interval_minutes)

    while True:
        await asyncio.sleep(interval_minutes * 60)
        logger.info("Slack background sync triggered")
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, _run_slack_sync)
        except Exception as exc:
            logger.error("Slack background sync failed: %s", exc)


async def _confluence_sync_loop(interval_minutes: int) -> None:
    """Background loop that periodically syncs Confluence pages."""
    logger.info("Confluence background sync started (interval=%d min)", interval_minutes)

    while True:
        await asyncio.sleep(interval_minutes * 60)
        logger.info("Confluence background sync triggered")
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, _run_confluence_sync)
        except Exception as exc:
            logger.error("Confluence background sync failed: %s", exc)


# ---------------------------------------------------------------------------
# Background: auto-delete expired unwatched channels
# ---------------------------------------------------------------------------

def _run_channel_cleanup(retention_days: int) -> None:
    """Delete threads and channel rows past the retention period."""
    import datetime as _dt

    from .db import get_db_client

    db = get_db_client()
    cutoff = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=retention_days)

    # Get all inactive channels (both kept and pending-delete)
    channels = db.select(
        "kb_channels",
        columns="channel_id,channel_name,deactivated_at",
        filters={"is_active": False},
    )

    # Filter in Python: only those with deactivated_at set and past cutoff
    expired = []
    for ch in channels:
        deactivated_at = ch.get("deactivated_at")
        if not deactivated_at:
            continue  # "keep" channels — no deactivation timestamp
        if isinstance(deactivated_at, str):
            dt = _dt.datetime.fromisoformat(deactivated_at.replace("Z", "+00:00"))
        else:
            dt = deactivated_at
        if dt < cutoff:
            expired.append(ch)

    if not expired:
        logger.debug("Channel cleanup: no channels past retention period")
        return

    for ch in expired:
        ch_id = ch["channel_id"]
        ch_name = ch.get("channel_name") or ch_id
        logger.info("Channel cleanup: deleting data for #%s (%s)", ch_name, ch_id)

        deleted_threads = db.delete("kb_threads", filters={"channel_id": ch_id})
        thread_count = len(deleted_threads) if isinstance(deleted_threads, list) else 0

        db.delete("kb_channels", filters={"channel_id": ch_id})

        logger.info("Channel cleanup: deleted #%s — %d thread(s) removed", ch_name, thread_count)


async def _channel_cleanup_loop(retention_days: int) -> None:
    """Background loop that deletes data for channels past the retention period."""
    logger.info("Channel cleanup loop started (retention=%d days)", retention_days)
    interval_seconds = 6 * 60 * 60  # check every 6 hours

    while True:
        await asyncio.sleep(interval_seconds)
        logger.info("Channel cleanup check triggered")
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, _run_channel_cleanup, retention_days)
        except Exception as exc:
            logger.error("Channel cleanup failed: %s", exc)

        # Also clean up old feedback context rows
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, _run_feedback_context_cleanup)
        except Exception as exc:
            logger.error("Feedback context cleanup failed: %s", exc)


def _run_feedback_context_cleanup() -> None:
    """Delete old kb_feedback_context rows past the retention period."""
    import datetime as _dt

    from .db import get_db_client
    from .settings import get_settings

    s = get_settings()
    if s.feedback_context_retention_days <= 0:
        return

    db = get_db_client()
    cutoff = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(days=s.feedback_context_retention_days)

    try:
        deleted = db.client.table("kb_feedback_context") \
            .delete() \
            .eq("tenant_id", db.tenant_id) \
            .lt("created_at", cutoff.isoformat()) \
            .execute()
        count = len(deleted.data) if deleted.data else 0
        if count > 0:
            logger.info("Feedback context cleanup: deleted %d old row(s)", count)
    except Exception as exc:
        logger.warning("Feedback context cleanup query failed: %s", exc)


# ---------------------------------------------------------------------------
# Broadcasts: DM command + background poll for global broadcasts
# ---------------------------------------------------------------------------

def _build_broadcast_blocks(message: str) -> list[dict[str, Any]]:
    """Build Slack Block Kit blocks for a broadcast announcement."""
    import datetime as _dt

    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return [
        {"type": "section", "text": {"type": "mrkdwn", "text": f":loudspeaker: *Announcement*"}},
        {"type": "divider"},
        {"type": "section", "text": {"type": "mrkdwn", "text": message}},
        {"type": "context", "elements": [{"type": "mrkdwn", "text": ts}]},
    ]


def _deliver_broadcast(
    web_client: WebClient,
    broadcast_id: str,
    message: str,
    channels: list[dict[str, Any]],
) -> tuple[int, int]:
    """Post a broadcast to the given channels and record deliveries.

    Returns (sent_count, failed_count).
    """
    from .db import get_db_client
    from .metrics import BROADCAST_DELIVERIES_TOTAL

    db = get_db_client()
    blocks = _build_broadcast_blocks(message)
    sent = 0
    failed = 0

    for ch in channels:
        ch_id = ch["channel_id"]
        try:
            web_client.chat_postMessage(
                channel=ch_id,
                text=f"Announcement: {message}",
                blocks=blocks,
            )
            db.insert(
                "kb_broadcast_deliveries",
                {
                    "broadcast_id": broadcast_id,
                    "tenant_id": db.tenant_id,
                    "channel_id": ch_id,
                    "status": "sent",
                },
            )
            sent += 1
            BROADCAST_DELIVERIES_TOTAL.labels(status="sent").inc()
        except Exception as exc:
            logger.warning("Broadcast delivery failed for channel %s: %s", ch_id, exc)
            try:
                db.insert(
                    "kb_broadcast_deliveries",
                    {
                        "broadcast_id": broadcast_id,
                        "tenant_id": db.tenant_id,
                        "channel_id": ch_id,
                        "status": "failed",
                    },
                )
            except Exception:
                pass
            failed += 1
            BROADCAST_DELIVERIES_TOTAL.labels(status="failed").inc()

    return sent, failed


def _dm_broadcast(
    web_client: WebClient,
    channel_id: str,
    raw_arg: str,
    user_id: str,
    message_ts: str = "",
) -> None:
    """Handle ``!broadcast [all] <message>`` DM command."""
    from .db import get_db_client
    from .metrics import BROADCAST_TOTAL

    thread = message_ts or None

    # Parse global vs per-tenant
    is_global = raw_arg.lower().startswith("all ")
    message = raw_arg[4:].strip() if is_global else raw_arg

    if not message:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text="Usage: `!broadcast <message>` or `!broadcast all <message>`",
        )
        return

    db = get_db_client()

    # Insert broadcast record
    row = db.insert(
        "kb_broadcasts",
        {
            "is_global": is_global,
            "message": message,
            "created_by": user_id,
        },
        returning=True,
    )
    broadcast_id = row[0]["id"] if row else None
    if not broadcast_id:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text="Failed to create broadcast record.",
        )
        return

    scope = "global" if is_global else "tenant"
    BROADCAST_TOTAL.labels(scope=scope).inc()

    # Get this tenant's active bot channels
    bot_channels = db.select(
        "kb_channels",
        columns="channel_id",
        filters={"is_active": True, "is_bot_channel": True},
    )

    if not bot_channels:
        web_client.chat_postMessage(
            channel=channel_id,
            thread_ts=thread,
            text="No active bot channels to broadcast to.",
        )
        return

    # Deliver immediately to own channels
    sent, failed = _deliver_broadcast(web_client, broadcast_id, message, bot_channels)

    scope_label = "all bots" if is_global else "this bot"
    summary = f"Broadcast sent to {sent} channel(s) ({scope_label})."
    if failed:
        summary += f"\n{failed} delivery(s) failed."
    if is_global:
        summary += "\nOther bot instances will pick this up shortly."

    web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread,
        text=summary,
    )


def _run_broadcast_poll(web_client: WebClient) -> None:
    """Check for undelivered global broadcasts and deliver to own bot channels."""
    import datetime as _dt

    from .db import get_db_client
    from .settings import get_settings

    s = get_settings()
    db = get_db_client()
    cutoff = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(hours=s.broadcast_max_age_hours)

    # Fetch recent global broadcasts via raw query (bypasses tenant filter)
    try:
        result = (
            db.custom_query("kb_broadcasts")
            .select("id,message")
            .eq("is_global", True)
            .gte("created_at", cutoff.isoformat())
            .execute()
        )
        broadcasts = result.data or []
    except Exception as exc:
        logger.debug("Broadcast poll query failed: %s", exc)
        return

    if not broadcasts:
        return

    # Check which ones we've already delivered
    broadcast_ids = [b["id"] for b in broadcasts]
    try:
        delivered_result = (
            db.custom_query("kb_broadcast_deliveries")
            .select("broadcast_id")
            .eq("tenant_id", db.tenant_id)
            .in_("broadcast_id", broadcast_ids)
            .execute()
        )
        delivered_ids = {d["broadcast_id"] for d in (delivered_result.data or [])}
    except Exception as exc:
        logger.debug("Broadcast delivery check failed: %s", exc)
        return

    pending = [b for b in broadcasts if b["id"] not in delivered_ids]
    if not pending:
        return

    # Get our bot channels
    bot_channels = db.select(
        "kb_channels",
        columns="channel_id",
        filters={"is_active": True, "is_bot_channel": True},
    )
    if not bot_channels:
        return

    for broadcast in pending:
        sent, failed = _deliver_broadcast(
            web_client, broadcast["id"], broadcast["message"], bot_channels,
        )
        logger.info(
            "Broadcast poll: delivered broadcast %s to %d channel(s) (%d failed)",
            broadcast["id"], sent, failed,
        )


async def _broadcast_poll_loop(interval_seconds: int, web_client: WebClient) -> None:
    """Background loop that checks for undelivered global broadcasts."""
    logger.info("Broadcast poll loop started (interval=%d s)", interval_seconds)

    while True:
        await asyncio.sleep(interval_seconds)
        try:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, _run_broadcast_poll, web_client)
        except Exception as exc:
            logger.error("Broadcast poll failed: %s", exc)


# ---------------------------------------------------------------------------
# Feedback: Block Kit buttons + interactive handler
# ---------------------------------------------------------------------------

_SLACK_SECTION_MAX = 3000


_CONFIDENCE_CONTEXT = {
    "low": ":warning: _Low confidence answer — consider reaching out to a team member for a more definitive answer._",
    "medium": ":large_blue_circle: _Based on partially matching sources. If this doesn't fully address your question, consider asking the team._",
}


def _build_response_blocks(
    text: str,
    include_feedback_buttons: bool = True,
    confidence_level: str | None = None,
) -> list[dict[str, Any]]:
    """Build Block Kit blocks for a bot response with optional feedback buttons.

    Splits long text across multiple section blocks (3000-char Slack limit).
    Optionally adds a confidence indicator context block (``"low"`` or
    ``"medium"``).  ``"high"`` or ``None`` suppresses the indicator.
    """
    blocks: list[dict[str, Any]] = []

    remaining = text
    while remaining:
        if len(remaining) <= _SLACK_SECTION_MAX:
            chunk = remaining
            remaining = ""
        else:
            split_at = remaining.rfind("\n", 0, _SLACK_SECTION_MAX)
            if split_at <= 0:
                split_at = _SLACK_SECTION_MAX
            chunk = remaining[:split_at]
            remaining = remaining[split_at:].lstrip("\n")

        blocks.append({
            "type": "section",
            "text": {"type": "mrkdwn", "text": chunk},
        })

    # Confidence indicator (before feedback buttons)
    confidence_text = _CONFIDENCE_CONTEXT.get(confidence_level or "")
    if confidence_text:
        blocks.append({
            "type": "context",
            "elements": [{"type": "mrkdwn", "text": confidence_text}],
        })

    if include_feedback_buttons:
        blocks.append({"type": "divider"})
        blocks.append({
            "type": "actions",
            "block_id": "feedback_actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": ":thumbsup: Helpful", "emoji": True},
                    "style": "primary",
                    "action_id": "feedback_helpful",
                    "value": "helpful",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": ":thumbsdown: Not Helpful", "emoji": True},
                    "action_id": "feedback_not_helpful",
                    "value": "not_helpful",
                },
            ],
        })

    return blocks


# ---------------------------------------------------------------------------
# Streaming: post a status message, stream LLM tokens, then finalize
# ---------------------------------------------------------------------------

_STREAM_UPDATE_INTERVAL = 1.5  # seconds between Slack chat_update calls
_STATUS_THINKING = ":thinking_face: Thinking..."
_STREAMING_CURSOR = " :black_small_square:"


def _post_status(
    web_client: WebClient,
    channel_id: str,
    thread_ts: str,
    text: str,
) -> str:
    """Post a status message and return its ts for later updates."""
    resp = web_client.chat_postMessage(
        channel=channel_id,
        thread_ts=thread_ts,
        text=text,
    )
    return resp["ts"]


def _update_message(
    web_client: WebClient,
    channel_id: str,
    message_ts: str,
    text: str,
    blocks: list[dict[str, Any]] | None = None,
) -> None:
    """Update an existing Slack message (plain text or blocks)."""
    kwargs: dict[str, Any] = {
        "channel": channel_id,
        "ts": message_ts,
        "text": text,
    }
    if blocks is not None:
        kwargs["blocks"] = blocks
    web_client.chat_update(**kwargs)


def _stream_llm_to_slack(
    web_client: WebClient,
    channel_id: str,
    message_ts: str,
    stream_iter,
) -> str:
    """Consume an LLM streaming iterator, periodically updating a Slack message.

    Returns the fully accumulated response text.
    """
    import time as _time

    accumulated = ""
    last_update = _time.monotonic()

    for chunk in stream_iter:
        accumulated += chunk
        now = _time.monotonic()
        if now - last_update >= _STREAM_UPDATE_INTERVAL:
            _update_message(
                web_client, channel_id, message_ts,
                accumulated + _STREAMING_CURSOR,
            )
            last_update = now

    return accumulated


def _handle_feedback_action(
    web_client: WebClient,
    payload: dict[str, Any],
) -> None:
    """Handle a feedback button click (block_actions interaction)."""
    from .db import get_db_client

    action = payload.get("actions", [{}])[0]
    feedback_value = action.get("value", "")
    user_id = payload.get("user", {}).get("id", "")
    channel_id = payload.get("channel", {}).get("id", "")
    message = payload.get("message", {})
    message_ts = message.get("ts", "")
    thread_ts = message.get("thread_ts", message_ts)

    if feedback_value not in ("helpful", "not_helpful"):
        logger.warning("Unknown feedback value: %s", feedback_value)
        return

    # Record feedback (look up context for query + result IDs)
    try:
        db = get_db_client()

        # Look up feedback context (query + result IDs saved at response time)
        query_text = None
        search_result_ids = None
        try:
            context_rows = db.select(
                "kb_feedback_context",
                filters={"channel_id": channel_id, "message_ts": message_ts},
                limit=1,
            )
            if context_rows:
                query_text = context_rows[0].get("query")
                search_result_ids = context_rows[0].get("search_result_ids")
        except Exception as exc:
            logger.warning("Failed to look up feedback context: %s", exc)

        db.insert("kb_feedback", {
            "channel_id": channel_id,
            "thread_ts": thread_ts,
            "message_ts": message_ts,
            "user_id": user_id,
            "feedback": feedback_value,
            "query": query_text,
            "search_result_ids": search_result_ids,
        })
        try:
            from .metrics import FEEDBACK_TOTAL
            FEEDBACK_TOTAL.labels(feedback=feedback_value).inc()
        except Exception:
            pass
    except Exception as exc:
        logger.error("Failed to record feedback: %s", exc)

    # Update the message: remove buttons, add thank-you text
    try:
        existing_blocks = message.get("blocks", [])
        # Remove the feedback actions block and the divider before it
        updated_blocks = [
            b for b in existing_blocks
            if b.get("block_id") != "feedback_actions"
        ]
        # Remove last divider (the one before the actions)
        for i in range(len(updated_blocks) - 1, -1, -1):
            if updated_blocks[i].get("type") == "divider":
                updated_blocks.pop(i)
                break

        emoji = ":thumbsup:" if feedback_value == "helpful" else ":thumbsdown:"
        updated_blocks.append({
            "type": "context",
            "elements": [{
                "type": "mrkdwn",
                "text": f"{emoji} Thanks for your feedback!",
            }],
        })

        web_client.chat_update(
            channel=channel_id,
            ts=message_ts,
            text=message.get("text", ""),
            blocks=updated_blocks,
        )
    except Exception as exc:
        logger.error("Failed to update message after feedback: %s", exc)


# ---------------------------------------------------------------------------
# Feature 10: Debounced ingestion
# ---------------------------------------------------------------------------
def _schedule_ingestion(
    loop: asyncio.AbstractEventLoop,
    channel_id: str,
    thread_ts: str,
) -> None:
    """Schedule (or reschedule) a debounced ingestion for a thread."""
    from .settings import get_settings

    delay = get_settings().slack_event_ingestion_delay
    key = f"{channel_id}:{thread_ts}"

    with _lock:
        # Cancel existing timer if any
        existing = _pending_ingestions.pop(key, None)
        if existing:
            existing.cancel()
            logger.debug("Reset ingestion timer for %s", key)

        # Schedule new timer
        handle = loop.call_later(
            delay,
            lambda: asyncio.ensure_future(_run_ingestion(channel_id, thread_ts)),
        )
        _pending_ingestions[key] = handle
        logger.debug("Scheduled ingestion for %s in %ds", key, delay)


async def _run_ingestion(channel_id: str, thread_ts: str) -> None:
    """Ingest a single thread through the full pipeline."""
    key = f"{channel_id}:{thread_ts}"
    with _lock:
        _pending_ingestions.pop(key, None)

    logger.info("Auto-ingesting thread %s in %s", thread_ts, channel_id)

    try:
        from .slack import (
            fetch_thread_messages,
            format_thread_for_llm,
            get_thread_permalink,
        )
        from .db import get_db_client
        from .pipeline import process_thread

        db = get_db_client()

        messages = fetch_thread_messages(channel_id, thread_ts)
        raw_text = format_thread_for_llm(messages)
        permalink = get_thread_permalink(channel_id, thread_ts)

        result = process_thread(
            db=db,
            thread_ts=thread_ts,
            channel_id=channel_id,
            raw_text=raw_text,
            source_link=permalink,
            message_count=len(messages),
        )
        logger.info(
            "Auto-ingestion result for %s/%s: %s",
            channel_id, thread_ts, result.get("status"),
        )
    except Exception as exc:
        logger.error("Auto-ingestion failed for %s/%s: %s", channel_id, thread_ts, exc)


# ---------------------------------------------------------------------------
# Socket Mode event handler
# ---------------------------------------------------------------------------
def _make_event_handler(
    web_client: WebClient,
    bot_user_id: str,
    loop: asyncio.AbstractEventLoop,
):
    """Create the Socket Mode request handler."""

    def handle(client: SocketModeClient, req: SocketModeRequest) -> None:
        # Acknowledge immediately
        client.send_socket_mode_response(SocketModeResponse(envelope_id=req.envelope_id))

        # Metrics: count incoming events
        try:
            from .metrics import SLACK_EVENTS_TOTAL
            SLACK_EVENTS_TOTAL.labels(type=req.type).inc()
        except Exception:
            pass

        # Handle interactive messages (feedback button clicks)
        if req.type == "interactive":
            payload = req.payload or {}
            if payload.get("type") == "block_actions":
                actions = payload.get("actions", [])
                if actions and actions[0].get("action_id", "").startswith("feedback_"):
                    threading.Thread(
                        target=_handle_feedback_action,
                        args=(web_client, payload),
                        daemon=True,
                    ).start()
            return

        if req.type != "events_api":
            return

        event = req.payload.get("event", {})
        event_type = event.get("type")

        # Only handle message events
        if event_type != "message":
            return

        # Skip bot messages, message_changed, etc.
        if event.get("subtype"):
            return

        # Skip messages from ourselves
        if event.get("user") == bot_user_id:
            return

        channel_id = event.get("channel", "")
        channel_type = event.get("channel_type", "")
        text = event.get("text", "")
        thread_ts = event.get("thread_ts")  # None for top-level messages
        message_ts = event.get("ts", "")
        user_id = event.get("user", "")

        # Skip bot response if message starts with ## (quiet prefix)
        if text.lstrip().startswith(SKIP_RESPONSE_PREFIX):
            return

        # Feature 11: DM — admin commands or Q&A
        if channel_type == "im" and text.strip():
            threading.Thread(
                target=_handle_dm,
                args=(web_client, channel_id, user_id, text, message_ts,
                      thread_ts, bot_user_id),
                daemon=True,
            ).start()
            return

        # @mention: respond in any channel the bot is a member of
        if f"<@{bot_user_id}>" in text:
            cleaned = _strip_bot_mention(text, bot_user_id)
            if cleaned:
                # Check for ! commands via @mention (e.g. "@bot !sync")
                cleaned_stripped = cleaned.strip()
                if _is_admin_command(cleaned_stripped):
                    command_text = cleaned_stripped[1:].strip()
                    reply_ts = thread_ts or message_ts
                    threading.Thread(
                        target=_handle_admin_command,
                        args=(web_client, channel_id, user_id, command_text, reply_ts),
                        daemon=True,
                    ).start()
                elif thread_ts:
                    threading.Thread(
                        target=_bot_channel_reply,
                        args=(web_client, channel_id, thread_ts, cleaned, bot_user_id),
                        daemon=True,
                    ).start()
                else:
                    threading.Thread(
                        target=_auto_respond,
                        args=(web_client, channel_id, message_ts, cleaned),
                        daemon=True,
                    ).start()
            return

        # Only act on watched channels
        watched = _get_watched_channels()
        if channel_id not in watched:
            return

        is_bot_channel = watched[channel_id]

        if is_bot_channel:
            # Bot channel: respond to top-level AND thread follow-ups
            if not thread_ts and text.strip():
                threading.Thread(
                    target=_auto_respond,
                    args=(web_client, channel_id, message_ts, text),
                    daemon=True,
                ).start()
            elif thread_ts and text.strip():
                threading.Thread(
                    target=_bot_channel_reply,
                    args=(web_client, channel_id, thread_ts, text, bot_user_id),
                    daemon=True,
                ).start()
            # No ingestion for bot channels
        else:
            # Regular watched channel: ingest only (no auto-respond)
            ingest_ts = thread_ts or message_ts
            _schedule_ingestion(loop, channel_id, ingest_ts)

    return handle


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def run_bot() -> None:
    """Start the Slack Socket Mode bot (blocking).

    Connects via WebSocket and listens for message events in watched channels.
    """
    from .settings import get_settings

    s = get_settings()

    if not s.slack_bot_token:
        raise ValueError("SLACK_BOT_TOKEN is required")
    if not s.slack_app_token:
        raise ValueError("SLACK_APP_TOKEN is required (xapp-... token for Socket Mode)")

    web_client = WebClient(token=s.slack_bot_token)

    # Resolve our own bot user ID so we can skip self-messages
    auth = web_client.auth_test()
    bot_user_id = auth.get("user_id", "")
    logger.info("Bot connected as %s (user_id=%s)", auth.get("user", "?"), bot_user_id)

    # Set up asyncio loop for debounced ingestion timers
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()

    # Start background Slack channel sync if configured
    slack_sync_interval = s.slack_sync_interval_minutes
    if slack_sync_interval > 0:
        asyncio.run_coroutine_threadsafe(
            _slack_sync_loop(slack_sync_interval),
            loop,
        )
        logger.info("Slack sync loop scheduled (every %d min)", slack_sync_interval)

    # Start background Confluence sync if configured
    sync_interval = s.confluence_sync_interval_minutes
    if sync_interval > 0:
        asyncio.run_coroutine_threadsafe(
            _confluence_sync_loop(sync_interval),
            loop,
        )
        logger.info("Confluence sync loop scheduled (every %d min)", sync_interval)

    # Start background channel cleanup if retention is configured
    retention_days = s.channel_retention_days
    if retention_days > 0:
        asyncio.run_coroutine_threadsafe(
            _channel_cleanup_loop(retention_days),
            loop,
        )
        logger.info("Channel cleanup loop scheduled (retention=%d days)", retention_days)

    # Start broadcast poll loop if configured
    broadcast_interval = s.broadcast_poll_interval_seconds
    if broadcast_interval > 0:
        asyncio.run_coroutine_threadsafe(
            _broadcast_poll_loop(broadcast_interval, web_client),
            loop,
        )
        logger.info("Broadcast poll loop scheduled (every %d s)", broadcast_interval)

    # Create Socket Mode client
    sm_client = SocketModeClient(
        app_token=s.slack_app_token,
        web_client=web_client,
    )

    handler = _make_event_handler(web_client, bot_user_id, loop)
    sm_client.socket_mode_request_listeners.append(handler)

    logger.info(
        "Starting Socket Mode bot (auto-respond threshold=%.2f, "
        "ingestion delay=%ds)...",
        s.slack_auto_respond_threshold,
        s.slack_event_ingestion_delay,
    )
    print(
        f"kb Slack listener started!\n"
        f"  Auto-respond threshold: {s.slack_auto_respond_threshold}\n"
        f"  Auto-respond matches:   {s.slack_auto_respond_match_count}\n"
        f"  Ingestion delay:        {s.slack_event_ingestion_delay}s\n"
        f"Press Ctrl+C to stop."
    )

    sm_client.connect()

    # Block until interrupted
    try:
        import signal
        event = threading.Event()
        signal.signal(signal.SIGINT, lambda *_: event.set())
        event.wait()
    except KeyboardInterrupt:
        pass
    finally:
        logger.info("Shutting down Socket Mode bot...")
        sm_client.close()
        loop.call_soon_threadsafe(loop.stop)
        print("\nBot stopped.")
