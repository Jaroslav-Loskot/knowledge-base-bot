"""RAG search tools — find similar content across Slack threads and Confluence pages."""

from __future__ import annotations

import time
from typing import Any

from fastmcp import Context

from .._app import mcp, logger


@mcp.tool(name="search_threads")
async def search_threads(
    query: str,
    ctx: Context,
    match_count: int = 5,
    similarity_threshold: float = 0.5,
    channel_id: str | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Search ingested Slack threads by semantic similarity.

    Embeds the query text and finds the most similar problem/resolution
    pairs in the database using vector similarity search (cosine distance).

    Args:
        query: The search query (natural language description of a problem).
        match_count: Maximum number of results to return (1-20). Default 5.
        similarity_threshold: Minimum similarity score (0.0-1.0). Default 0.5.
        channel_id: Optional channel ID to restrict search to a single channel.
        tags: Optional list of tags — results must match at least one tag.
    """
    if not query or not query.strip():
        raise ValueError("query must be non-empty")
    if match_count < 1 or match_count > 20:
        raise ValueError("match_count must be between 1 and 20")
    if similarity_threshold < 0.0 or similarity_threshold > 1.0:
        raise ValueError("similarity_threshold must be between 0.0 and 1.0")

    from utils.client import get_embedding
    from utils.db import get_db_client
    from utils.settings import get_settings

    _t0 = time.monotonic()
    db = get_db_client()
    s = get_settings()

    # 1. Optionally rewrite the query for better semantic matching
    effective_query = query.strip()
    if s.query_rewrite_enabled:
        from utils.llm_utils import rewrite_search_query
        rewritten = rewrite_search_query(effective_query)
        if rewritten != effective_query:
            await ctx.info(f"Rewrote query: '{effective_query[:60]}' -> '{rewritten[:60]}'")
            effective_query = rewritten

    # 2. Embed the query
    await ctx.info(f"Embedding query: '{effective_query[:80]}...'")
    try:
        query_embedding = get_embedding(text=effective_query)
    except Exception as exc:
        await ctx.error(f"Failed to embed query: {exc}")
        raise

    # 3. Call the RPC search function
    filters = []
    if channel_id:
        filters.append(f"channel={channel_id.strip()}")
    if tags:
        filters.append(f"tags={tags}")
    filter_desc = f" (filters: {', '.join(filters)})" if filters else ""
    await ctx.info(f"Searching for top {match_count} matches{filter_desc}...")

    try:
        rpc_params: dict[str, Any] = {
            "query_embedding": str(query_embedding),
            "match_count": match_count,
            "similarity_threshold": similarity_threshold,
        }
        if channel_id:
            rpc_params["filter_channel_id"] = channel_id.strip()
        if tags:
            rpc_params["filter_tags"] = tags

        results = db.call_rpc("kb_search_threads", rpc_params)
    except Exception as exc:
        await ctx.error(f"Search failed: {exc}")
        raise

    # Apply feedback-driven boosting (if enabled)
    if s.feedback_boost_enabled and results:
        from utils.feedback_boost import apply_feedback_boost
        results = apply_feedback_boost(
            results, db,
            boost_weight=s.feedback_boost_weight,
            penalty_weight=s.feedback_penalty_weight,
            feedback_window_days=s.feedback_window_days,
        )

    await ctx.info(f"Found {len(results)} match(es)")

    try:
        from utils.metrics import SEARCH_TOTAL, SEARCH_LATENCY
        SEARCH_TOTAL.labels(source="mcp").inc()
        SEARCH_LATENCY.labels(source="mcp").observe(time.monotonic() - _t0)
    except Exception:
        pass

    # 4. Format results — resolve channel names for display
    channel_name_map = {
        ch["channel_id"]: ch.get("channel_name") or ch["channel_id"]
        for ch in db.select("kb_channels", columns="channel_id,channel_name")
    }

    matches = []
    for row in results:
        pair = row.get("pair") or {}
        cid = row.get("channel_id")
        matches.append({
            "id": row.get("id"),
            "channel_id": cid,
            "channel_name": channel_name_map.get(cid, cid),
            "thread_ts": row.get("thread_ts"),
            "source_link": row.get("source_link"),
            "pair": pair,
            "tags": row.get("tags"),
            "similarity": round(row.get("similarity", 0), 4),
        })

    return {
        "query": query.strip(),
        "rewritten_query": effective_query if effective_query != query.strip() else None,
        "match_count": len(matches),
        "matches": matches,
    }


@mcp.tool(name="search_knowledge_base")
async def search_knowledge_base(
    query: str,
    ctx: Context,
    match_count: int = 5,
    similarity_threshold: float = 0.5,
    source: str | None = None,
    channel_id: str | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Search the entire knowledge base (Slack threads + Confluence pages).

    Embeds the query text and finds the most similar content across
    both Slack threads and Confluence page chunks using vector similarity.

    Args:
        query: Natural language search query.
        match_count: Maximum results (1-20). Default 5.
        similarity_threshold: Minimum similarity (0.0-1.0). Default 0.5.
        source: Filter by source type: 'slack', 'confluence', or None for both.
        channel_id: Filter Slack results to a specific channel (ignored for Confluence).
        tags: Filter by tags — Slack results must match at least one (ignored for Confluence).
    """
    if not query or not query.strip():
        raise ValueError("query must be non-empty")
    if match_count < 1 or match_count > 20:
        raise ValueError("match_count must be between 1 and 20")
    if similarity_threshold < 0.0 or similarity_threshold > 1.0:
        raise ValueError("similarity_threshold must be between 0.0 and 1.0")
    if source and source not in ("slack", "confluence"):
        raise ValueError("source must be 'slack', 'confluence', or None")

    from utils.client import get_embedding
    from utils.db import get_db_client
    from utils.settings import get_settings

    _t0 = time.monotonic()
    db = get_db_client()
    s = get_settings()

    # 1. Optionally rewrite the query for better semantic matching
    effective_query = query.strip()
    if s.query_rewrite_enabled:
        from utils.llm_utils import rewrite_search_query
        rewritten = rewrite_search_query(effective_query)
        if rewritten != effective_query:
            await ctx.info(f"Rewrote query: '{effective_query[:60]}' -> '{rewritten[:60]}'")
            effective_query = rewritten

    # 2. Embed the query
    await ctx.info(f"Embedding query: '{effective_query[:80]}...'")
    try:
        query_embedding = get_embedding(text=effective_query)
    except Exception as exc:
        await ctx.error(f"Failed to embed query: {exc}")
        raise

    # 3. Call the unified RPC search function
    source_desc = f" (source={source})" if source else " (all sources)"
    await ctx.info(f"Searching for top {match_count} matches{source_desc}...")

    try:
        rpc_params: dict[str, Any] = {
            "query_embedding": str(query_embedding),
            "match_count": match_count,
            "similarity_threshold": similarity_threshold,
        }
        if channel_id:
            rpc_params["filter_channel_id"] = channel_id.strip()
        if tags:
            rpc_params["filter_tags"] = tags
        if source:
            rpc_params["filter_source"] = source

        if s.hybrid_search_enabled:
            rpc_params["query_text"] = effective_query
            rpc_params["vector_weight"] = s.hybrid_search_vector_weight
            rpc_name = "kb_search_hybrid"
        else:
            rpc_name = "kb_search_all"

        results = db.call_rpc(rpc_name, rpc_params)
    except Exception as exc:
        await ctx.error(f"Search failed: {exc}")
        raise

    # Apply feedback-driven boosting (if enabled)
    if s.feedback_boost_enabled and results:
        from utils.feedback_boost import apply_feedback_boost
        results = apply_feedback_boost(
            results, db,
            boost_weight=s.feedback_boost_weight,
            penalty_weight=s.feedback_penalty_weight,
            feedback_window_days=s.feedback_window_days,
        )

    await ctx.info(f"Found {len(results)} match(es)")

    try:
        from utils.metrics import SEARCH_TOTAL, SEARCH_LATENCY
        SEARCH_TOTAL.labels(source="mcp").inc()
        SEARCH_LATENCY.labels(source="mcp").observe(time.monotonic() - _t0)
    except Exception:
        pass

    # 4. Format results — resolve channel names for Slack results
    channel_name_map = {
        ch["channel_id"]: ch.get("channel_name") or ch["channel_id"]
        for ch in db.select("kb_channels", columns="channel_id,channel_name")
    }

    matches = []
    for row in results:
        match: dict[str, Any] = {
            "id": row.get("id"),
            "source_type": row.get("source_type"),
            "source_id": row.get("source_id"),
            "source_link": row.get("source_link"),
            "title": row.get("title"),
            "content": row.get("content") or {},
            "tags": row.get("tags"),
            "similarity": round(row.get("similarity", 0), 4),
        }
        if row.get("source_type") == "slack":
            sid = row.get("source_id")
            match["channel_name"] = channel_name_map.get(sid, sid)
        matches.append(match)

    return {
        "query": query.strip(),
        "rewritten_query": effective_query if effective_query != query.strip() else None,
        "match_count": len(matches),
        "matches": matches,
    }
