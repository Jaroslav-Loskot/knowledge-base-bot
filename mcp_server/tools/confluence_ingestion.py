"""Confluence page ingestion tool — fetch, chunk, embed, store."""

from __future__ import annotations

from typing import Any

from fastmcp import Context

from .._app import mcp, logger


@mcp.tool(name="ingest_confluence_page")
async def ingest_confluence_page(
    ctx: Context,
    page_id: str | None = None,
    page_url: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Ingest a single Confluence page into the knowledge base.

    Fetches the page content from Confluence, chunks it into
    embedding-sized pieces, embeds each chunk, and stores them
    in the database.  If the page is not yet tracked, it is
    automatically added as an active page.

    Unchanged pages are skipped unless force=True.

    Args:
        page_id: Confluence page ID (numeric string, e.g. '12345').
        page_url: Full Confluence page URL (alternative to page_id).
        force: Re-process even if content hash is unchanged. Default False.
    """
    # Resolve URL to page_id if needed
    if page_url and not page_id:
        from utils.confluence import extract_page_id_from_url
        page_id = extract_page_id_from_url(page_url)
        if not page_id:
            raise ValueError(f"Could not extract page ID from URL: {page_url}")
        await ctx.info(f"Extracted page ID {page_id} from URL")

    if not page_id or not page_id.strip():
        raise ValueError("page_id or page_url must be provided")

    page_id = page_id.strip()

    from utils.db import get_db_client
    from utils.confluence_pipeline import process_page, rebuild_confluence_tree

    db = get_db_client()

    # Auto-add page to tracking if not already present
    existing = db.select(
        "kb_confluence_pages",
        columns="page_id,is_active",
        filters={"page_id": page_id},
        limit=1,
    )
    is_new_tracking = not existing

    if is_new_tracking:
        await ctx.info(f"Page {page_id} not yet tracked — adding to active pages...")

    await ctx.info(f"Starting ingestion for Confluence page {page_id}...")

    progress_messages: list[str] = []
    try:
        result = process_page(
            db=db,
            page_id=page_id,
            force=force,
            on_progress=lambda msg: progress_messages.append(msg),
        )

        # Flush progress messages to MCP context
        for msg in progress_messages:
            await ctx.info(f"  -> {msg}")

        status = result.get("status", "unknown")
        title = result.get("title", page_id)

        if status == "unchanged":
            await ctx.info(f"Page '{title}' is unchanged — skipped")
        elif status == "deleted":
            await ctx.info(f"Page '{title}' no longer exists in Confluence")
        elif status == "failed":
            await ctx.error(f"Page '{title}' failed: {result.get('error', 'unknown')}")
        else:
            chunks = result.get("chunks_processed", 0)
            failed = result.get("chunks_failed", 0)
            await ctx.info(
                f"Page '{title}' {status}: "
                f"{chunks} chunks embedded, {failed} failed"
            )

        # Rebuild tree if a new page was added
        if is_new_tracking:
            rebuild_confluence_tree(db)

        return result

    except Exception as exc:
        # Flush any progress captured before the error
        for msg in progress_messages:
            await ctx.info(f"  -> {msg}")
        await ctx.error(f"Ingestion failed: {exc}")
        raise
