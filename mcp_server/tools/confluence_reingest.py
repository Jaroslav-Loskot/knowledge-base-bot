"""Confluence hard re-ingest tool — delete chunks and re-process from scratch."""

from __future__ import annotations

from typing import Any

from fastmcp import Context

from .._app import mcp, logger


@mcp.tool(name="reingest_confluence")
async def reingest_confluence(
    ctx: Context,
    page_id: str | None = None,
    page_url: str | None = None,
    include_descendants: bool = False,
) -> dict[str, Any]:
    """Hard re-ingest Confluence pages: delete all existing chunks and
    re-process from scratch, ignoring content hashes.

    Use this when chunking logic, embedding models, or HTML parsing
    have changed and you need pages re-processed even though the
    source content in Confluence hasn't changed.

    Args:
        page_id: Confluence page ID (numeric string, e.g. '12345').
        page_url: Full Confluence page URL (alternative to page_id).
        include_descendants: Also re-ingest all descendant subpages. Default False.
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

    # Build page list
    page_ids = [page_id]
    if include_descendants:
        from utils.confluence import fetch_descendant_pages
        try:
            descendants = fetch_descendant_pages(page_id)
            page_ids += [str(d["page_id"]) for d in descendants]
            await ctx.info(
                f"Found {len(descendants)} descendant(s) — "
                f"re-ingesting {len(page_ids)} page(s) total"
            )
        except Exception as exc:
            await ctx.error(f"Failed to fetch descendants: {exc}")
            raise

    summary: list[dict[str, Any]] = []
    counts = {"created": 0, "updated": 0, "failed": 0}

    for i, pid in enumerate(page_ids):
        await ctx.info(f"\n[{i + 1}/{len(page_ids)}] Re-ingesting page {pid}...")

        # Delete existing chunks for this page
        try:
            db.delete("kb_confluence_chunks", filters={"page_id": pid})
            await ctx.info(f"  Deleted existing chunks for {pid}")
        except Exception as exc:
            await ctx.error(f"  Failed to delete chunks: {exc}")

        # Reset the content hash so process_page treats it as new
        try:
            db.update(
                "kb_confluence_pages",
                {"content_hash": None, "status": "pending"},
                filters={"page_id": pid},
            )
        except Exception:
            pass  # page may not be tracked yet

        # Re-process
        progress_messages: list[str] = []
        try:
            result = process_page(
                db=db,
                page_id=pid,
                force=True,
                on_progress=lambda msg: progress_messages.append(msg),
            )
            for msg in progress_messages:
                await ctx.info(f"  -> {msg}")

            status = result.get("status", "failed")
            title = result.get("title", pid)
            chunks = result.get("chunks_processed", 0)
            failed = result.get("chunks_failed", 0)

            counts[status] = counts.get(status, 0) + 1
            await ctx.info(
                f"  Page '{title}': {status} — "
                f"{chunks} chunks embedded, {failed} failed"
            )
            summary.append({"page_id": pid, "title": title, **result})

        except Exception as exc:
            for msg in progress_messages:
                await ctx.info(f"  -> {msg}")
            await ctx.error(f"  Re-ingestion failed: {exc}")
            counts["failed"] += 1
            summary.append({"page_id": pid, "status": "failed", "error": str(exc)})

    # Rebuild tree
    rebuild_confluence_tree(db)

    await ctx.info(
        f"\nRe-ingestion complete: {counts.get('created', 0)} created, "
        f"{counts.get('updated', 0)} updated, {counts['failed']} failed"
    )

    return {
        "pages_processed": len(page_ids),
        **counts,
        "summary": summary,
    }
