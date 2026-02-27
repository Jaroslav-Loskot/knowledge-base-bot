"""Confluence page management tool — list, add, remove, toggle tracked pages."""

from __future__ import annotations

from typing import Any

from fastmcp import Context

from .._app import mcp, logger


@mcp.tool(name="manage_confluence_pages")
async def manage_confluence_pages(
    action: str,
    ctx: Context,
    page_id: str | None = None,
    page_url: str | None = None,
    space_key: str | None = None,
    include_descendants: bool = False,
    top_k: int = 50,
) -> dict[str, Any]:
    """Manage tracked Confluence pages for ingestion.

    Args:
        action: One of 'list', 'add', 'remove', 'activate', 'deactivate', 'sync_all'.
        page_id: Confluence page ID (numeric string). Required for add/remove/activate/deactivate.
        page_url: Alternative to page_id — full Confluence page URL (ID will be extracted).
        space_key: Optional space key filter for 'list'.
        include_descendants: When True with 'deactivate', also deactivate all descendant subpages.
        top_k: Not used (kept for consistency). Default 50.
    """
    valid_actions = ("list", "add", "remove", "activate", "deactivate", "sync_all")
    action = action.strip().lower()
    if action not in valid_actions:
        raise ValueError(f"action must be one of {valid_actions}")

    from utils.db import get_db_client

    db = get_db_client()

    # Resolve page_url to page_id if needed
    if page_url and not page_id:
        from utils.confluence import extract_page_id_from_url
        page_id = extract_page_id_from_url(page_url)
        if not page_id:
            raise ValueError(f"Could not extract page ID from URL: {page_url}")
        await ctx.info(f"Extracted page ID {page_id} from URL")

    # ---- list ----
    if action == "list":
        filters: dict[str, Any] | None = None
        if space_key:
            filters = {"space_key": space_key.strip()}
        pages = db.select(
            "kb_confluence_pages",
            filters=filters,
            order_by="created_at",
        )
        # Enrich with chunk counts
        for pg in pages:
            chunks = db.select(
                "kb_confluence_chunks",
                columns="id,status",
                filters={"page_id": pg["page_id"]},
            )
            pg["chunk_count"] = len(chunks)
            pg["chunks_processed"] = sum(
                1 for c in chunks if c.get("status") == "processed"
            )
            pg["chunks_failed"] = sum(
                1 for c in chunks if c.get("status") == "failed"
            )
        return {"pages": pages}

    # ---- actions requiring page_id ----
    if action in ("add", "remove", "activate", "deactivate"):
        if not page_id or not page_id.strip():
            raise ValueError(f"page_id (or page_url) is required for '{action}'")
        page_id = page_id.strip()

    # ---- add ----
    if action == "add":
        from utils.confluence import fetch_page_content

        # Validate page exists via Confluence API
        try:
            page_data = fetch_page_content(page_id)
            title = page_data["title"]
            await ctx.info(f"Validated page: '{title}'")
        except Exception as exc:
            await ctx.error(f"Could not validate page via Confluence API: {exc}")
            raise

        db.insert("kb_confluence_pages", {
            "page_id": page_id,
            "title": title,
            "space_key": page_data.get("space_key"),
            "url": page_data.get("url"),
            "path": page_data.get("path"),
            "is_active": True,
        })
        await ctx.info(f"Added page {page_id} ('{title}')")

        # Rebuild tree to include the new page
        from utils.confluence_pipeline import rebuild_confluence_tree
        rebuild_confluence_tree(db)

        return {
            "action": "add",
            "page_id": page_id,
            "title": title,
            "space_key": page_data.get("space_key"),
        }

    # ---- remove ----
    if action == "remove":
        # Delete chunks first, then the page record
        db.delete("kb_confluence_chunks", filters={"page_id": page_id})
        db.delete("kb_confluence_pages", filters={"page_id": page_id})
        await ctx.info(
            f"Removed page {page_id} and all associated chunks from tracking."
        )

        # Rebuild tree without the removed page
        from utils.confluence_pipeline import rebuild_confluence_tree
        rebuild_confluence_tree(db)

        return {"action": "remove", "page_id": page_id}

    # ---- activate / deactivate ----
    if action in ("activate", "deactivate"):
        is_active = action == "activate"

        page_ids_to_update = [page_id]
        if include_descendants and action == "deactivate":
            from utils.confluence import fetch_descendant_pages

            try:
                descendants = fetch_descendant_pages(page_id)
                page_ids_to_update += [str(d["page_id"]) for d in descendants]
                await ctx.info(f"Found {len(descendants)} descendant page(s)")
            except Exception as exc:
                await ctx.warning(f"Could not fetch descendants: {exc}")

        updated = 0
        for pid in page_ids_to_update:
            db.update(
                "kb_confluence_pages",
                {"is_active": is_active},
                filters={"page_id": pid},
            )
            updated += 1

        await ctx.info(
            f"{updated} page(s) {'activated' if is_active else 'deactivated'}"
        )
        return {
            "action": action,
            "page_id": page_id,
            "is_active": is_active,
            "pages_updated": updated,
        }

    # ---- sync_all ----
    if action == "sync_all":
        from utils.confluence_pipeline import process_page

        active_pages = db.select(
            "kb_confluence_pages",
            filters={"is_active": True},
        )
        if not active_pages:
            await ctx.info("No active Confluence pages to sync")
            return {"action": "sync_all", "pages_processed": 0}

        await ctx.info(f"Syncing {len(active_pages)} active page(s)...")
        summary: list[dict[str, Any]] = []

        for pg_idx, pg in enumerate(active_pages):
            pg_id = pg["page_id"]
            pg_title = pg.get("title") or pg_id

            await ctx.info(f"\n--- Page '{pg_title}' ({pg_id}) ---")

            try:
                progress_messages: list[str] = []
                result = process_page(
                    db=db,
                    page_id=pg_id,
                    on_progress=lambda msg: progress_messages.append(msg),
                )

                for msg in progress_messages:
                    await ctx.info(f"  -> {msg}")

                summary.append({
                    "page_id": pg_id,
                    "title": pg_title,
                    **result,
                })

            except Exception as exc:
                await ctx.error(f"Failed: {exc}")
                summary.append({
                    "page_id": pg_id,
                    "title": pg_title,
                    "status": "failed",
                    "error": str(exc),
                })

        # Rebuild the Confluence page tree after sync
        from utils.confluence_pipeline import rebuild_confluence_tree

        tree = rebuild_confluence_tree(db)
        await ctx.info(f"Confluence tree updated:\n{tree}" if tree else "Confluence tree cleared")

        return {
            "action": "sync_all",
            "pages_processed": len(summary),
            "summary": summary,
            "confluence_tree": tree,
        }

    return {"error": f"Unknown action: {action}"}
