"""Daily Confluence page sync script.

Iterates all active pages in kb_confluence_pages and runs the
ingestion pipeline for each.  Unchanged pages are skipped efficiently
(one API call + hash compare, no embedding calls).

Usage:
    uv run python sync_confluence.py

Schedule via cron (e.g. daily at 06:00):
    0 6 * * * cd /path/to/project && uv run python sync_confluence.py
"""

import logging
import sys

from utils.logging_config import setup_logging

setup_logging()
logger = logging.getLogger("kb.sync_confluence")


def sync_all_pages() -> None:
    from utils.db import get_db_client
    from utils.confluence_pipeline import process_page

    db = get_db_client()
    pages = db.select("kb_confluence_pages", filters={"is_active": True})

    if not pages:
        logger.info("No active Confluence pages to sync")
        return

    logger.info("Syncing %d active Confluence page(s)...", len(pages))

    counts = {"created": 0, "updated": 0, "unchanged": 0, "deleted": 0, "failed": 0}

    for page in pages:
        page_id = page["page_id"]
        title = page.get("title") or page_id

        try:
            result = process_page(
                db=db,
                page_id=page_id,
                on_progress=lambda msg: logger.info("  %s: %s", title, msg),
            )
            status = result.get("status", "failed")
            counts[status] = counts.get(status, 0) + 1
            logger.info("Page '%s' (%s): %s", title, page_id, status)

        except Exception as exc:
            logger.error("Page '%s' (%s) failed: %s", title, page_id, exc)
            counts["failed"] += 1

    logger.info(
        "Sync complete: %d created, %d updated, %d unchanged, %d deleted, %d failed",
        counts["created"], counts["updated"],
        counts["unchanged"], counts["deleted"], counts["failed"],
    )

    # Rebuild the Confluence page tree (used as LLM context)
    from utils.confluence_pipeline import rebuild_confluence_tree

    tree = rebuild_confluence_tree(db)
    if tree:
        logger.info("Confluence tree:\n%s", tree)


if __name__ == "__main__":
    try:
        sync_all_pages()
    except Exception as exc:
        logger.error("Sync failed: %s", exc)
        sys.exit(1)
