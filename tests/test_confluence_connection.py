"""Integration test for Confluence connection, page listing, and ingestion.

Supports two modes:
  1. Space mode:  list all pages in a space
  2. Page mode:   list all descendant subpages under a parent page (URL or ID)

Usage:
    # All pages in a space, ingest top 3:
    uv run python -m tests.test_confluence_connection --space SUP

    # All subpages under a parent page, ingest top 3:
    uv run python -m tests.test_confluence_connection --page https://your-org.atlassian.net/wiki/spaces/SUP/pages/123456789/Knowledge+Base

    # Same, but by page ID:
    uv run python -m tests.test_confluence_connection --page 2668790876

    # Control how many to ingest (default 3):
    uv run python -m tests.test_confluence_connection --page 2668790876 --ingest 5
"""

from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Confluence connection and ingest pages")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--space", help="Confluence space key (e.g. SUP)")
    group.add_argument("--page", help="Parent page URL or numeric ID — fetches all descendants")
    parser.add_argument("--ingest", type=int, default=3, help="Number of pages to ingest (default 3)")
    args = parser.parse_args()

    from utils.settings import get_settings
    from utils.confluence import (
        get_confluence_client,
        fetch_space_pages,
        fetch_descendant_pages,
        extract_page_id_from_url,
    )
    from utils.confluence_pipeline import process_page
    from utils.db import get_db_client

    s = get_settings()

    # 1. Check credentials
    base_url = s.confluence_base_url or s.jira_base_url
    if not base_url:
        print("ERROR: Neither CONFLUENCE_BASE_URL nor JIRA_BASE_URL is set in .env")
        sys.exit(1)
    if not s.jira_email or not s.jira_api_token:
        print("ERROR: JIRA_EMAIL and JIRA_API_TOKEN are required in .env")
        sys.exit(1)

    print(f"Base URL: {base_url}")
    print(f"Email:    {s.jira_email}")

    # 2. Test API connectivity
    print("\n--- Testing API connectivity ---")
    client = get_confluence_client()
    resp = client.get("/wiki/api/v2/spaces", params={"limit": 1})
    resp.raise_for_status()
    print("API reachable")

    # 3. Fetch pages
    if args.space:
        print(f"\n--- Fetching pages in space '{args.space}' ---")
        pages = fetch_space_pages(args.space)
    else:
        # Resolve URL to page ID if needed
        page_input = args.page
        if page_input.startswith("http"):
            page_id = extract_page_id_from_url(page_input)
            if not page_id:
                print(f"ERROR: Could not extract page ID from URL: {page_input}")
                sys.exit(1)
            print(f"\nExtracted page ID: {page_id}")
        else:
            page_id = page_input

        print(f"\n--- Fetching descendant pages under {page_id} ---")
        pages = fetch_descendant_pages(page_id)

    if not pages:
        print("No pages found")
        sys.exit(1)

    print(f"Found {len(pages)} page(s):\n")
    for pg in pages:
        print(f"  [{pg['page_id']}] {pg['title']}")
        print(f"    {pg['url']}")

    # 4. Ingest top N
    to_ingest = pages[:args.ingest]
    print(f"\n--- Ingesting {len(to_ingest)} of {len(pages)} page(s) ---\n")

    db = get_db_client()
    succeeded = 0

    for pg in to_ingest:
        pg_id = pg["page_id"]
        title = pg["title"]
        print(f"Page: '{title}' ({pg_id})")

        result = process_page(
            db=db,
            page_id=pg_id,
            force=True,
            on_progress=lambda msg: print(f"  {msg}"),
        )

        status = result.get("status", "unknown")
        chunks = result.get("chunks_processed", 0)
        failed = result.get("chunks_failed", 0)
        print(f"  -> {status}: {chunks} chunks embedded, {failed} failed\n")

        if status in ("created", "updated"):
            succeeded += 1

    print(f"Done: {succeeded}/{len(to_ingest)} page(s) ingested successfully")


if __name__ == "__main__":
    main()
