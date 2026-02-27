"""Confluence REST API client for page content retrieval.

Provides helpers to fetch page content, metadata, and convert
Confluence storage format to plain text for embedding.
"""

from __future__ import annotations

import logging
import re
from html import unescape
from html.parser import HTMLParser
from typing import Any

import httpx

logger = logging.getLogger("kb.confluence")

_client: httpx.Client | None = None


def get_confluence_client() -> httpx.Client:
    """Return (or create) a shared HTTP client with Confluence auth."""
    global _client
    if _client is not None:
        return _client

    from .settings import get_settings

    s = get_settings()
    base_url = s.confluence_base_url or s.jira_base_url
    email = s.jira_email
    api_token = s.jira_api_token

    if not base_url:
        raise ValueError(
            "CONFLUENCE_BASE_URL (or JIRA_BASE_URL) must be set"
        )
    if not email or not api_token:
        raise ValueError(
            "JIRA_EMAIL and JIRA_API_TOKEN are required for Confluence access"
        )

    _client = httpx.Client(
        base_url=base_url.rstrip("/"),
        auth=(email, api_token),
        timeout=30.0,
        headers={"Accept": "application/json"},
    )
    return _client


def fetch_page_ancestors(page_id: str) -> list[dict[str, str]]:
    """Fetch the ancestor chain for a Confluence page (root → parent).

    Uses the REST API v1:
    ``GET /wiki/rest/api/content/{id}?expand=ancestors``

    Returns:
        List of dicts ``{"page_id": str, "title": str}`` ordered from
        the space root down to the immediate parent (does NOT include
        the page itself).
    """
    client = get_confluence_client()

    resp = client.get(
        f"/wiki/rest/api/content/{page_id}",
        params={"expand": "ancestors"},
    )
    resp.raise_for_status()
    data = resp.json()

    ancestors = []
    for anc in data.get("ancestors", []):
        ancestors.append({
            "page_id": str(anc["id"]),
            "title": anc.get("title", ""),
        })
    return ancestors


def build_page_path(page_id: str, page_title: str) -> str:
    """Build a breadcrumb path string for a page.

    Fetches ancestors and returns a ``" > "``-separated path including
    the page itself, e.g. ``"Knowledge Base > Troubleshooting > Login Issues"``.
    """
    try:
        ancestors = fetch_page_ancestors(page_id)
    except Exception:
        logger.warning("Could not fetch ancestors for page %s", page_id)
        return page_title

    titles = [a["title"] for a in ancestors if a["title"]]
    titles.append(page_title)
    return " > ".join(titles)


def fetch_page_content(page_id: str) -> dict[str, Any]:
    """Fetch a Confluence page's content and metadata.

    Uses the REST API v2: ``GET /wiki/api/v2/pages/{id}?body-format=storage``
    to get the storage-format HTML body.

    Returns:
        Dict with keys: ``page_id``, ``title``, ``space_key``, ``url``,
        ``version``, ``body_html``, ``body_text``.
    """
    client = get_confluence_client()

    resp = client.get(
        f"/wiki/api/v2/pages/{page_id}",
        params={"body-format": "storage"},
    )
    resp.raise_for_status()
    data = resp.json()

    title = data.get("title", "")
    space_key = (data.get("spaceId") or "")  # v2 gives spaceId
    version = data.get("version", {}).get("number")

    # Build canonical URL
    base = client.base_url
    web_link = data.get("_links", {}).get("webui", "")
    url = f"{base}/wiki{web_link}" if web_link else ""

    # Try to get space key from the space endpoint if we only got spaceId
    space_id = data.get("spaceId")
    if space_id and not space_key.isalpha():
        try:
            space_resp = client.get(f"/wiki/api/v2/spaces/{space_id}")
            if space_resp.status_code == 200:
                space_key = space_resp.json().get("key", space_key)
        except Exception:
            pass  # keep spaceId as fallback

    body_html = (
        data.get("body", {}).get("storage", {}).get("value", "")
    )
    body_text = html_to_plain_text(body_html)

    # Build breadcrumb path (ancestors → this page)
    path = build_page_path(page_id, title)

    return {
        "page_id": page_id,
        "title": title,
        "space_key": space_key,
        "url": url,
        "version": version,
        "body_html": body_html,
        "body_text": body_text,
        "path": path,
    }


# ---------------------------------------------------------------------------
# HTML to plain text conversion
# ---------------------------------------------------------------------------

class _ConfluenceHTMLParser(HTMLParser):
    """Convert Confluence storage-format XHTML to plain text.

    Preserves headings (as ``## Heading`` markers), list items,
    code blocks, and proper markdown tables.  Strips everything else.
    """

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._in_code = False
        self._ignore_depth = 0
        # Table buffering — collect rows/cells, emit as markdown table
        self._in_table = False
        self._table_rows: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_cell: list[str] = []
        self._has_header = False

    def _flush_table(self) -> None:
        """Emit buffered table rows as a markdown table."""
        if not self._table_rows:
            return
        # Determine column count from widest row
        col_count = max(len(row) for row in self._table_rows)
        # Pad short rows
        for row in self._table_rows:
            while len(row) < col_count:
                row.append("")

        lines: list[str] = []
        for i, row in enumerate(self._table_rows):
            line = "| " + " | ".join(cell for cell in row) + " |"
            lines.append(line)
            # Add separator after header row
            if i == 0:
                sep = "| " + " | ".join("---" for _ in row) + " |"
                lines.append(sep)

        self._parts.append("\n\n" + "\n".join(lines) + "\n")
        self._table_rows = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "table":
            self._in_table = True
            self._table_rows = []
            self._current_row = []
            self._current_cell = []
            self._has_header = False
        elif self._in_table:
            if tag == "tr":
                self._current_row = []
                self._current_cell = []
            elif tag in ("td", "th"):
                self._current_cell = []
                if tag == "th":
                    self._has_header = True
            elif tag == "br":
                self._current_cell.append(" ")
            elif tag == "p":
                # Inside a table cell, <p> is just a separator
                if self._current_cell and self._current_cell[-1].strip():
                    self._current_cell.append(" — ")
            # Ignore other tags inside table (they are structural)
            return

        if tag in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(tag[1])
            self._parts.append(f"\n\n{'#' * level} ")
        elif tag == "p":
            self._parts.append("\n\n")
        elif tag == "br":
            self._parts.append("\n")
        elif tag in ("li",):
            self._parts.append("\n- ")
        elif tag in ("ul", "ol"):
            self._parts.append("\n")
        elif tag in ("code", "pre"):
            self._in_code = True
            self._parts.append("\n```\n")
        elif tag == "ac:structured-macro":
            pass
        elif tag in ("ac:parameter",):
            self._ignore_depth += 1

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "table":
            self._flush_table()
            self._in_table = False
            return
        if self._in_table:
            if tag in ("td", "th"):
                cell_text = "".join(self._current_cell).strip()
                # Collapse internal whitespace
                cell_text = re.sub(r"\s+", " ", cell_text)
                self._current_row.append(cell_text)
                self._current_cell = []
            elif tag == "tr":
                if self._current_row:
                    self._table_rows.append(self._current_row)
                self._current_row = []
            return

        if tag in ("code", "pre"):
            self._in_code = False
            self._parts.append("\n```\n")
        elif tag in ("ac:parameter",):
            self._ignore_depth = max(0, self._ignore_depth - 1)

    def handle_data(self, data: str) -> None:
        if self._ignore_depth > 0:
            return
        if self._in_table:
            self._current_cell.append(data)
            return
        self._parts.append(data)

    def get_text(self) -> str:
        # Flush any unterminated table
        if self._in_table:
            self._flush_table()
        raw = "".join(self._parts)
        # Clean up excessive whitespace
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return unescape(raw).strip()


def html_to_plain_text(html: str) -> str:
    """Convert Confluence storage-format HTML to clean plain text.

    Preserves headings as ``## Heading`` markers (for section splitting),
    list items, code blocks, and table content.
    """
    if not html:
        return ""
    parser = _ConfluenceHTMLParser()
    parser.feed(html)
    return parser.get_text()


# ---------------------------------------------------------------------------
# Section extraction
# ---------------------------------------------------------------------------

# Primary: markdown-style headings emitted by the HTML parser
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)

# Secondary: bold-text pseudo-headings (common Confluence pattern where
# authors use **Bold Text** on its own line instead of a real heading).
# Matches a standalone bold line that is short enough to be a heading.
_BOLD_HEADING_RE = re.compile(
    r"^[ \t]*\*\*([^*\n]{3,80})\*\*[ \t]*$", re.MULTILINE,
)


def _find_section_breaks(plain_text: str) -> list[tuple[int, int, str]]:
    """Find all section-break positions in *plain_text*.

    Returns a sorted list of ``(start, end, heading_text)`` tuples where
    ``start..end`` spans the heading line itself.  Combines matches from
    the primary markdown heading regex and the secondary bold-text
    pseudo-heading pattern.
    """
    breaks: list[tuple[int, int, str]] = []

    for m in _HEADING_RE.finditer(plain_text):
        breaks.append((m.start(), m.end(), m.group(2).strip()))

    # Only apply bold-heading detection if no real headings were found,
    # to avoid over-splitting pages that already have proper structure.
    if not breaks:
        for m in _BOLD_HEADING_RE.finditer(plain_text):
            heading = m.group(1).strip()
            # Skip if the bold text looks like regular emphasis rather
            # than a heading (e.g. it's in the middle of a paragraph).
            before = plain_text[:m.start()].rstrip()
            if before and not before.endswith("\n"):
                continue
            breaks.append((m.start(), m.end(), heading))

    breaks.sort(key=lambda b: b[0])
    return breaks


def extract_sections(plain_text: str) -> list[dict[str, str]]:
    """Split plain text into sections based on heading markers.

    Detects both markdown-style headings (``## Heading``) and bold-text
    pseudo-headings (``**Heading**`` on their own line).  Falls back to a
    single "Introduction" section when neither is found.

    Returns:
        List of ``{"heading": "Section Title", "body": "section content..."}``.
        Text before the first heading gets ``heading="Introduction"``.
    """
    if not plain_text:
        return []

    breaks = _find_section_breaks(plain_text)

    if not breaks:
        # No headings — whole text is one section
        body = plain_text.strip()
        if body:
            return [{"heading": "Introduction", "body": body}]
        return []

    sections: list[dict[str, str]] = []

    # Text before first heading
    preamble = plain_text[: breaks[0][0]].strip()
    if preamble:
        sections.append({"heading": "Introduction", "body": preamble})

    for i, (start, end, heading) in enumerate(breaks):
        next_start = breaks[i + 1][0] if i + 1 < len(breaks) else len(plain_text)
        body = plain_text[end:next_start].strip()
        if heading or body:
            sections.append({"heading": heading, "body": body})

    return sections


def fetch_space_pages(
    space_key: str,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch all pages in a Confluence space.

    Uses the REST API v2 with pagination:
    ``GET /wiki/api/v2/spaces/{space_id}/pages``

    Args:
        space_key: Space key (e.g. ``"ENG"``).
        limit: Maximum number of pages to return. None = all pages.

    Returns:
        List of dicts with keys: ``page_id``, ``title``, ``url``.
    """
    client = get_confluence_client()
    base = client.base_url

    # Resolve space key → space id via v2 API
    resp = client.get(
        "/wiki/api/v2/spaces",
        params={"keys": space_key, "limit": 1},
    )
    resp.raise_for_status()
    spaces = resp.json().get("results", [])
    if not spaces:
        raise ValueError(f"Space '{space_key}' not found")
    space_id = spaces[0]["id"]

    # Paginate through all pages in the space
    pages: list[dict[str, Any]] = []
    cursor: str | None = None

    while True:
        params: dict[str, Any] = {"limit": 250}
        if cursor:
            params["cursor"] = cursor

        resp = client.get(f"/wiki/api/v2/spaces/{space_id}/pages", params=params)
        resp.raise_for_status()
        data = resp.json()

        for p in data.get("results", []):
            web_link = p.get("_links", {}).get("webui", "")
            pages.append({
                "page_id": p["id"],
                "title": p.get("title", ""),
                "url": f"{base}/wiki{web_link}" if web_link else "",
            })

            if limit and len(pages) >= limit:
                return pages

        # Check for next page
        next_link = data.get("_links", {}).get("next")
        if not next_link:
            break

        # Extract cursor from next link
        import re as _re
        m = _re.search(r"cursor=([^&]+)", next_link)
        cursor = m.group(1) if m else None
        if not cursor:
            break

    return pages


def fetch_descendant_pages(
    parent_page_id: str,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch all descendant pages under a parent page (recursively).

    Uses the REST API v1:
    ``GET /wiki/rest/api/content/{id}/descendant/page``

    Args:
        parent_page_id: Page ID of the parent (e.g. ``"2668790876"``).
        limit: Maximum number of pages to return. None = all descendants.

    Returns:
        List of dicts with keys: ``page_id``, ``title``, ``url``.
    """
    client = get_confluence_client()
    base = client.base_url

    pages: list[dict[str, Any]] = []
    start = 0
    page_size = 100

    while True:
        resp = client.get(
            f"/wiki/rest/api/content/{parent_page_id}/descendant/page",
            params={"limit": page_size, "start": start},
        )
        resp.raise_for_status()
        data = resp.json()

        results = data.get("results", [])
        if not results:
            break

        for p in results:
            web_link = p.get("_links", {}).get("webui", "")
            pages.append({
                "page_id": str(p["id"]),
                "title": p.get("title", ""),
                "url": f"{base}/wiki{web_link}" if web_link else "",
            })

            if limit and len(pages) >= limit:
                return pages

        # Check if there are more pages
        total_size = data.get("size", 0)
        if total_size < page_size:
            break
        start += page_size

    return pages


def extract_page_id_from_url(url: str) -> str | None:
    """Extract a Confluence page ID from a URL.

    Supports patterns like:
    - ``https://org.atlassian.net/wiki/spaces/SPACE/pages/12345/Page+Title``
    - ``https://org.atlassian.net/wiki/pages/viewpage.action?pageId=12345``
    """
    # /pages/<id>/ pattern
    m = re.search(r"/pages/(\d+)", url)
    if m:
        return m.group(1)

    # ?pageId=<id> pattern
    m = re.search(r"[?&]pageId=(\d+)", url)
    if m:
        return m.group(1)

    return None
