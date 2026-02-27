"""Confluence page ingestion pipeline.

Handles the full flow: fetch page content, convert HTML to text,
chunk into embedding-sized pieces, embed each chunk, and upsert to DB.
Content hash-based change detection (same pattern as the Slack pipeline).
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from typing import Any

from .client import get_embedding
from .db import SupabaseDB

ProgressCallback = Callable[[str], None]

logger = logging.getLogger("kb.confluence_pipeline")

# ---------------------------------------------------------------------------
# Chunking parameters (read from settings at call time)
# ---------------------------------------------------------------------------

def _get_chunk_params() -> tuple[int, int, int, int]:
    """Return (target_chunk_size, max_chunk_size, chunk_overlap, min_chunk_size) from settings."""
    from .settings import get_settings
    s = get_settings()
    return (
        s.confluence_target_chunk_size,
        s.confluence_max_chunk_size,
        s.confluence_chunk_overlap,
        s.confluence_min_chunk_size,
    )


# ---------------------------------------------------------------------------
# Content hashing
# ---------------------------------------------------------------------------

def compute_content_hash(text: str) -> str:
    """Compute a SHA-256 hash of the text for change detection."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_page(sections: list[dict[str, str]]) -> list[dict[str, str]]:
    """Split page sections into embedding-sized chunks.

    Strategy:
    1. Respect section boundaries (never merge different sections).
    2. If a section body fits within target_chunk_size → one chunk.
    3. If it exceeds target_chunk_size → split on paragraph boundaries
       with chunk_overlap character overlap.
    4. Each chunk carries the heading of its parent section.
    5. Post-process: merge chunks below min_chunk_size with neighbors.
    6. Post-process: derive descriptive labels for generic headings.

    Returns:
        List of ``{"heading": str, "text": str}``.
    """
    target_chunk_size, max_chunk_size, chunk_overlap, min_chunk_size = _get_chunk_params()
    chunks: list[dict[str, str]] = []

    for section in sections:
        heading = section.get("heading", "")
        body = section.get("body", "").strip()
        if not body:
            continue

        if len(body) <= target_chunk_size:
            chunks.append({"heading": heading, "text": body})
            continue

        # Split on paragraph boundaries (double newline)
        paragraphs = body.split("\n\n")
        current_parts: list[str] = []
        current_len = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Tables are split into one chunk per data row (each with
            # the header prepended) for precise search matching.
            # Context retrieval expands to sibling rows at query time.
            if _is_markdown_table(para) or _looks_like_table(para):
                # Flush any accumulated non-table text first
                if current_parts:
                    chunk_text = "\n\n".join(current_parts)
                    chunks.append({"heading": heading, "text": chunk_text})
                    current_parts = []
                    current_len = 0
                for row_chunk in _split_table_rows(para):
                    chunks.append({"heading": heading, "text": row_chunk})
                continue

            # If adding this paragraph would exceed target, flush current
            new_len = current_len + len(para) + (2 if current_parts else 0)
            if current_parts and new_len > target_chunk_size:
                chunk_text = "\n\n".join(current_parts)
                chunks.append({"heading": heading, "text": chunk_text})

                # Start new chunk with overlap from end of previous
                overlap_text = chunk_text[-chunk_overlap:] if len(chunk_text) > chunk_overlap else ""
                if overlap_text:
                    current_parts = [overlap_text, para]
                    current_len = len(overlap_text) + len(para) + 2
                else:
                    current_parts = [para]
                    current_len = len(para)
                continue

            # If a single paragraph exceeds max_chunk_size, split by sentences
            if len(para) > max_chunk_size and not current_parts:
                for sub_chunk in _split_long_text(para, target_chunk_size):
                    chunks.append({"heading": heading, "text": sub_chunk})
                continue

            current_parts.append(para)
            current_len = new_len

        # Flush remaining
        if current_parts:
            chunks.append({"heading": heading, "text": "\n\n".join(current_parts)})

    # Post-process: merge tiny chunks with neighbors
    chunks = _merge_small_chunks(chunks, min_chunk_size)

    # Post-process: derive descriptive labels for generic headings
    chunks = _enrich_chunk_headings(chunks)

    return chunks


_GENERIC_HEADINGS = {"Introduction", ""}


def _merge_small_chunks(
    chunks: list[dict[str, str]],
    min_size: int,
) -> list[dict[str, str]]:
    """Merge chunks smaller than *min_size* characters with a neighbor.

    Merges forward (into the next chunk) when possible, otherwise backward
    (into the previous chunk).  Only merges within the same heading group.
    """
    if not chunks or min_size <= 0:
        return chunks

    merged: list[dict[str, str]] = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        if len(chunk["text"]) < min_size:
            # Never merge table-row chunks — they are intentionally small
            # for precise per-row search matching
            if chunk["text"].lstrip().startswith("|"):
                merged.append(chunk)
                i += 1
                continue
            # Try to merge forward into next chunk with the same heading
            if i + 1 < len(chunks) and chunks[i + 1]["heading"] == chunk["heading"]:
                chunks[i + 1] = {
                    "heading": chunks[i + 1]["heading"],
                    "text": chunk["text"] + "\n\n" + chunks[i + 1]["text"],
                }
                i += 1
                continue
            # Try to merge backward into the previous merged chunk
            if merged and merged[-1]["heading"] == chunk["heading"]:
                merged[-1] = {
                    "heading": merged[-1]["heading"],
                    "text": merged[-1]["text"] + "\n\n" + chunk["text"],
                }
                i += 1
                continue
        merged.append(chunk)
        i += 1

    return merged


def _derive_chunk_label(heading: str, chunk_text: str) -> str:
    """Return a descriptive heading for a chunk.

    If the heading is already specific (not a generic fallback like
    "Introduction"), return it unchanged.  Otherwise, extract the first
    meaningful phrase from the chunk text and append it.
    """
    if heading not in _GENERIC_HEADINGS:
        return heading

    # Extract first sentence/phrase (up to ~60 chars on a word boundary)
    import re
    text = chunk_text.strip()
    # Remove leading markdown/noise
    text = re.sub(r"^[#\-*>\s]+", "", text)
    if not text:
        return heading or "Content"

    # Take first sentence (up to period, question mark, exclamation, or newline)
    m = re.match(r"(.+?)[.!?\n]", text)
    phrase = m.group(1).strip() if m else text
    # Truncate at ~60 chars on a word boundary
    if len(phrase) > 60:
        phrase = phrase[:60].rsplit(" ", 1)[0].rstrip(",;:")
    phrase = phrase.strip()
    if not phrase:
        return heading or "Content"

    if heading:
        return f"{heading} — {phrase}"
    return phrase


def _enrich_chunk_headings(chunks: list[dict[str, str]]) -> list[dict[str, str]]:
    """Enrich generic headings with content-derived labels.

    Only modifies chunks whose heading is in ``_GENERIC_HEADINGS`` and
    that share the same heading with at least one other chunk (i.e. when
    the generic heading is ambiguous).
    """
    from collections import Counter
    heading_counts = Counter(c["heading"] for c in chunks)

    result = []
    for chunk in chunks:
        heading = chunk["heading"]
        if heading in _GENERIC_HEADINGS and heading_counts[heading] > 1:
            new_heading = _derive_chunk_label(heading, chunk["text"])
            result.append({"heading": new_heading, "text": chunk["text"]})
        else:
            result.append(chunk)
    return result


# ---------------------------------------------------------------------------
# Table-aware splitting
# ---------------------------------------------------------------------------

# A paragraph is a markdown table if it contains a separator row like |---|---|
_TABLE_SEPARATOR_RE = __import__("re").compile(
    r"^\|[\s\-:|]+\|$", __import__("re").MULTILINE,
)


def _is_markdown_table(text: str) -> bool:
    """Return *True* if *text* looks like a markdown table."""
    return bool(_TABLE_SEPARATOR_RE.search(text))


def _looks_like_table(text: str) -> bool:
    """Return *True* if most lines in *text* look like table rows.

    This is a secondary heuristic for tables whose separator row was
    lost or malformed — catches pipe-delimited data even without
    ``|---|---|``.
    """
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if len(lines) < 2:
        return False
    pipe_lines = sum(1 for ln in lines if ln.strip().startswith("|"))
    return pipe_lines >= len(lines) * 0.6


def _split_table_rows(table_text: str) -> list[str]:
    """Split a markdown table into one chunk per data row.

    Each chunk contains the full header block (header row + separator)
    followed by a single data row, so every chunk is self-contained
    and independently searchable.

    If no separator row is found, the first row is used as a
    pseudo-header.
    """
    lines = table_text.split("\n")

    # Find the separator row (|---|---|) to identify header vs data
    sep_idx: int | None = None
    for i, line in enumerate(lines):
        if _TABLE_SEPARATOR_RE.match(line.strip()):
            sep_idx = i
            break

    if sep_idx is None:
        # No separator — use first row as pseudo-header, add separator
        if len(lines) < 2:
            return [table_text]
        first_row = lines[0]
        col_count = first_row.count("|") - 1 or 1
        sep = "| " + " | ".join("---" for _ in range(col_count)) + " |"
        header_block = first_row + "\n" + sep
        data_rows = [ln for ln in lines[1:] if ln.strip()]
    else:
        header_lines = lines[: sep_idx + 1]
        header_block = "\n".join(header_lines)
        data_rows = [ln for ln in lines[sep_idx + 1 :] if ln.strip()]

    if not data_rows:
        return [table_text]

    # One chunk per data row, each prefixed with the header block
    return [header_block + "\n" + row for row in data_rows]


def _split_long_text(text: str, target_chunk_size: int | None = None) -> list[str]:
    """Split a very long text block, preferring line then sentence boundaries.

    Strategy:
    1. Split on line boundaries (``\\n``) first — this preserves table rows
       and other line-oriented content.
    2. If any single line still exceeds *target_chunk_size*, fall back to
       sentence-boundary splitting for that line.
    """
    import re

    if target_chunk_size is None:
        target_chunk_size, _, _, _ = _get_chunk_params()

    lines = text.split("\n")

    parts: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1  # +1 for the joining \n

        # If a single line exceeds the target, split it by sentences
        if len(line) > target_chunk_size:
            # Flush accumulated lines first
            if current:
                parts.append("\n".join(current))
                current = []
                current_len = 0
            # Split the oversized line on sentence boundaries
            sentences = re.split(r"(?<=[.!?])\s+", line)
            sent_current: list[str] = []
            sent_len = 0
            for sentence in sentences:
                if sent_len + len(sentence) + 1 > target_chunk_size and sent_current:
                    parts.append(" ".join(sent_current))
                    sent_current = [sentence]
                    sent_len = len(sentence)
                else:
                    sent_current.append(sentence)
                    sent_len += len(sentence) + 1
            if sent_current:
                parts.append(" ".join(sent_current))
            continue

        if current and current_len + line_len > target_chunk_size:
            parts.append("\n".join(current))
            current = [line]
            current_len = len(line)
        else:
            current.append(line)
            current_len += line_len

    if current:
        parts.append("\n".join(current))

    return parts


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def _build_chunk_embedding_text(
    chunk_text: str,
    heading: str | None,
    page_title: str,
    path: str | None = None,
) -> str:
    """Build the text sent to the embedding model for a chunk."""
    text = f"Page: {page_title}"
    if path:
        text += f"\nPath: {path}"
    if heading:
        text += f"\nSection: {heading}"
    text += f"\n{chunk_text}"
    return text


def embed_chunk(
    chunk_text: str,
    heading: str | None,
    page_title: str,
    path: str | None = None,
) -> list[float]:
    """Embed a single chunk for vector search.

    Prepends page title, breadcrumb path, and section heading for
    richer context in the embedding.
    """
    text = _build_chunk_embedding_text(chunk_text, heading, page_title, path)
    return get_embedding(text=text)


def embed_chunks_batch(
    chunks: list[dict[str, str]],
    page_title: str,
    path: str | None = None,
) -> list[list[float]]:
    """Embed multiple chunks in batched API calls.

    Constructs the same embedding input as embed_chunk() for each
    chunk, then calls get_embeddings_batch() for efficiency.

    Returns:
        List of embedding vectors, one per chunk, in order.
    """
    from .client import get_embeddings_batch

    texts = [
        _build_chunk_embedding_text(
            chunk["text"], chunk.get("heading"), page_title, path,
        )
        for chunk in chunks
    ]
    return get_embeddings_batch(texts)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def process_page(
    db: SupabaseDB,
    page_id: str,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run the full ingestion pipeline for a single Confluence page.

    1. Fetch page content from Confluence API
    2. Compute content hash, compare with stored hash
    3. If unchanged and not force → skip
    4. If new or changed → convert HTML to text → chunk →
       for each chunk: embed → upsert
    5. Delete any old chunks beyond the new chunk count
    6. Update page record (content_hash, last_synced_at, version, status)

    Returns:
        Dict with ``status`` (``"created"`` | ``"updated"`` | ``"unchanged"``
        | ``"deleted"`` | ``"failed"``), ``page_id``, ``chunks_processed``, etc.
    """
    def _report(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    from .confluence import fetch_page_content, extract_sections

    # 1. Fetch page content
    _report(f"Fetching Confluence page {page_id}...")
    try:
        page_data = fetch_page_content(page_id)
    except Exception as exc:
        # Check if the page was deleted (HTTP 404)
        import httpx

        is_deleted = (
            isinstance(exc, httpx.HTTPStatusError)
            and exc.response.status_code == 404
        )
        if is_deleted:
            logger.warning("Page %s no longer exists in Confluence — deactivating", page_id)
            _report("Page deleted from Confluence — deactivating")
            _deactivate_deleted_page(db, page_id)
            return {"status": "deleted", "page_id": page_id}

        logger.error("Failed to fetch page %s: %s", page_id, exc)
        _report(f"Failed to fetch page: {exc}")
        _update_page_status(db, page_id, "failed", str(exc))
        return {"status": "failed", "page_id": page_id, "error": str(exc)}

    title = page_data["title"]
    body_text = page_data["body_text"]
    path = page_data.get("path", title)
    _report(f"Fetched: '{title}' ({len(body_text)} chars)")
    if path and path != title:
        _report(f"Path: {path}")

    # 2. Content hash check
    content_hash = compute_content_hash(body_text)

    existing_page = _lookup_page(db, page_id)
    if existing_page and existing_page.get("content_hash") == content_hash and not force:
        _report("Content unchanged, skipping")
        # Still update last_synced_at
        db.update(
            "kb_confluence_pages",
            {"last_synced_at": "now()"},
            filters={"page_id": page_id},
        )
        return {
            "status": "unchanged",
            "page_id": page_id,
            "title": title,
        }

    is_new = existing_page is None
    if is_new:
        _report("New page, processing...")
    elif force:
        _report("Force re-processing...")
    else:
        _report("Content changed, re-processing...")

    # 3. Chunk the page
    _report("Extracting sections and chunking...")
    sections = extract_sections(body_text)
    chunks = chunk_page(sections)
    chunk_sizes = [len(c["text"]) for c in chunks]
    _report(f"Created {len(chunks)} chunk(s), sizes={chunk_sizes}")
    logger.info("Page %s: %d chunks, sizes=%s", page_id, len(chunks), chunk_sizes)

    if not chunks:
        _report("No content to process")
        _upsert_page_record(db, page_id, page_data, content_hash, "processed")
        # Delete any existing chunks
        _delete_existing_chunks(db, page_id)
        return {
            "status": "updated" if not is_new else "created",
            "page_id": page_id,
            "title": title,
            "chunks_processed": 0,
        }

    # 4. Delete existing chunks (clean slate)
    if not is_new:
        _delete_existing_chunks(db, page_id)

    # 5. Batch embed all chunks (with per-chunk fallback)
    _report(f"Batch embedding {len(chunks)} chunk(s)...")
    batch_embeddings: list[list[float]] | None = None
    try:
        batch_embeddings = embed_chunks_batch(chunks, title, path)
        _report(f"Batch embedding complete ({len(batch_embeddings)} vectors)")
    except Exception as exc:
        logger.warning("Batch embedding failed for page %s, falling back to per-chunk: %s", page_id, exc)
        _report(f"Batch embedding failed ({exc}), falling back to per-chunk...")

    # 6. Insert each chunk with its embedding
    chunks_ok = 0
    chunks_failed = 0

    for idx, chunk in enumerate(chunks):
        heading = chunk["heading"]
        text = chunk["text"]

        try:
            if batch_embeddings is not None:
                embedding = batch_embeddings[idx]
            else:
                _report(f"  Embedding chunk {idx + 1}/{len(chunks)}: {heading or 'untitled'}...")
                embedding = embed_chunk(text, heading, title, path)

            embedding_str = str(embedding)

            db.insert("kb_confluence_chunks", {
                "page_id": page_id,
                "chunk_index": idx,
                "title": title,
                "heading": heading or None,
                "chunk_text": text,
                "embedding": embedding_str,
                "status": "processed",
            })
            chunks_ok += 1

        except Exception as exc:
            logger.warning(
                "Failed to embed/store chunk %d of page %s: %s",
                idx, page_id, exc,
            )
            _report(f"  Chunk {idx + 1} failed: {exc}")
            # Insert chunk without embedding so we can retry later
            try:
                db.insert("kb_confluence_chunks", {
                    "page_id": page_id,
                    "chunk_index": idx,
                    "title": title,
                    "heading": heading or None,
                    "chunk_text": text,
                    "status": "failed",
                    "error_message": str(exc),
                })
            except Exception:
                pass
            chunks_failed += 1

    # 6. Update page record
    final_status = "processed" if chunks_failed == 0 else "failed"
    _upsert_page_record(db, page_id, page_data, content_hash, final_status)

    status = "created" if is_new else "updated"
    _report(
        f"Done — {status}: {chunks_ok} chunks embedded, "
        f"{chunks_failed} failed"
    )

    try:
        from .metrics import INGESTION_TOTAL
        INGESTION_TOTAL.labels(source="confluence", status=status).inc()
    except Exception:
        pass

    # Check if new content resolves any knowledge gaps (use first chunk embedding)
    if batch_embeddings and status in ("created", "updated"):
        from .pipeline import _check_gap_resolution
        _check_gap_resolution(db, batch_embeddings[0])

    return {
        "status": status,
        "page_id": page_id,
        "title": title,
        "chunks_processed": chunks_ok,
        "chunks_failed": chunks_failed,
    }


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

def _lookup_page(db: SupabaseDB, page_id: str) -> dict[str, Any] | None:
    """Look up an existing page record."""
    rows = db.select(
        "kb_confluence_pages",
        filters={"page_id": page_id},
        limit=1,
    )
    return rows[0] if rows else None


def _delete_existing_chunks(db: SupabaseDB, page_id: str) -> None:
    """Delete all chunks for a page (clean slate before re-ingestion)."""
    try:
        db.delete("kb_confluence_chunks", filters={"page_id": page_id})
    except Exception as exc:
        logger.warning("Failed to delete old chunks for %s: %s", page_id, exc)


def _upsert_page_record(
    db: SupabaseDB,
    page_id: str,
    page_data: dict[str, Any],
    content_hash: str,
    status: str,
) -> None:
    """Create or update the page tracking record.

    Uses DB-level upsert on ``(tenant_id, page_id)`` to prevent
    duplicate rows from race conditions.
    """
    data: dict[str, Any] = {
        "page_id": page_id,
        "title": page_data["title"],
        "space_key": page_data.get("space_key"),
        "url": page_data.get("url"),
        "path": page_data.get("path"),
        "content_hash": content_hash,
        "last_synced_at": "now()",
        "last_version": page_data.get("version"),
        "status": status,
        "error_message": None if status != "failed" else "Some chunks failed embedding",
    }

    db.upsert(
        "kb_confluence_pages",
        data,
        on_conflict="tenant_id,page_id",
    )


def _deactivate_deleted_page(db: SupabaseDB, page_id: str) -> None:
    """Deactivate a page that no longer exists in Confluence."""
    existing = _lookup_page(db, page_id)
    if existing:
        db.update(
            "kb_confluence_pages",
            {
                "is_active": False,
                "status": "deleted",
                "error_message": "Page no longer exists in Confluence",
            },
            filters={"page_id": page_id},
        )


def _update_page_status(
    db: SupabaseDB,
    page_id: str,
    status: str,
    error_message: str | None = None,
) -> None:
    """Update just the status and error_message on an existing page record."""
    existing = _lookup_page(db, page_id)
    if existing:
        db.update(
            "kb_confluence_pages",
            {"status": status, "error_message": error_message},
            filters={"page_id": page_id},
        )


# ---------------------------------------------------------------------------
# Confluence page tree
# ---------------------------------------------------------------------------

def render_ascii_tree(paths: list[str]) -> str:
    """Build an ASCII folder tree from a list of ``" > "``-separated paths.

    Example input::

        ["Knowledge Base > Troubleshooting > Login Issues",
         "Knowledge Base > Troubleshooting > Payment Errors",
         "Knowledge Base > FAQ"]

    Example output::

        Knowledge Base
        ├── Troubleshooting
        │   ├── Login Issues
        │   └── Payment Errors
        └── FAQ
    """
    if not paths:
        return ""

    # Build a nested dict tree
    tree: dict[str, Any] = {}
    for path in sorted(paths):
        parts = [p.strip() for p in path.split(" > ") if p.strip()]
        node = tree
        for part in parts:
            node = node.setdefault(part, {})

    # Render recursively
    lines: list[str] = []

    def _render(subtree: dict[str, Any], prefix: str) -> None:
        items = list(subtree.items())
        for i, (name, children) in enumerate(items):
            is_last = i == len(items) - 1
            connector = "└── " if is_last else "├── "
            lines.append(f"{prefix}{connector}{name}")
            extension = "    " if is_last else "│   "
            _render(children, prefix + extension)

    # Top-level roots (usually just one, e.g. a space root)
    roots = list(tree.items())
    for i, (name, children) in enumerate(roots):
        lines.append(name)
        _render(children, "")

    return "\n".join(lines)


def render_pages_tree(pages: list[dict[str, Any]]) -> str:
    """Build an annotated ASCII tree from tracked Confluence pages.

    Each page is annotated with its status (emoji + active/inactive + status).
    Intermediate ancestor nodes appear as plain branch labels.

    Args:
        pages: List of page dicts with keys ``path``, ``title``,
               ``is_active``, ``status``, ``page_id``, and optionally ``url``.

    Returns:
        Rendered tree string ready for Slack display.
    """
    if not pages:
        return ""

    # Build annotation lookup: full path → status string
    annotations: dict[str, str] = {}
    paths: list[str] = []
    for p in pages:
        path = p.get("path") or p.get("title") or p["page_id"]
        paths.append(path)
        status = p.get("status", "?")
        if not p.get("is_active"):
            emoji = "\u26d4"  # ⛔ inactive
        elif status == "processed":
            emoji = "\u2705"  # ✅ processed
        elif status == "failed":
            emoji = "\u274c"  # ❌ failed
        else:
            emoji = "\u23f3"  # ⏳ pending
        active = "active" if p.get("is_active") else "inactive"
        link = f" <{p['url']}|link>" if p.get("url") else ""
        annotations[path] = f"{emoji} ({active}, {status}){link}"

    # Build nested dict tree from paths
    tree: dict[str, Any] = {}
    for path in sorted(paths):
        parts = [seg.strip() for seg in path.split(" > ") if seg.strip()]
        node = tree
        for part in parts:
            node = node.setdefault(part, {})

    # Render recursively
    lines: list[str] = []

    def _render(subtree: dict[str, Any], prefix: str, path_so_far: str) -> None:
        items = list(subtree.items())
        for i, (name, children) in enumerate(items):
            is_last = i == len(items) - 1
            connector = "└── " if is_last else "├── "
            full_path = f"{path_so_far} > {name}" if path_so_far else name
            annotation = annotations.get(full_path, "")
            label = f"{name} {annotation}".rstrip() if annotation else name
            lines.append(f"{prefix}{connector}{label}")
            extension = "    " if is_last else "│   "
            _render(children, prefix + extension, full_path)

    roots = list(tree.items())
    for name, children in roots:
        annotation = annotations.get(name, "")
        label = f"{name} {annotation}".rstrip() if annotation else name
        lines.append(label)
        _render(children, "", name)

    return "\n".join(lines)


def rebuild_confluence_tree(db: SupabaseDB) -> str:
    """Rebuild the Confluence page tree from stored paths and save to metadata.

    Reads all active pages, renders an ASCII tree, and stores it in
    ``kb_metadata`` under the key ``confluence_tree``.

    Returns the rendered tree string.
    """
    pages = db.select(
        "kb_confluence_pages",
        columns="path,title",
        filters={"is_active": True},
    )

    paths = [p["path"] for p in pages if p.get("path")]
    # Fall back to just the title if no path
    paths += [p["title"] for p in pages if not p.get("path") and p.get("title")]

    tree_text = render_ascii_tree(paths)

    if tree_text:
        _save_metadata(db, "confluence_tree", tree_text)
        logger.info("Confluence tree updated (%d pages)", len(paths))
    else:
        _save_metadata(db, "confluence_tree", "")
        logger.info("Confluence tree cleared (no active pages)")

    return tree_text


def get_confluence_tree(db: SupabaseDB) -> str:
    """Fetch the cached Confluence page tree from metadata."""
    rows = db.select(
        "kb_metadata",
        columns="value",
        filters={"key": "confluence_tree"},
        limit=1,
    )
    return rows[0]["value"] if rows else ""


def _save_metadata(db: SupabaseDB, key: str, value: str) -> None:
    """Upsert a key-value pair in kb_metadata."""
    existing = db.select("kb_metadata", filters={"key": key}, limit=1)
    if existing:
        db.update("kb_metadata", {"value": value, "updated_at": "now()"}, filters={"key": key})
    else:
        db.insert("kb_metadata", {"key": key, "value": value})
