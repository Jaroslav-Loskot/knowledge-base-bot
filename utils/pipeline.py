"""Slack thread ingestion pipeline.

Handles the full flow: content hashing for change detection, LLM extraction
of problem/resolution pairs, embedding, and DB upsert.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from typing import Any

from .client import chat_completion_with_usage, get_embedding, get_embeddings_batch, LLMResult
from .db import SupabaseDB
from .llm_utils import extract_json

# Type alias for the progress callback: (message: str) -> None
ProgressCallback = Callable[[str], None]

logger = logging.getLogger("kb.pipeline")

# ---------------------------------------------------------------------------
# Content hashing for change detection
# ---------------------------------------------------------------------------

def compute_content_hash(text: str) -> str:
    """Compute a SHA-256 hash of the text for change detection."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# LLM extraction
# ---------------------------------------------------------------------------

_EXTRACT_SYSTEM_PROMPT = """\
You are analysing a Slack support thread. Extract the core problem, \
its resolution (if any), and topic tags from the conversation.

Return a JSON object with exactly three keys:
- "problem": A clear, concise description of the problem or question raised.
- "resolution": The solution, answer, or outcome. If the thread has no \
resolution yet, set this to null.
- "tags": A list of 1-5 short, lowercase topic tags that categorise the \
thread (e.g. ["auth", "timeout", "deployment", "database"]). Use existing \
well-known terms where possible.

Rules:
1. Be concise but preserve technical details (error messages, versions, \
config values).
2. Write in third person past tense.
3. Return ONLY valid JSON. No markdown fences, no commentary.\
"""


def extract_problem_resolution(
    thread_text: str,
) -> tuple[dict[str, str | None], list[str], LLMResult]:
    """Call the LLM to extract a problem/resolution pair and tags from a thread.

    Returns:
        Tuple of (pair dict, tags list, LLMResult with token usage).
    """
    llm_result = chat_completion_with_usage(
        user_prompt=thread_text,
        system_prompt=_EXTRACT_SYSTEM_PROMPT,
        temperature=0.1,
        max_tokens=1024,
    )
    parsed = extract_json(llm_result.content)
    pair = {
        "problem": parsed.get("problem") or "",
        "resolution": parsed.get("resolution"),
    }
    tags = parsed.get("tags") or []
    if isinstance(tags, list):
        tags = [str(t).lower().strip() for t in tags if t]
    else:
        tags = []
    return pair, tags, llm_result


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def _build_pair_text(pair: dict[str, str | None]) -> str:
    """Build the embedding input text for a problem/resolution pair."""
    text = f"Problem: {pair['problem']}"
    if pair.get("resolution"):
        text += f"\nResolution: {pair['resolution']}"
    return text


def embed_pair(pair: dict[str, str | None]) -> list[float]:
    """Embed a problem/resolution pair for vector search.

    Concatenates problem and resolution into a single text for embedding.
    """
    return get_embedding(text=_build_pair_text(pair))


def embed_pairs_batch(pairs: list[dict[str, str | None]]) -> list[list[float]]:
    """Batch-embed multiple problem/resolution pairs in one API call.

    Returns a list of embedding vectors in the same order as the input pairs.
    """
    texts = [_build_pair_text(p) for p in pairs]
    return get_embeddings_batch(texts)


# ---------------------------------------------------------------------------
# DB lookup
# ---------------------------------------------------------------------------

def lookup_existing_thread(db: SupabaseDB, thread_ts: str) -> dict[str, Any] | None:
    """Look up an existing thread by its Slack timestamp.

    Returns the row dict if found, None otherwise.
    """
    rows = db.select(
        "kb_threads",
        filters={"thread_ts": thread_ts},
        limit=1,
    )
    return rows[0] if rows else None


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def process_thread(
    db: SupabaseDB,
    thread_ts: str,
    channel_id: str,
    raw_text: str,
    source_link: str | None,
    message_count: int,
    on_progress: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run the full ingestion pipeline for a single thread.

    1. Compute content hash
    2. Check DB for existing row by thread_ts
    3. If hash matches -> skip ("unchanged")
    4. If new or hash changed -> LLM extract pair -> embed -> upsert

    Args:
        on_progress: Optional callback invoked at each pipeline step
            with a human-readable status message.

    Returns:
        dict with "status" ("created" | "updated" | "unchanged" | "failed"),
        "thread_ts", "thread_id", and extracted data.
    """
    def _report(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    _report("Computing content hash...")
    content_hash = compute_content_hash(raw_text)

    # Check for existing record
    _report("Checking DB for existing record...")
    existing = lookup_existing_thread(db, thread_ts)

    if existing and existing.get("content_hash") == content_hash:
        if existing.get("status") == "processed":
            _report("Content unchanged, skipping")
            return {
                "status": "unchanged",
                "thread_ts": thread_ts,
                "thread_id": existing["id"],
                "pair": existing.get("pair"),
            }
        _report("Content unchanged but previous run failed, re-processing...")
    elif existing:
        _report("Content changed since last ingestion, re-processing...")
    else:
        _report("New thread, processing...")

    # Extract problem/resolution + tags via LLM
    _report("Extracting problem/resolution via LLM...")
    try:
        pair, tags, llm_result = extract_problem_resolution(raw_text)
    except Exception as exc:
        logger.error("LLM extraction failed for %s: %s", thread_ts, exc)
        _report(f"LLM extraction failed: {exc}")
        _log_llm_run(db, None if not existing else existing["id"],
                     "extract_pair", raw_text, str(exc), success=False)
        error_data = {
            "status": "failed" if not existing else existing.get("status", "failed"),
            "error_message": str(exc),
            "content_hash": content_hash,
            "raw_text": raw_text,
        }
        if existing:
            db.update("kb_threads", error_data, filters={"id": existing["id"]})
        else:
            error_data.update({
                "channel_id": channel_id,
                "thread_ts": thread_ts,
                "source_link": source_link,
                "message_count": message_count,
            })
            db.insert("kb_threads", error_data)
        return {
            "status": "failed",
            "thread_ts": thread_ts,
            "thread_id": existing["id"] if existing else None,
            "error": str(exc),
        }

    problem_preview = (pair.get("problem") or "")[:80]
    _report(f"Extracted: problem='{problem_preview}...'")

    _log_llm_run(db, existing["id"] if existing else None,
                 "extract_pair", raw_text[:500],
                 json.dumps(pair)[:500],
                 success=True,
                 prompt_tokens=llm_result.prompt_tokens,
                 completion_tokens=llm_result.completion_tokens,
                 total_tokens=llm_result.total_tokens)

    # Embed the pair
    _report("Embedding problem/resolution pair...")
    try:
        embedding = embed_pair(pair)
        embedding_str = str(embedding)
        _report("Embedding complete")
    except Exception as exc:
        logger.error("Embedding failed for %s: %s", thread_ts, exc)
        _report(f"Embedding failed: {exc}")
        _log_llm_run(db, existing["id"] if existing else None,
                     "embed", json.dumps(pair)[:500], str(exc), success=False)
        embedding_str = None

    # Duplicate detection (new threads only, with valid embedding)
    duplicate_of = None
    if not existing and embedding_str:
        _report("Checking for near-duplicates...")
        try:
            from .settings import get_settings
            _dup_threshold = get_settings().duplicate_similarity_threshold
            dup_results = db.call_rpc("kb_search_threads", {
                "query_embedding": embedding_str,
                "match_count": 1,
                "similarity_threshold": _dup_threshold,
            })
            if dup_results:
                dup = dup_results[0]
                dup_sim = round(dup.get("similarity", 0), 4)
                duplicate_of = dup["id"]
                _report(
                    f"Near-duplicate found (similarity={dup_sim}): "
                    f"{dup.get('thread_ts', 'unknown')}"
                )
        except Exception as exc:
            logger.warning("Duplicate check failed for %s: %s", thread_ts, exc)

    # Upsert into DB
    _report("Saving to database...")
    if duplicate_of:
        final_status = "duplicate"
    elif embedding_str:
        final_status = "processed"
    else:
        final_status = "failed"

    row_data: dict[str, Any] = {
        "channel_id": channel_id,
        "thread_ts": thread_ts,
        "source_link": source_link,
        "raw_text": raw_text,
        "content_hash": content_hash,
        "pair": json.dumps(pair),
        "tags": tags if tags else None,
        "message_count": message_count,
        "status": final_status,
        "error_message": None if embedding_str else "Embedding failed",
        "duplicate_of": duplicate_of,
    }
    if embedding_str:
        row_data["embedding"] = embedding_str

    if existing:
        db.update("kb_threads", row_data, filters={"id": existing["id"]})
        status = "updated"
        thread_id = existing["id"]
    else:
        result = db.insert("kb_threads", row_data)
        status = "duplicate" if duplicate_of else "created"
        thread_id = result[0]["id"] if result else None

    _report(f"Done — {status}")

    try:
        from .metrics import INGESTION_TOTAL
        INGESTION_TOTAL.labels(source="slack", status=status).inc()
    except Exception:
        pass

    # Check if new content resolves any knowledge gaps
    if embedding_str and status in ("created", "updated"):
        _check_gap_resolution(db, embedding)

    return {
        "status": status,
        "thread_ts": thread_ts,
        "thread_id": thread_id,
        "pair": pair,
        "tags": tags,
        "duplicate_of": duplicate_of,
    }


# ---------------------------------------------------------------------------
# Batch pipeline — two-phase: LLM extract all, then batch embed
# ---------------------------------------------------------------------------

# Per-thread state carried between phases
from dataclasses import dataclass, field


@dataclass
class _ThreadState:
    """Internal state for a thread being processed in a batch."""
    thread_ts: str
    channel_id: str
    raw_text: str
    source_link: str | None
    message_count: int
    content_hash: str = ""
    existing: dict[str, Any] | None = None
    pair: dict[str, str | None] | None = None
    tags: list[str] = field(default_factory=list)
    llm_result: LLMResult | None = None
    embedding: list[float] | None = None
    status: str = "pending"
    error: str | None = None
    result: dict[str, Any] | None = None


def process_threads_batch(
    db: SupabaseDB,
    threads: list[dict[str, Any]],
    on_progress: ProgressCallback | None = None,
) -> list[dict[str, Any]]:
    """Process multiple Slack threads with batch embedding.

    Each item in *threads* must have keys: ``thread_ts``, ``channel_id``,
    ``raw_text``, ``source_link``, ``message_count``.

    The pipeline runs in three phases:
      1. Hash check + LLM extraction (per-thread, sequential)
      2. Batch embedding (single API call for all extracted pairs)
      3. Duplicate detection + DB upsert (per-thread)

    Falls back to per-thread embedding on batch failure.

    Returns a list of result dicts (same format as ``process_thread``).
    """
    def _report(msg: str) -> None:
        if on_progress:
            on_progress(msg)

    if not threads:
        return []

    # --- Phase 1: hash check + LLM extraction ---
    states: list[_ThreadState] = []
    for t in threads:
        states.append(_ThreadState(
            thread_ts=t["thread_ts"],
            channel_id=t["channel_id"],
            raw_text=t["raw_text"],
            source_link=t.get("source_link"),
            message_count=t.get("message_count", 1),
        ))

    needs_embedding: list[_ThreadState] = []
    total = len(states)

    for idx, st in enumerate(states, 1):
        st.content_hash = compute_content_hash(st.raw_text)
        st.existing = lookup_existing_thread(db, st.thread_ts)

        # Skip unchanged
        if (st.existing
                and st.existing.get("content_hash") == st.content_hash
                and st.existing.get("status") == "processed"):
            st.status = "unchanged"
            st.result = {
                "status": "unchanged",
                "thread_ts": st.thread_ts,
                "thread_id": st.existing["id"],
                "pair": st.existing.get("pair"),
            }
            _report(f"Thread {idx}/{total}: unchanged (skipped)")
            continue

        # LLM extraction
        _report(f"Thread {idx}/{total}: extracting problem/resolution...")
        try:
            pair, tags, llm_result = extract_problem_resolution(st.raw_text)
            st.pair = pair
            st.tags = tags
            st.llm_result = llm_result
            _log_llm_run(
                db, st.existing["id"] if st.existing else None,
                "extract_pair", st.raw_text[:500],
                json.dumps(pair)[:500], success=True,
                prompt_tokens=llm_result.prompt_tokens,
                completion_tokens=llm_result.completion_tokens,
                total_tokens=llm_result.total_tokens,
            )
            needs_embedding.append(st)
        except Exception as exc:
            logger.error("LLM extraction failed for %s: %s", st.thread_ts, exc)
            _log_llm_run(
                db, st.existing["id"] if st.existing else None,
                "extract_pair", st.raw_text[:500], str(exc), success=False,
            )
            st.status = "failed"
            st.error = str(exc)
            error_data: dict[str, Any] = {
                "status": "failed",
                "error_message": str(exc),
                "content_hash": st.content_hash,
                "raw_text": st.raw_text,
            }
            if st.existing:
                db.update("kb_threads", error_data, filters={"id": st.existing["id"]})
            else:
                error_data.update({
                    "channel_id": st.channel_id,
                    "thread_ts": st.thread_ts,
                    "source_link": st.source_link,
                    "message_count": st.message_count,
                })
                db.insert("kb_threads", error_data)
            st.result = {
                "status": "failed",
                "thread_ts": st.thread_ts,
                "thread_id": st.existing["id"] if st.existing else None,
                "error": str(exc),
            }

    if not needs_embedding:
        _report(f"No threads need embedding (all unchanged or failed)")
        return [st.result for st in states if st.result is not None]

    # --- Phase 2: batch embedding ---
    _report(f"Batch embedding {len(needs_embedding)} pair(s)...")
    pairs_to_embed = [st.pair for st in needs_embedding]

    try:
        embeddings = embed_pairs_batch(pairs_to_embed)
        for st, emb in zip(needs_embedding, embeddings):
            st.embedding = emb
        _report(f"Batch embedding complete ({len(embeddings)} vectors)")
    except Exception as exc:
        logger.warning("Batch embedding failed, falling back to per-thread: %s", exc)
        _report(f"Batch embedding failed, falling back to per-thread...")
        for st in needs_embedding:
            try:
                st.embedding = embed_pair(st.pair)
            except Exception as e2:
                logger.error("Per-thread embedding failed for %s: %s", st.thread_ts, e2)
                st.error = f"Embedding failed: {e2}"

    # --- Phase 3: duplicate detection + DB upsert ---
    from .settings import get_settings
    _dup_threshold = get_settings().duplicate_similarity_threshold

    for st in needs_embedding:
        embedding_str = str(st.embedding) if st.embedding else None

        # Duplicate detection (new threads only)
        duplicate_of = None
        if not st.existing and embedding_str:
            try:
                dup_results = db.call_rpc("kb_search_threads", {
                    "query_embedding": embedding_str,
                    "match_count": 1,
                    "similarity_threshold": _dup_threshold,
                })
                if dup_results:
                    duplicate_of = dup_results[0]["id"]
            except Exception as exc:
                logger.warning("Duplicate check failed for %s: %s", st.thread_ts, exc)

        # Determine final status
        if duplicate_of:
            final_status = "duplicate"
        elif embedding_str:
            final_status = "processed"
        else:
            final_status = "failed"

        row_data: dict[str, Any] = {
            "channel_id": st.channel_id,
            "thread_ts": st.thread_ts,
            "source_link": st.source_link,
            "raw_text": st.raw_text,
            "content_hash": st.content_hash,
            "pair": json.dumps(st.pair),
            "tags": st.tags if st.tags else None,
            "message_count": st.message_count,
            "status": final_status,
            "error_message": st.error if not embedding_str else None,
            "duplicate_of": duplicate_of,
        }
        if embedding_str:
            row_data["embedding"] = embedding_str

        if st.existing:
            db.update("kb_threads", row_data, filters={"id": st.existing["id"]})
            status = "updated"
            thread_id = st.existing["id"]
        else:
            result = db.insert("kb_threads", row_data)
            status = "duplicate" if duplicate_of else "created"
            thread_id = result[0]["id"] if result else None

        try:
            from .metrics import INGESTION_TOTAL
            INGESTION_TOTAL.labels(source="slack", status=status).inc()
        except Exception:
            pass

        st.result = {
            "status": status,
            "thread_ts": st.thread_ts,
            "thread_id": thread_id,
            "pair": st.pair,
            "tags": st.tags,
            "duplicate_of": duplicate_of,
        }

    _report(
        f"Batch complete: "
        f"{sum(1 for s in states if s.result and s.result['status'] == 'created')} created, "
        f"{sum(1 for s in states if s.result and s.result['status'] == 'updated')} updated, "
        f"{sum(1 for s in states if s.result and s.result['status'] == 'unchanged')} unchanged, "
        f"{sum(1 for s in states if s.result and s.result['status'] == 'failed')} failed"
    )

    return [st.result for st in states if st.result is not None]


def _log_llm_run(
    db: SupabaseDB,
    thread_id: str | None,
    stage: str,
    input_preview: str,
    output_preview: str,
    success: bool,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
) -> None:
    """Log an LLM call to kb_llm_runs."""
    try:
        from .settings import get_settings
        model = get_settings().litellm_model
        db.insert("kb_llm_runs", {
            "thread_id": thread_id,
            "stage": stage,
            "model": model,
            "input_preview": input_preview[:500],
            "output_preview": output_preview[:500],
            "success": success,
            "error_message": output_preview[:500] if not success else None,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        })
    except Exception as exc:
        logger.warning("Failed to log LLM run: %s", exc)


def _check_gap_resolution(db: SupabaseDB, embedding: list[float]) -> None:
    """Check if newly ingested content resolves any open knowledge gaps."""
    from .settings import get_settings

    s = get_settings()
    if not s.gap_detection_enabled:
        return

    try:
        similar_gaps = db.call_rpc("kb_find_similar_gap", {
            "query_embedding": str(embedding),
            "similarity_threshold": s.gap_auto_resolve_threshold,
        })
        if similar_gaps:
            from datetime import datetime, timezone

            gap = similar_gaps[0]
            db.update("kb_gaps", data={
                "status": "resolved",
                "resolved_at": datetime.now(timezone.utc).isoformat(),
                "resolved_by": "auto",
            }, filters={"id": gap["id"]})
            logger.info(
                "Auto-resolved gap '%s' (hit_count=%d)",
                gap["query_text"][:60], gap["hit_count"],
            )
            try:
                from .metrics import GAPS_RESOLVED_TOTAL
                GAPS_RESOLVED_TOTAL.labels(method="auto").inc()
            except Exception:
                pass
    except Exception as exc:
        logger.debug("Gap auto-resolve check failed: %s", exc)
