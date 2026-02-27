"""Prometheus metrics for kb.

All metric objects are defined here so they can be imported and incremented
from the relevant modules.  The ``/metrics`` endpoint in
:mod:`utils.health_server` serves them automatically.

Usage::

    from utils.metrics import SEARCH_TOTAL, SEARCH_LATENCY

    SEARCH_TOTAL.labels(source="slack").inc()
    with SEARCH_LATENCY.time():
        results = do_search()
"""

from __future__ import annotations

from prometheus_client import Counter, Histogram

# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
SEARCH_TOTAL = Counter(
    "kb_search_total",
    "Total number of RAG searches",
    ["source"],  # slack_bot, mcp
)

SEARCH_LATENCY = Histogram(
    "kb_search_latency_seconds",
    "Search latency in seconds",
    ["source"],
)

# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------
INGESTION_TOTAL = Counter(
    "kb_ingestion_total",
    "Total ingested items",
    ["source", "status"],  # source: slack/confluence, status: created/updated/unchanged/failed/duplicate
)

# ---------------------------------------------------------------------------
# LLM calls
# ---------------------------------------------------------------------------
LLM_CALLS_TOTAL = Counter(
    "kb_llm_calls_total",
    "Total LLM chat completion calls",
    ["stage", "success"],  # stage: extract_pair/rewrite/chat, success: true/false
)

LLM_LATENCY = Histogram(
    "kb_llm_latency_seconds",
    "LLM call latency in seconds",
    ["stage"],
)

# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------
EMBEDDING_CALLS_TOTAL = Counter(
    "kb_embedding_calls_total",
    "Total embedding API calls",
)

EMBEDDING_LATENCY = Histogram(
    "kb_embedding_latency_seconds",
    "Embedding call latency in seconds",
)

# ---------------------------------------------------------------------------
# Slack events
# ---------------------------------------------------------------------------
SLACK_EVENTS_TOTAL = Counter(
    "kb_slack_events_total",
    "Total Slack events received",
    ["type"],  # message, app_mention, interactive, etc.
)

AUTO_RESPOND_TOTAL = Counter(
    "kb_auto_respond_total",
    "Total auto-respond attempts",
    ["status"],  # replied, no_match, error, circuit_open
)

# ---------------------------------------------------------------------------
# Feedback
# ---------------------------------------------------------------------------
FEEDBACK_TOTAL = Counter(
    "kb_feedback_total",
    "Total feedback actions",
    ["feedback"],  # helpful, not_helpful
)

FEEDBACK_BOOST_APPLIED = Counter(
    "kb_feedback_boost_applied_total",
    "Times feedback boosting adjusted at least one result score",
)

FEEDBACK_BOOST_SKIPPED = Counter(
    "kb_feedback_boost_skipped_total",
    "Times feedback boosting was skipped (no data or error)",
)

# ---------------------------------------------------------------------------
# Knowledge gaps
# ---------------------------------------------------------------------------
GAPS_RECORDED_TOTAL = Counter(
    "kb_gaps_recorded_total",
    "Total knowledge gap events recorded (new + incremented)",
)

GAPS_RESOLVED_TOTAL = Counter(
    "kb_gaps_resolved_total",
    "Total gaps resolved",
    ["method"],  # auto, manual
)

# ---------------------------------------------------------------------------
# Broadcasts
# ---------------------------------------------------------------------------
BROADCAST_TOTAL = Counter(
    "kb_broadcast_total",
    "Total broadcasts created",
    ["scope"],  # tenant, global
)

BROADCAST_DELIVERIES_TOTAL = Counter(
    "kb_broadcast_deliveries_total",
    "Total broadcast delivery attempts",
    ["status"],  # sent, failed
)
