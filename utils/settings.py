"""Typed, validated application settings via pydantic-settings.

Replaces scattered ``os.getenv()`` calls with a centralized config
object.  All environment variables are documented, typed, and validated
at startup.

Usage::

    from pile_of_information.settings import get_settings

    settings = get_settings()
    print(settings.litellm_url)
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # ignore env vars we don't declare
    )

    # -- Multi-tenancy ---------------------------------------------------
    tenant_id: str = "default"
    """Unique identifier for this bot instance (e.g. 'customer-support', 'hr').
    Used to isolate data when multiple bots share the same database."""

    # -- LiteLLM / LLM --------------------------------------------------
    litellm_url: str | None = None
    """LiteLLM proxy base URL (e.g. ``http://localhost:4000/v1``)."""

    litellm_api_key: str = "dummy-key"
    """API key for the LiteLLM proxy.  Some proxies don't require one."""

    litellm_model: str | None = None
    """Default chat model name (e.g. ``gpt-4o``, ``anthropic.claude-sonnet``)."""

    litellm_embedding_model: str | None = None
    """Default embedding model name (e.g. ``text-embedding-3-small``)."""

    litellm_embedding_model_dimensions: int | None = None
    """Optional fixed vector dimensionality for the embedding model."""

    # -- Compressor ------------------------------------------------------
    litellm_compressor_token_limit: int | None = None
    """Max context tokens before history compression kicks in."""

    litellm_compressor_model: str | None = None
    """Model for conversation summarisation (defaults to litellm_model)."""

    # -- Supabase / Postgres ---------------------------------------------
    supabase_url: str | None = None
    """Supabase project URL."""

    supabase_service_key: str | None = None
    """Supabase service-role key."""

    # -- MCP server transport --------------------------------------------
    mcp_server_url: str | None = None
    """Remote PoI DB MCP server URL. If unset, loads in-process."""

    mcp_transport: str = "streamable-http"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 3333
    mcp_path: str = "/mcp"

    # -- Jira (optional) -------------------------------------------------
    jira_base_url: str | None = None
    """Jira Cloud instance URL (e.g. ``https://org.atlassian.net``)."""

    jira_email: str | None = None
    jira_api_token: str | None = None

    jira_mcp_server_url: str | None = None
    """Remote Jira MCP server URL. If unset + JIRA_BASE_URL set, loads in-process."""

    jira_mcp_transport: str = "streamable-http"
    jira_mcp_host: str = "127.0.0.1"
    jira_mcp_port: int = 3334
    jira_mcp_path: str = "/mcp"

    # -- Mail / Microsoft Graph (optional) --------------------------------
    ms_graph_tenant_id: str | None = None
    """Azure AD tenant ID for Graph API access."""

    ms_graph_client_id: str | None = None
    """Azure AD application (client) ID."""

    ms_graph_client_secret: str | None = None
    """Azure AD client secret."""

    ms_graph_user_email: str | None = None
    """Email address of the mailbox to monitor."""

    mail_mcp_server_url: str | None = None
    """Remote Mail MCP server URL. If unset + Graph credentials set, loads in-process."""

    mail_mcp_transport: str = "streamable-http"
    mail_mcp_host: str = "127.0.0.1"
    mail_mcp_port: int = 3335
    mail_mcp_path: str = "/mcp"

    # -- Pipeline --------------------------------------------------------
    autolink_confidence_threshold: float | None = None
    """Auto-accept link suggestions at or above this confidence (0.0–1.0)."""

    duplicate_similarity_threshold: float = 0.92
    """Minimum cosine similarity to flag a thread as duplicate during ingestion."""

    search_similarity_threshold: float = 0.5
    """Default minimum similarity for RAG search tools."""

    embedding_batch_size: int = 50
    """Maximum number of texts per embedding API call for batch operations."""

    # -- Confluence chunking ---------------------------------------------
    confluence_target_chunk_size: int = 1500
    """Target character count per Confluence page chunk."""

    confluence_max_chunk_size: int = 2500
    """Hard maximum character count per chunk (sentences are split at this limit)."""

    confluence_chunk_overlap: int = 200
    """Character overlap between consecutive chunks for context continuity."""

    confluence_min_chunk_size: int = 100
    """Minimum character count per chunk. Smaller chunks are merged with neighbors."""

    # -- Resilience ------------------------------------------------------
    circuit_breaker_failure_threshold: int = 3
    """Consecutive failures before circuit breaker opens."""

    circuit_breaker_recovery_timeout: int = 60
    """Seconds to wait before testing if a failed service has recovered."""

    # -- Search ----------------------------------------------------------
    query_rewrite_enabled: bool = True
    """Enable LLM-based search query rewriting for improved semantic matching."""

    hybrid_search_enabled: bool = True
    """When True, use hybrid search (vector + full-text). When False, use pure vector."""

    hybrid_search_vector_weight: float = 0.7
    """Weight for vector similarity in hybrid search (0.0-1.0). Text weight = 1 - this."""

    # -- Feedback boosting -----------------------------------------------
    feedback_boost_enabled: bool = False
    """Enable feedback-driven result boosting.  When True, search results
    are re-ranked based on historical user feedback."""

    feedback_boost_weight: float = 0.02
    """Score increase per net-positive feedback point (capped at +0.06)."""

    feedback_penalty_weight: float = 0.04
    """Score decrease per net-negative feedback point (capped at -0.12)."""

    feedback_window_days: int = 90
    """Only consider feedback from the last N days for boosting."""

    feedback_context_retention_days: int = 7
    """Days to keep feedback context rows before cleanup."""

    # -- Confidence indicator --------------------------------------------
    confidence_indicator_enabled: bool = True
    """Show a confidence indicator on bot responses based on search match quality."""

    confidence_high_threshold: float = 0.75
    """Best-similarity score at or above which confidence is 'high' (no indicator shown).
    Between slack_auto_respond_threshold and this value = 'medium' (subtle note).
    Below slack_auto_respond_threshold or no results = 'low' (suggest asking a person)."""

    # -- Knowledge gap detection -----------------------------------------
    gap_detection_enabled: bool = True
    """Track queries that get zero or poor KB matches as knowledge gaps."""

    gap_similarity_threshold: float = 0.65
    """Queries with best match below this similarity are recorded as gaps,
    even if results were returned.  Must be >= slack_auto_respond_threshold."""

    gap_dedup_threshold: float = 0.85
    """Cosine similarity threshold for clustering similar gap queries.
    Higher = stricter dedup (fewer clusters).  Lower = more aggressive merging."""

    gap_auto_resolve_threshold: float = 0.75
    """When new content is ingested, auto-resolve open gaps whose embedding
    is at least this similar to the new content."""

    # -- Health / Observability ------------------------------------------
    health_port: int = 8080
    """Port for the health check + metrics HTTP server."""

    # -- Logging ---------------------------------------------------------
    log_level: str = "INFO"
    """Root log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)."""

    log_dir: str = "logs"
    """Directory for rotating log files. Relative to CWD or absolute."""

    log_retention_days: int = 7
    """Number of daily log files to keep before deletion."""

    # -- Slack (optional) ------------------------------------------------
    slack_bot_token: str | None = None

    slack_app_token: str | None = None
    """Slack app-level token (xapp-...) for Socket Mode. Required for the bot."""

    slack_auto_respond_threshold: float = 0.55
    """Minimum similarity score to auto-respond to new messages."""

    slack_auto_respond_match_count: int = 8
    """Number of top matches to include in auto-responses."""

    slack_event_ingestion_delay: int = 300
    """Seconds to wait after last reply before auto-ingesting a thread."""

    slack_admin_user_ids: str = ""
    """Comma-separated Slack user IDs allowed to send DM commands to the bot."""

    slack_sync_interval_minutes: int = 1440
    """Interval in minutes for the background Slack channel sync loop. 0 to disable.
    Default 1440 = 24 hours."""

    slack_sync_default_top_k: int = 50
    """Default number of threads to fetch per channel during periodic sync."""

    channel_retention_days: int = 30
    """Days to retain data for unwatched channels before auto-deletion. 0 to disable."""

    # -- Broadcasts ------------------------------------------------------
    broadcast_poll_interval_seconds: int = 30
    """How often (in seconds) to check for global broadcasts from other tenants.
    Set to 0 to disable the polling loop."""

    broadcast_max_age_hours: int = 24
    """Ignore broadcasts older than this many hours.  Prevents newly-started
    bots from delivering stale announcements."""

    # -- Confluence (optional) -------------------------------------------
    confluence_base_url: str | None = None
    """Confluence Cloud base URL (e.g. ``https://org.atlassian.net``).
    Falls back to ``jira_base_url`` if not set."""

    confluence_sync_interval_minutes: int = 60
    """Interval in minutes for the background Confluence sync loop. 0 to disable."""

    # -- Jira server extras ----------------------------------------------
    default_project_category: str | None = None
    excluded_project_keys: str = ""
    """Comma-separated list of Jira project keys to exclude."""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings singleton (created on first call)."""
    return Settings()
