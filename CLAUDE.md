# CLAUDE.md

> **Keep this file up to date.** Whenever you change project structure, add/remove dependencies, modify the database schema, or introduce new conventions, update this file to reflect those changes.

## Project Overview

kb-bot is a support knowledge base powered by Slack thread ingestion and RAG search. Threads are analysed by an LLM to extract problem/resolution pairs, embedded, and stored in Supabase (pgvector) for vector similarity search. It also supports Confluence page ingestion.

## Tech Stack

- **Language:** Python 3.13 (`uv` for package management)
- **LLM orchestration:** LangChain + LangGraph (ReAct agent)
- **MCP server:** FastMCP (streamable-http transport, default port 3333)
- **Database:** Supabase (PostgREST + pgvector for embeddings)
- **Slack integration:** slack-sdk (Socket Mode, with interactive feedback buttons)
- **LLM proxy:** LiteLLM (chat + embeddings via `langchain-anthropic`)
- **Config:** pydantic-settings (loads from `.env`)
- **Observability:** prometheus-client (metrics), Starlette (health endpoint)

## Project Structure

```
kb-bot/
├── main.py                  # CLI entry point (stub)
├── run_bot.py               # Slack Socket Mode bot (auto-respond + auto-ingest)
├── mcp_client.py            # Terminal chat client connecting to MCP server
├── sync_confluence.py       # Daily Confluence page sync script (cron)
├── Dockerfile               # Multi-stage build (uv builder + python:3.13-slim runtime)
├── docker-compose.yml       # Single-service compose (bot + health + logs)
├── run.ps1                  # PowerShell: starts MCP server + client side by side
├── mcp_server/
│   ├── _app.py              # FastMCP app instance
│   ├── server.py            # Server entry point + tool registration
│   └── tools/               # One file per MCP tool
│       ├── channels.py
│       ├── confluence_ingestion.py
│       ├── confluence_pages.py
│       ├── confluence_reingest.py
│       ├── retry_failed.py
│       ├── search.py
│       ├── slack_ingestion.py
│       ├── slack_reader.py
│       └── stats.py
├── utils/
│   ├── settings.py          # Pydantic-settings (centralized config from .env)
│   ├── logging_config.py    # Centralized logging setup (console + rotating file)
│   ├── db.py                # SupabaseDB client wrapper (CRUD + RPC)
│   ├── agent.py             # LangGraph ReAct agent wired to MCP tools
│   ├── pipeline.py          # Ingestion pipeline: hash → LLM extract → embed → upsert
│   ├── confluence_pipeline.py  # Confluence page ingestion with batch embedding
│   ├── confluence.py        # Confluence API helpers
│   ├── slack.py             # Slack API helpers
│   ├── slack_bot.py         # Socket Mode event handler (auto-respond, feedback, DM commands)
│   ├── llm_utils.py         # LLM call helpers (JSON extraction, query rewriting)
│   ├── health.py            # Circuit breaker + health check functions
│   ├── health_server.py     # Starlette HTTP server (/health, /ready, /metrics)
│   ├── metrics.py           # Prometheus metric definitions
│   ├── feedback_boost.py    # Feedback-driven search result re-ranking
│   ├── compressor.py        # Conversation history compression
│   └── client.py            # OpenAI client wrapper (chat, embeddings, batch embeddings)
├── sql/
│   └── init_db.sql          # Full idempotent DB schema (tables, indexes, RPC functions)
├── tests/
│   ├── test_slack_connection.py
│   ├── test_supabase_connection.py
│   ├── test_confluence_connection.py
│   ├── test_confluence_pipeline.py
│   ├── test_dm_commands.py
│   ├── test_health.py
│   └── test_query_rewrite.py
└── pyproject.toml
```

## Package Management

- Always use `uv add <package>` to add Python packages.
- Run the project with `uv run python <script>`.
- Install dependencies with `uv sync`.

## Database

- Schema lives in [sql/init_db.sql](sql/init_db.sql) — **always update this file** when changing the DB schema.
- The schema is idempotent (uses `IF NOT EXISTS`, safe to re-run). Run it to initialize a fresh database.
- Apply with: `psql $DATABASE_URL -f sql/init_db.sql`
- **Multi-tenancy:** All tables have a `tenant_id text NOT NULL DEFAULT 'default'` column. Data is isolated per tenant. The `SupabaseDB` client auto-injects `tenant_id` — callers don't need to handle it.
- Key tables: `kb_channels` (has `deactivated_at` for auto-cleanup countdown), `kb_threads`, `kb_llm_runs`, `kb_confluence_pages`, `kb_confluence_chunks`, `kb_metadata`, `kb_feedback`, `kb_feedback_context` (transient — 7-day retention), `kb_gaps`, `kb_broadcasts`, `kb_broadcast_deliveries`
- Vector search via RPC functions: `kb_search_threads` (Slack only), `kb_search_all` (unified), `kb_search_hybrid` (vector + full-text) — all accept `p_tenant_id` as the first parameter (auto-injected by `call_rpc`).
- Full-text search via `search_tsv` tsvector columns on `kb_threads` and `kb_confluence_chunks` (auto-populated by triggers)
- Feedback RPCs: `kb_feedback_summary(p_tenant_id, since)` for stats, `kb_feedback_scores(p_tenant_id, p_result_ids, p_since)` for per-result aggregated scores
- Knowledge gap RPCs: `kb_find_similar_gap(p_tenant_id, query_embedding, similarity_threshold)` for semantic dedup, `kb_gaps_summary(p_tenant_id, max_results)` for admin display
- Embeddings use `vector(1024)` with HNSW indexes (cosine distance)

## Running

```bash
# Slack bot (auto-respond + auto-ingest)
uv run python run_bot.py

# MCP server standalone
uv run python -m mcp_server.server

# Terminal chat client (connects to MCP server)
uv run python mcp_client.py

# Both server + client (PowerShell)
.\run.ps1

# Confluence daily sync
uv run python sync_confluence.py
```

Both `run_bot.py` and `mcp_server/server.py` start a health check HTTP server on `HEALTH_PORT` (default 8080):
- `GET /health` — liveness probe (always 200)
- `GET /ready` — readiness probe (checks DB + LLM connectivity)
- `GET /metrics` — Prometheus metrics

## Docker

```bash
# Build the image
docker compose build

# Start the bot (detached)
docker compose up -d

# View logs
docker compose logs -f bot

# Stop
docker compose down

# Rebuild after code changes
docker compose up -d --build
```

The Dockerfile uses a multi-stage build with `uv` for fast, deterministic installs. The `.env` file is loaded via `env_file` in docker-compose.yml (not baked into the image). Logs are persisted to `./logs/` via a volume mount.

## Testing

```bash
uv run pytest
```

## Environment Variables

All config is managed via `utils/settings.py` (pydantic-settings). See [.env.example](.env.example) for the full list. Required variables:

- `TENANT_ID` — unique identifier per bot instance (default: `"default"`). Used for data isolation when multiple bots share the same DB.
- `SUPABASE_URL`, `SUPABASE_SERVICE_KEY` — database
- `LITELLM_URL`, `LITELLM_API_KEY`, `LITELLM_MODEL`, `LITELLM_EMBEDDING_MODEL` — LLM
- `SLACK_BOT_TOKEN`, `SLACK_APP_TOKEN` — Slack bot (Socket Mode)
- `DATABASE_URL` — direct Postgres connection

When adding new env vars, add them to both `utils/settings.py` (as typed fields) and `.env.example`.

Optional logging variables:

- `LOG_LEVEL` — root log level (default: `"INFO"`)
- `LOG_DIR` — directory for rotating log files (default: `"logs/"`)
- `LOG_RETENTION_DAYS` — daily log files to keep (default: `7`)
- `CHANNEL_RETENTION_DAYS` — days before auto-deleting unwatched channel data (default: `30`, `0` to disable)

Optional feedback boosting variables:

- `FEEDBACK_BOOST_ENABLED` — re-rank results based on user feedback (default: `false`)
- `FEEDBACK_BOOST_WEIGHT` — score increase per positive feedback point (default: `0.02`)
- `FEEDBACK_PENALTY_WEIGHT` — score decrease per negative feedback point (default: `0.04`)
- `FEEDBACK_WINDOW_DAYS` — only consider feedback from last N days (default: `90`)
- `FEEDBACK_CONTEXT_RETENTION_DAYS` — days to keep feedback context rows (default: `7`)

Optional confidence indicator variables:

- `CONFIDENCE_INDICATOR_ENABLED` — show confidence level on bot responses (default: `true`)
- `CONFIDENCE_HIGH_THRESHOLD` — similarity at or above this = high confidence, no indicator shown (default: `0.75`)

Optional knowledge gap detection variables:

- `GAP_DETECTION_ENABLED` — track unanswered queries as knowledge gaps (default: `true`)
- `GAP_SIMILARITY_THRESHOLD` — best match below this score = gap (default: `0.65`)
- `GAP_DEDUP_THRESHOLD` — cosine similarity for clustering gap queries (default: `0.85`)
- `GAP_AUTO_RESOLVE_THRESHOLD` — auto-resolve gaps when matching content is ingested (default: `0.75`)

Optional broadcast variables:

- `BROADCAST_POLL_INTERVAL_SECONDS` — how often to check for global broadcasts from other tenants (default: `30`, `0` to disable)
- `BROADCAST_MAX_AGE_HOURS` — ignore broadcasts older than this many hours (default: `24`)

## Logging

- Logging is configured centrally in `utils/logging_config.py`. Every entry point calls `setup_logging()` once at startup.
- **Console handler**: human-readable format with short timestamps (`HH:MM:SS`).
- **File handler**: `TimedRotatingFileHandler` writing to `LOG_DIR/kb.log` with daily rotation and `LOG_RETENTION_DAYS` retention.
- File logs use a detailed format: full timestamp, level, logger name, module, and line number.
- Logger names follow the convention `kb.<module>`.
- The `logs/` directory is git-ignored.

## Key Conventions

- All table names are prefixed with `kb_`.
- Settings are centralized in `utils/settings.py` — never use `os.getenv()` directly.
- MCP tools live in `mcp_server/tools/`, one file per tool. Register them in `mcp_server/server.py`.
- The DB client (`utils/db.py`) wraps Supabase with retry logic for transient errors. It auto-injects `tenant_id` into all CRUD and RPC calls.
- Ingestion pipeline uses content hashing (`content_hash`) to skip unchanged threads/pages.
- Circuit breakers (`utils/health.py`) prevent flooding downed services; auto-recover after timeout.
- Prometheus metrics (`utils/metrics.py`) are defined centrally and instrumented across modules.
- Slack bot DM commands use a `!` prefix (e.g. `!sync`, `!ingest <url>`, `!gaps`, `!broadcast`, `!set prompt`, `!get prompt`, `!reset prompt`). The exceptions are `help` and `version`, which work without a prefix and are available to all users (not just admins). All command responses are threaded under the original request message.
- The canonical version is defined in `utils/__init__.py` (`__version__`). Keep it in sync with `pyproject.toml`'s `version` field when bumping. **Bump the version with every meaningful update** (bug fixes, new features, config changes) — don't let it go stale.

## Key Features

- **Hybrid search**: Combines vector cosine similarity with PostgreSQL full-text search (tsvector). Controlled by `HYBRID_SEARCH_ENABLED` and `HYBRID_SEARCH_VECTOR_WEIGHT`.
- **Query rewriting**: LLM rewrites search queries to expand acronyms, fix typos, and add synonyms. Controlled by `QUERY_REWRITE_ENABLED`.
- **Batch embedding**: Confluence chunks are embedded in batches for faster ingestion. Batch size controlled by `EMBEDDING_BATCH_SIZE`.
- **Smart Confluence chunking**: Chunks below `CONFLUENCE_MIN_CHUNK_SIZE` (default 100) are automatically merged with neighbors. Generic headings (e.g. "Introduction") are enriched with content-derived labels for better embedding quality. Bold-text pseudo-headings in Confluence pages are detected as section breaks. Markdown tables are kept as standalone chunks (never mixed with surrounding text via overlap); large tables that exceed `max_chunk_size` are split row-by-row with headers prepended to each fragment.
- **Feedback loop**: Bot responses include interactive Slack buttons for users to rate helpfulness. Feedback stored in `kb_feedback`. Query + result IDs are captured in `kb_feedback_context` at response time and linked when feedback is submitted.
- **Feedback-driven result boosting**: Optionally re-ranks search results based on historical feedback. Positive votes subtly boost similarity (+0.02/point, cap +0.06); negative votes penalize more strongly (-0.04/point, cap -0.12). Disabled by default (`FEEDBACK_BOOST_ENABLED=false`). Implemented in `utils/feedback_boost.py`, integrated into both `_search_rag()` and MCP search tools.
- **Confidence indicator**: Bot responses show a confidence level based on the best RAG similarity score. High confidence (>= `CONFIDENCE_HIGH_THRESHOLD`) shows no indicator. Medium confidence adds a subtle note suggesting the team if the answer is incomplete. Low confidence (no results) explicitly recommends asking a real person. The LLM prompt is also adjusted for medium confidence to be transparent about uncertainty. Controlled by `CONFIDENCE_INDICATOR_ENABLED`.
- **Knowledge gap detection**: Tracks queries with zero or poor KB matches (below `GAP_SIMILARITY_THRESHOLD`). Gaps are semantically deduplicated via HNSW-indexed embeddings — similar questions cluster automatically. Admins can view gaps with `!gaps` and dismiss with `!gaps dismiss <N>`. Gaps auto-resolve when matching content is ingested via Slack or Confluence pipelines.
- **Background Confluence sync**: Periodic sync loop runs in-process alongside the bot. Interval controlled by `CONFLUENCE_SYNC_INTERVAL_MINUTES`.
- **Graceful degradation**: Circuit breakers on DB and LLM prevent cascading failures. Throttled degradation notices in Slack.
- **Auto-delete unwatched channels**: Channels unwatched without `keep` are automatically deleted (threads + channel row) after a configurable retention period (default 30 days). Controlled by `CHANNEL_RETENTION_DAYS`. Channels unwatched with `keep` are preserved indefinitely.
- **Broadcast messaging**: Admins can push announcements to all bot channels via `!broadcast <message>` (per-tenant) or `!broadcast all <message>` (global, cross-tenant). Global broadcasts are discovered by other bot instances via a polling loop. Delivery is tracked in `kb_broadcast_deliveries` to prevent duplicates.
- **Custom system prompt**: Admins can customize the RAG system prompt (persona and behavior instructions) via `!set prompt`, `!get prompt`, `!reset prompt`. Custom prompts are stored per-tenant in `kb_metadata` under key `rag_system_prompt`. Slack formatting rules and Confluence tree context are always appended automatically.
- **Multi-tenancy**: Multiple bot instances (e.g. Customer Support, HR) can share the same database. Each instance sets a unique `TENANT_ID` in its `.env`. All data is isolated via `tenant_id` columns auto-injected by the DB client.
