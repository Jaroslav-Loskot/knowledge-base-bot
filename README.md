# kb-bot

A self-service knowledge base bot that any team — Customer Support, HR, Engineering, Legal — can deploy and manage on their own, without writing code or involving IT. Point it at your Slack channels and Confluence spaces, and it builds a searchable knowledge base automatically. When someone asks a question, the bot finds the best answer from your existing content and responds in real time, with source citations.

**The goal:** make institutional knowledge accessible to everyone, not locked in threads and pages that nobody can find.

### Why kb-bot?

- **Zero-code setup** — admins configure everything through Slack DM commands (`!watch #channel`, `!ingest <confluence-url>`, `!set prompt`). No config files, no deployments, no developer needed after initial setup.
- **Works with what you already have** — ingests Slack threads and Confluence pages your team already writes. No need to create a separate knowledge base from scratch.
- **Each team gets their own bot** — multi-tenancy lets Customer Support, HR, and Engineering each run an independent bot instance with isolated data, all sharing one infrastructure.
- **Learns from feedback** — users rate answers with thumbs up/down, and the bot uses that signal to improve future results.
- **Finds its own blind spots** — automatically tracks questions it can't answer well (knowledge gaps), so admins know exactly what content to create next.

Under the hood, it uses RAG (Retrieval-Augmented Generation) with hybrid search (vector similarity + full-text), LLM-powered query rewriting, and streaming responses. But the people running it day-to-day don't need to know any of that.

## Features

- **Slack thread ingestion** — auto-ingest threads from watched channels; LLM extracts problem/resolution pairs and topic tags
- **Confluence page sync** — periodic ingestion with section-aware chunking, table-row splitting, and breadcrumb paths
- **Hybrid search** — combines vector cosine similarity (pgvector HNSW) with PostgreSQL full-text search (tsvector)
- **Auto-respond** — streams LLM answers in real-time to Slack threads with source citations and confidence indicators
- **Conversational follow-ups** — bot channels support multi-turn conversations with history compression
- **Query rewriting** — LLM expands acronyms, fixes typos, and adds synonyms before search
- **Feedback loop** — interactive Slack buttons (Helpful / Not Helpful) with optional result re-ranking
- **Knowledge gap detection** — tracks unanswered queries, auto-resolves when matching content is ingested
- **Broadcasting** — push announcements to all bot channels, per-tenant or globally across instances
- **Custom system prompt** — admins can customize the bot's persona and behavior per tenant
- **Multi-tenancy** — multiple bot instances share one database with full data isolation
- **MCP server** — exposes all tools via Model Context Protocol for programmatic access
- **Circuit breakers** — graceful degradation when DB or LLM services are down
- **Observability** — Prometheus metrics, health/readiness probes, structured rotating logs

## Architecture

```mermaid
flowchart TB
    subgraph Slack["Slack (Socket Mode)"]
        SM[Messages & Events]
        FB[Feedback Buttons]
    end

    subgraph Bot["Bot Event Handler"]
        AR[Auto-Respond]
        AI[Auto-Ingest]
        DM[DM Commands]
    end

    subgraph Confluence["Confluence Cloud"]
        CA[REST API v2]
    end

    subgraph Pipelines["Ingestion Pipelines"]
        SP["Slack Pipeline\n(extract pairs + tags)"]
        CP["Confluence Pipeline\n(chunk + embed)"]
    end

    subgraph LLM["LLM (via LiteLLM)"]
        Chat[Chat Completion]
        Embed[Embedding]
    end

    subgraph DB["Supabase (pgvector)"]
        VS[(Vector Store\nHNSW indexes)]
        FTS[(Full-Text Search\ntsvector)]
    end

    subgraph Search["RAG Search"]
        QR[Query Rewrite]
        HS[Hybrid Search]
        FBB[Feedback Boost]
        CB[Context Build]
    end

    subgraph MCP["MCP Server (FastMCP)"]
        Tools[10 Tools]
    end

    Agent[LangGraph ReAct Agent\nTerminal Client]

    SM --> Bot
    FB --> Bot
    AR -->|stream response| SM
    AI --> SP
    DM -->|"!ingest, !sync, etc."| Pipelines

    CA -->|periodic sync| CP

    SP --> LLM
    CP --> Embed
    SP --> VS
    CP --> VS

    SM -->|question| AR
    AR --> QR
    QR --> Embed
    Embed --> HS
    HS --> VS
    HS --> FTS
    HS --> FBB
    FBB --> CB
    CB --> Chat
    Chat -->|streamed tokens| AR

    Agent --> MCP
    MCP --> Tools
    Tools --> Pipelines
    Tools --> Search
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 (`uv` for package management) |
| LLM Orchestration | LangChain + LangGraph (ReAct agent) |
| MCP Server | FastMCP (streamable-http transport, port 3333) |
| Database | Supabase (PostgREST + pgvector for embeddings) |
| Slack | slack-sdk (Socket Mode + interactive components) |
| LLM Proxy | LiteLLM (chat + embeddings via OpenAI-compatible API) |
| Config | pydantic-settings (loads from `.env`) |
| Observability | prometheus-client, Starlette (health endpoints) |
| HTTP Client | httpx (Confluence API) |
| Retry Logic | tenacity (exponential backoff) |

## Ingestion Pipelines

### Slack Thread Ingestion

```mermaid
flowchart LR
    A[Fetch Thread] --> B{Content Hash\nChanged?}
    B -->|No| C[Skip]
    B -->|Yes| D[LLM Extract\nPair + Tags]
    D --> E[Embed]
    E --> F{Duplicate?\nsimilarity > 0.92}
    F -->|Yes| G[Mark Duplicate]
    F -->|No| H[Upsert to\nkb_threads]
    H --> I[Auto-Resolve\nKnowledge Gaps]
```

Each Slack thread is processed through:
1. **Content hashing** — SHA-256 of thread text; unchanged threads are skipped
2. **LLM extraction** — extracts a `{"problem": "...", "resolution": "..."}` pair and topic tags
3. **Embedding** — vector(1024) via the configured embedding model
4. **Duplicate detection** — cosine similarity > 0.92 flags the thread as a duplicate
5. **Upsert** — stored in `kb_threads` with status tracking
6. **Gap resolution** — auto-resolves matching knowledge gaps

### Confluence Page Ingestion

```mermaid
flowchart LR
    A[Fetch Page\nREST API v2] --> B[HTML to Text\n+ Sections]
    B --> C{Content Hash\nChanged?}
    C -->|No| D[Skip]
    C -->|Yes| E[Chunk Sections]
    E --> F[Batch Embed]
    F --> G[Upsert to\nkb_confluence_chunks]
    G --> H[Rebuild\nPage Tree]
    H --> I[Auto-Resolve\nKnowledge Gaps]
```

Confluence pages are processed through:
1. **Fetch** — page content via REST API v2 (storage format HTML)
2. **HTML conversion** — Confluence XHTML to structured plain text with markdown headings, lists, code blocks, and tables
3. **Section extraction** — splits on headings (markdown `##` or bold-text pseudo-headings)
4. **Smart chunking**:
   - Respects section boundaries (target 1500 chars, max 2500)
   - Tables split into **one chunk per data row** (header prepended to each) for precise search
   - Small chunks (< 100 chars) merged with neighbors (table rows exempt)
   - Generic headings enriched with content-derived labels
5. **Batch embedding** — all chunks embedded in a single API call
6. **Tree rebuild** — ASCII tree of all pages stored for LLM context

## RAG Search Flow

```mermaid
sequenceDiagram
    participant U as User (Slack)
    participant B as Bot
    participant LLM as LLM
    participant DB as Supabase

    U->>B: Posts question
    B->>B: Post "Thinking..." status
    B->>LLM: Rewrite query (expand acronyms, fix typos)
    B->>LLM: Embed rewritten query
    B->>DB: Hybrid search (vector + full-text)
    DB-->>B: Ranked results
    B->>B: Apply feedback boost (if enabled)
    B->>B: Detect knowledge gap (if no/poor matches)
    B->>B: Build context (expand neighbor chunks)
    B->>LLM: Stream chat completion
    LLM-->>B: Token stream
    B->>U: Progressive Slack updates (~1.5s)
    B->>B: Parse SOURCES_USED from response
    B->>U: Final message + sources + feedback buttons
    B->>DB: Save feedback context
```

**Hybrid search** combines:
- **Vector similarity** (70% weight) — cosine distance via pgvector HNSW indexes
- **Full-text search** (30% weight) — PostgreSQL `tsvector` with `ts_rank_cd` scoring

**Neighbor chunk expansion**: When a Confluence chunk matches, adjacent chunks (+-1) are included for context. For table-row chunks, **all rows from the same table** are included to reconstruct the full table.

**Confidence levels**:
- **High** (>= 0.75 similarity) — no indicator shown
- **Medium** — subtle note suggesting the team if the answer is incomplete
- **Low** (no results) — explicitly recommends asking a real person

## Project Structure

```
kb-bot/
├── run_bot.py               # Slack bot entry point (auto-respond + auto-ingest + background loops)
├── mcp_client.py            # Terminal chat client (connects to MCP server)
├── sync_confluence.py       # Standalone Confluence sync script (for cron)
├── main.py                  # CLI entry point (stub)
├── Dockerfile               # Multi-stage build (uv builder + python:3.13-slim runtime)
├── docker-compose.yml       # Single-service compose
├── run.ps1                  # PowerShell: starts MCP server + client side by side
│
├── mcp_server/
│   ├── _app.py              # FastMCP app instance (name="kb")
│   ├── server.py            # Server entry point + tool registration
│   └── tools/               # One file per MCP tool (10 tools)
│       ├── search.py            # search_threads + search_knowledge_base
│       ├── slack_ingestion.py   # ingest_slack_threads
│       ├── slack_reader.py      # read_slack_threads
│       ├── retry_failed.py      # retry_failed_threads
│       ├── channels.py          # manage_channels
│       ├── confluence_ingestion.py  # ingest_confluence_page
│       ├── confluence_pages.py     # manage_confluence_pages
│       ├── confluence_reingest.py  # reingest_confluence
│       └── stats.py                # get_stats
│
├── utils/
│   ├── settings.py          # Pydantic-settings (all config from .env)
│   ├── logging_config.py    # Console + rotating file logging
│   ├── db.py                # SupabaseDB client wrapper (CRUD + RPC + auto tenant_id)
│   ├── client.py            # OpenAI-compatible LLM client (chat, embeddings, batch, streaming)
│   ├── agent.py             # LangGraph ReAct agent wired to MCP tools
│   ├── pipeline.py          # Slack thread ingestion pipeline
│   ├── confluence_pipeline.py  # Confluence page chunking + ingestion
│   ├── confluence.py        # Confluence REST API helpers
│   ├── slack.py             # Slack API helpers (fetch threads, resolve users)
│   ├── slack_bot.py         # Socket Mode handler (auto-respond, feedback, DM commands)
│   ├── llm_utils.py         # JSON extraction, query rewriting
│   ├── health.py            # Circuit breaker + health checks
│   ├── health_server.py     # Starlette HTTP server (/health, /ready, /metrics)
│   ├── metrics.py           # Prometheus metric definitions
│   ├── feedback_boost.py    # Feedback-driven search result re-ranking
│   └── compressor.py        # Conversation history compression
│
├── sql/
│   └── init_db.sql          # Full idempotent DB schema (tables, indexes, RPC functions)
│
└── tests/
    ├── test_confluence_pipeline.py
    ├── test_dm_commands.py
    ├── test_health.py
    ├── test_query_rewrite.py
    ├── test_slack_connection.py
    └── test_supabase_connection.py
```

## Getting Started

### Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) package manager
- Supabase project (or local Supabase instance)
- Slack app with Socket Mode enabled
- LiteLLM proxy (or any OpenAI-compatible API)

### Installation

```bash
# Clone the repository
git clone <repo-url> && cd kb-bot

# Install dependencies
uv sync

# Copy and configure environment variables
cp .env.example .env
# Edit .env with your credentials
```

### Database Setup

```bash
# Apply the schema (idempotent — safe to re-run)
psql $DATABASE_URL -f sql/init_db.sql
```

### Running

```bash
# Slack bot — primary entry point
# Starts the Socket Mode listener, auto-respond in bot channels,
# auto-ingest of resolved threads, background Confluence sync,
# broadcast polling, and health check server on HEALTH_PORT.
# This is the main process you run in production.
uv run python run_bot.py

# MCP server — standalone tool server
# Exposes all 10 KB tools via Model Context Protocol
# (streamable-http on MCP_PORT, default 3333).
# Useful for programmatic access or connecting from the terminal client.
uv run python -m mcp_server.server

# Terminal chat client — interactive CLI
# Connects to the MCP server and provides a conversational interface
# powered by a LangGraph ReAct agent with access to all KB tools.
# Requires the MCP server to be running (or starts one in-process).
uv run python mcp_client.py

# MCP server + client side by side (PowerShell only)
# Launches both the MCP server and terminal client in split panes.
.\run.ps1

# Confluence daily sync — standalone script
# Fetches and re-indexes all tracked Confluence pages in a single pass.
# Designed to be run via cron or task scheduler for periodic updates
# (alternative to the built-in background sync in run_bot.py).
uv run python sync_confluence.py
```

## Docker Deployment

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

The Dockerfile uses a multi-stage build with `uv` for fast, deterministic installs. The `.env` file is loaded via `env_file` in `docker-compose.yml`. Logs are persisted to `./logs/` via a volume mount.

The container includes a built-in health check that hits `http://localhost:8080/health` every 30 seconds.

## Slack Bot Commands

### User Commands (available to everyone)

| Command | Description |
|---|---|
| `help` | Show available commands and usage |
| `version` | Show bot version |
| *(any message)* | Ask a question — bot responds with a RAG-powered answer |
| `##` *(prefix)* | Quiet prefix — message is ignored by the bot |

### Admin Commands (require `!` prefix)

Admin access is controlled by `SLACK_ADMIN_USER_IDS` (comma-separated Slack user IDs). If left empty, **all users** have admin access — useful for small teams but not recommended for production.

> **Tip:** Admin commands work in two ways:
> - **DM the bot** — send `!command` directly in a DM conversation
> - **@mention in any channel** — send `@bot-name !command` in any channel the bot is a member of

**Slack Channel Management**

| Command | Description |
|---|---|
| `!watch #channel [N]` | Watch a channel and ingest N recent threads (default 50) |
| `!unwatch #channel` | Stop watching; threads hidden from search, auto-deleted after 30d |
| `!unwatch #channel keep` | Stop watching but preserve threads in search indefinitely |
| `!ingest #channel [N]` | One-time ingestion of N newest threads (default 50) |
| `!hard ingest #channel [N]` | Force re-ingest ignoring incremental cursor |
| `!answer in #channel` | Enable auto-respond (bot channel mode) |
| `!stop answering in #channel` | Disable auto-respond |
| `!channels` | List active channels |
| `!channels all` | List all channels (with deletion countdown / kept status) |

**Confluence Page Management**

| Command | Description |
|---|---|
| `!ingest <url>` | Ingest a single Confluence page (auto-adds to tracking) |
| `!ingest tree <url>` | Ingest a page and all its descendant subpages |
| `!reingest <url>` | Delete chunks and re-ingest from scratch |
| `!reingest tree <url>` | Re-ingest a page and all its subpages from scratch |
| `!unwatch <url>` | Stop watching a Confluence page |
| `!unwatch tree <url>` | Stop watching a page and all its subpages |
| `!pages` | List tracked Confluence pages as an annotated ASCII tree |
| `!sync` | Trigger immediate Confluence sync across all active pages |

**Prompt Customization**

| Command | Description |
|---|---|
| `!set prompt <text>` | Set custom RAG system prompt (max 2000 chars, stored per-tenant) |
| `!get prompt` | Show current prompt (custom or default) |
| `!reset prompt` | Reset to built-in default prompt |

**Diagnostics & Broadcasting**

| Command | Description |
|---|---|
| `!status` | Overview stats (pages, chunks, channels, threads) |
| `!health` | Run health checks (DB, LLM, circuit breakers) |
| `!feedback` | Feedback summary for the last 30 days |
| `!gaps [N]` | Show top N knowledge gaps ranked by frequency (default 10) |
| `!gaps dismiss <N>` | Dismiss a knowledge gap |
| `!broadcast <message>` | Announce to this bot's channels (per-tenant) |
| `!broadcast all <message>` | Announce to ALL bots' channels (global, cross-tenant) |

## MCP Tools

The MCP server exposes 10 tools via streamable-http transport:

| Tool | Description |
|---|---|
| `search_threads` | Semantic search over ingested Slack threads (vector similarity, tag/channel filtering) |
| `search_knowledge_base` | Unified hybrid search across Slack threads + Confluence chunks (vector + full-text) |
| `ingest_slack_threads` | Ingest recent threads from a channel (incremental, batch embedding) |
| `read_slack_threads` | Preview threads without ingesting (resolves user names) |
| `retry_failed_threads` | Re-process failed threads using stored raw text |
| `manage_channels` | List/add/remove/activate/deactivate Slack channels; toggle bot mode; bulk ingest |
| `manage_confluence_pages` | List/add/remove/activate/deactivate Confluence pages; sync all |
| `ingest_confluence_page` | Ingest a single Confluence page (by ID or URL, auto-adds to tracking) |
| `reingest_confluence` | Hard re-ingest: delete chunks, reset hash, re-process from scratch |
| `get_stats` | Dashboard stats: thread counts, per-channel breakdown, LLM token usage, Confluence counts |

## Configuration Reference

All configuration is managed via `utils/settings.py` (pydantic-settings). See [.env.example](.env.example) for the full template.

### Required

These variables must be set for the bot to function. All are loaded from `.env` via pydantic-settings.

| Variable | Description | Example |
|---|---|---|
| `SUPABASE_URL` | Supabase project URL (PostgREST endpoint) | `http://localhost:8000` |
| `SUPABASE_SERVICE_KEY` | Supabase service-role key (full access, not the anon key) | `eyJhbGci...` |
| `SLACK_BOT_TOKEN` | Slack bot OAuth token for posting messages and reading channels | `xoxb-123...` |
| `SLACK_APP_TOKEN` | Slack app-level token for Socket Mode (real-time events) | `xapp-1-A0...` |
| `LITELLM_URL` | LiteLLM proxy base URL (OpenAI-compatible endpoint) | `http://localhost:4000/v1` |
| `LITELLM_MODEL` | Chat completion model name routed through LiteLLM | `anthropic.claude-sonnet` |
| `LITELLM_EMBEDDING_MODEL` | Embedding model name for vector generation (must produce 1024-dim vectors) | `amazon.titan-embed-text` |
| `DATABASE_URL` | Direct PostgreSQL connection string (used for schema migrations and full-text search) | `postgresql://user:pass@host:5432/db` |

### Multi-Tenancy

Multiple bot instances (e.g. Customer Support, HR) can share the same database. Each instance sets a unique `TENANT_ID` — all data is automatically isolated.

| Variable | Default | Description |
|---|---|---|
| `TENANT_ID` | `"default"` | Unique identifier for this bot instance. Used to isolate data when multiple bots share the same DB (e.g. `"customer-support"`, `"hr"`) |

### LLM

| Variable | Default | Description |
|---|---|---|
| `LITELLM_API_KEY` | `"dummy-key"` | API key for the LiteLLM proxy. Some proxies don't require one |
| `LITELLM_EMBEDDING_MODEL_DIMENSIONS` | — | Fixed vector dimensionality override. Only needed if the model doesn't report it automatically |
| `LITELLM_COMPRESSOR_TOKEN_LIMIT` | — | Max context tokens before conversation history is compressed into a summary. Fallback: 100,000 tokens |
| `LITELLM_COMPRESSOR_MODEL` | — | Model used for conversation summarization. Fallback: uses `LITELLM_MODEL` |

### MCP Server

Configuration for the Model Context Protocol server that exposes all KB tools programmatically.

| Variable | Default | Description |
|---|---|---|
| `MCP_SERVER_URL` | — | Remote MCP server URL. If unset, the server starts in-process |
| `MCP_TRANSPORT` | `"streamable-http"` | MCP transport protocol (`streamable-http` or `sse`) |
| `MCP_HOST` | `"127.0.0.1"` | MCP server bind address |
| `MCP_PORT` | `3333` | MCP server listen port |
| `MCP_PATH` | `"/mcp"` | MCP server URL path |

### Slack

| Variable | Default | Description |
|---|---|---|
| `SLACK_ADMIN_USER_IDS` | `""` | Comma-separated Slack user IDs allowed to run admin `!` commands. If empty, **all users** have admin access |
| `SLACK_AUTO_RESPOND_THRESHOLD` | `0.55` | Minimum RAG similarity score required to auto-respond. Messages below this threshold are silently ignored |
| `SLACK_AUTO_RESPOND_MATCH_COUNT` | `8` | Number of top KB matches to include as context in auto-responses |
| `SLACK_EVENT_INGESTION_DELAY` | `300` | Seconds to wait after the last reply in a thread before auto-ingesting it (debounce period) |
| `SLACK_SYNC_INTERVAL_MINUTES` | `1440` | Interval (in minutes) for the background Slack channel sync loop. `0` to disable. Default = 24 hours |
| `SLACK_SYNC_DEFAULT_TOP_K` | `50` | Number of newest threads to fetch per channel during periodic background sync |
| `CHANNEL_RETENTION_DAYS` | `30` | Days to retain thread data for unwatched channels before auto-deletion. `0` to disable auto-deletion |

### Jira / Confluence Authentication

Confluence and Jira share the same Atlassian authentication credentials.

| Variable | Default | Description |
|---|---|---|
| `JIRA_BASE_URL` | — | Atlassian Cloud instance URL (e.g. `https://org.atlassian.net`). Also used as fallback for `CONFLUENCE_BASE_URL` |
| `JIRA_EMAIL` | — | Email address for Atlassian API authentication (Basic Auth) |
| `JIRA_API_TOKEN` | — | API token for Atlassian API authentication ([create one here](https://id.atlassian.com/manage-profile/security/api-tokens)) |

### Confluence

| Variable | Default | Description |
|---|---|---|
| `CONFLUENCE_BASE_URL` | — | Confluence Cloud base URL. Falls back to `JIRA_BASE_URL` if not set |
| `CONFLUENCE_SYNC_INTERVAL_MINUTES` | `60` | Interval (in minutes) for the background Confluence sync loop. `0` to disable |
| `CONFLUENCE_TARGET_CHUNK_SIZE` | `1500` | Target character count per page chunk. Sections are split at this boundary |
| `CONFLUENCE_MAX_CHUNK_SIZE` | `2500` | Hard maximum characters per chunk. Sentences are force-split at this limit |
| `CONFLUENCE_CHUNK_OVERLAP` | `200` | Character overlap between consecutive chunks for context continuity |
| `CONFLUENCE_MIN_CHUNK_SIZE` | `100` | Chunks smaller than this are merged with their neighbors (table rows exempt) |

### Jira MCP Server

Optional MCP server for Jira integration. Only relevant if you use Jira issue tracking alongside the KB.

| Variable | Default | Description |
|---|---|---|
| `JIRA_MCP_SERVER_URL` | — | Remote Jira MCP server URL. If unset and `JIRA_BASE_URL` is configured, starts in-process |
| `JIRA_MCP_TRANSPORT` | `"streamable-http"` | Jira MCP transport protocol |
| `JIRA_MCP_HOST` | `"127.0.0.1"` | Jira MCP server bind address |
| `JIRA_MCP_PORT` | `3334` | Jira MCP server listen port |
| `JIRA_MCP_PATH` | `"/mcp"` | Jira MCP server URL path |
| `DEFAULT_PROJECT_CATEGORY` | — | Default Jira project category filter |
| `EXCLUDED_PROJECT_KEYS` | `""` | Comma-separated list of Jira project keys to exclude from results |

### Microsoft Graph / Mail

Optional email mailbox monitoring via Microsoft Graph API. Requires an Azure AD app registration with Mail.Read permissions.

| Variable | Default | Description |
|---|---|---|
| `MS_GRAPH_TENANT_ID` | — | Azure AD tenant ID |
| `MS_GRAPH_CLIENT_ID` | — | Azure AD application (client) ID |
| `MS_GRAPH_CLIENT_SECRET` | — | Azure AD client secret |
| `MS_GRAPH_USER_EMAIL` | — | Email address of the mailbox to monitor |
| `MAIL_MCP_SERVER_URL` | — | Remote Mail MCP server URL. If unset and Graph credentials are configured, starts in-process |
| `MAIL_MCP_TRANSPORT` | `"streamable-http"` | Mail MCP transport protocol |
| `MAIL_MCP_HOST` | `"127.0.0.1"` | Mail MCP server bind address |
| `MAIL_MCP_PORT` | `3335` | Mail MCP server listen port |
| `MAIL_MCP_PATH` | `"/mcp"` | Mail MCP server URL path |

### Search

| Variable | Default | Description |
|---|---|---|
| `QUERY_REWRITE_ENABLED` | `true` | Enable LLM-based query rewriting before search (expands acronyms, fixes typos, adds synonyms) |
| `HYBRID_SEARCH_ENABLED` | `true` | Combine vector similarity + PostgreSQL full-text search. When `false`, uses pure vector search |
| `HYBRID_SEARCH_VECTOR_WEIGHT` | `0.7` | Weight for vector similarity in hybrid search (`0.0`–`1.0`). Full-text weight = `1 - this` |
| `SEARCH_SIMILARITY_THRESHOLD` | `0.5` | Default minimum cosine similarity score for search results to be included |

### Pipeline

| Variable | Default | Description |
|---|---|---|
| `DUPLICATE_SIMILARITY_THRESHOLD` | `0.92` | Cosine similarity at or above which a new thread is flagged as a duplicate during ingestion |
| `EMBEDDING_BATCH_SIZE` | `50` | Maximum number of texts per embedding API call for batch operations |
| `AUTOLINK_CONFIDENCE_THRESHOLD` | — | Auto-accept link suggestions at or above this confidence (`0.0`–`1.0`). If unset, all suggestions require manual review |

### Feedback

Controls the optional feedback-driven result boosting. When enabled, search results are re-ranked based on historical user feedback (thumbs up/down).

| Variable | Default | Description |
|---|---|---|
| `FEEDBACK_BOOST_ENABLED` | `false` | Enable feedback-driven result re-ranking. Disabled by default |
| `FEEDBACK_BOOST_WEIGHT` | `0.02` | Similarity score increase per net-positive feedback point. Capped at +0.06 |
| `FEEDBACK_PENALTY_WEIGHT` | `0.04` | Similarity score decrease per net-negative feedback point. Capped at -0.12 |
| `FEEDBACK_WINDOW_DAYS` | `90` | Only consider feedback from the last N days when computing boost scores |
| `FEEDBACK_CONTEXT_RETENTION_DAYS` | `7` | Days to keep transient feedback context rows (query + result ID mapping) before cleanup |

### Confidence Indicator

Controls the confidence level indicator shown on bot responses, based on the best RAG similarity score.

| Variable | Default | Description |
|---|---|---|
| `CONFIDENCE_INDICATOR_ENABLED` | `true` | Show a confidence indicator on bot responses |
| `CONFIDENCE_HIGH_THRESHOLD` | `0.75` | Similarity at or above = **high confidence** (no indicator shown). Between `SLACK_AUTO_RESPOND_THRESHOLD` and this = **medium** (subtle note). Below threshold or no results = **low** (recommends asking a person) |

### Knowledge Gap Detection

Tracks queries that get zero or poor KB matches, helping admins identify missing content.

| Variable | Default | Description |
|---|---|---|
| `GAP_DETECTION_ENABLED` | `true` | Track unanswered queries as knowledge gaps |
| `GAP_SIMILARITY_THRESHOLD` | `0.65` | Queries with best match below this similarity are recorded as gaps. Must be >= `SLACK_AUTO_RESPOND_THRESHOLD` |
| `GAP_DEDUP_THRESHOLD` | `0.85` | Cosine similarity threshold for clustering similar gap queries. Higher = stricter dedup (fewer clusters) |
| `GAP_AUTO_RESOLVE_THRESHOLD` | `0.75` | When new content is ingested, auto-resolve open gaps whose embedding is at least this similar to the new content |

### Broadcasts

| Variable | Default | Description |
|---|---|---|
| `BROADCAST_POLL_INTERVAL_SECONDS` | `30` | How often (in seconds) to check for global broadcasts from other tenant instances. `0` to disable |
| `BROADCAST_MAX_AGE_HOURS` | `24` | Ignore broadcasts older than this many hours. Prevents newly-started bots from delivering stale announcements |

### Resilience

| Variable | Default | Description |
|---|---|---|
| `CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `3` | Consecutive failures before the circuit breaker opens (stops sending requests to the downed service) |
| `CIRCUIT_BREAKER_RECOVERY_TIMEOUT` | `60` | Seconds to wait before testing if a failed service has recovered (half-open state) |

### Observability

| Variable | Default | Description |
|---|---|---|
| `HEALTH_PORT` | `8080` | Port for the health check + Prometheus metrics HTTP server (serves `/health`, `/ready`, `/metrics`) |
| `LOG_LEVEL` | `"INFO"` | Root log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`) |
| `LOG_DIR` | `"logs"` | Directory for rotating log files. Relative to CWD or absolute path |
| `LOG_RETENTION_DAYS` | `7` | Number of daily log files to keep before auto-deletion |

## Database Schema

The schema lives in `sql/init_db.sql` — it is idempotent (uses `IF NOT EXISTS`) and safe to re-run.

### Tables

| Table | Purpose | Key Columns |
|---|---|---|
| `kb_channels` | Tracked Slack channels | `channel_id`, `is_active`, `is_bot_channel`, `deactivated_at` |
| `kb_threads` | Ingested Slack threads | `thread_ts`, `content_hash`, `pair` (jsonb), `tags` (text[]), `embedding` (vector), `search_tsv` |
| `kb_llm_runs` | LLM call audit log | `stage`, `model`, `prompt_tokens`, `completion_tokens`, `success` |
| `kb_confluence_pages` | Tracked Confluence pages | `page_id`, `space_key`, `title`, `path`, `content_hash`, `status` |
| `kb_confluence_chunks` | Page chunks with embeddings | `page_id`, `chunk_index`, `heading`, `chunk_text`, `embedding` (vector), `search_tsv` |
| `kb_feedback` | User feedback on responses | `feedback` ('helpful'/'not_helpful'), `search_result_ids` (uuid[]) |
| `kb_feedback_context` | Maps responses to query + result IDs (transient, 7-day retention) | `message_ts`, `query`, `search_result_ids` |
| `kb_metadata` | Key-value store per tenant | `key`, `value` |
| `kb_gaps` | Knowledge gaps (unanswered queries) | `query_text`, `embedding`, `hit_count`, `status`, `sample_queries` |
| `kb_broadcasts` | Admin announcements | `message`, `is_global`, `created_by` |
| `kb_broadcast_deliveries` | Delivery tracking per tenant+channel | `broadcast_id`, `tenant_id`, `channel_id`, `status` |

All tables include `tenant_id text NOT NULL DEFAULT 'default'` for multi-tenancy.

### RPC Functions

| Function | Purpose |
|---|---|
| `kb_search_threads` | Vector similarity search on Slack threads only |
| `kb_search_all` | Unified vector search across threads + chunks |
| `kb_search_hybrid` | Hybrid search: `vector_weight * cosine_sim + text_weight * ts_rank_cd` |
| `kb_feedback_summary` | Aggregated feedback stats (total, helpful, not_helpful, %) |
| `kb_feedback_scores` | Per-result aggregated scores for feedback boosting |
| `kb_find_similar_gap` | Find semantically similar open gaps for deduplication |
| `kb_gaps_summary` | Admin-facing gap list ordered by hit count |

### Indexes

- **HNSW** (approximate nearest neighbor): `kb_threads.embedding`, `kb_confluence_chunks.embedding`, `kb_gaps.embedding` — all using `vector_cosine_ops` with `m=16, ef_construction=64`
- **GIN**: `search_tsv` tsvector columns, `tags` array, `search_result_ids` array
- **B-tree**: tenant/status/channel composites for efficient filtered queries

### Triggers

- **Auto-update `updated_at`** on `kb_threads`, `kb_confluence_pages`, `kb_confluence_chunks`, `kb_gaps`
- **Auto-populate `search_tsv`** on `kb_threads` (weighted: problem=A, resolution=B, tags=C) and `kb_confluence_chunks` (weighted: title+heading=A, chunk_text=B)

## Observability

### Health Endpoints

Runs on port `HEALTH_PORT` (default 8080) via Starlette + Uvicorn:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness probe — always returns `200 {"status": "ok"}` |
| `GET /ready` | Readiness probe — checks DB + LLM connectivity, returns `503` if degraded |
| `GET /metrics` | Prometheus-format metrics |

### Prometheus Metrics

| Metric | Type | Labels | Description |
|---|---|---|---|
| `kb_search_total` | Counter | `source` | Total RAG searches |
| `kb_search_latency_seconds` | Histogram | `source` | Search latency |
| `kb_ingestion_total` | Counter | `source`, `status` | Total ingested items |
| `kb_llm_calls_total` | Counter | `stage`, `success` | Total LLM chat completions |
| `kb_llm_latency_seconds` | Histogram | `stage` | LLM call latency |
| `kb_embedding_calls_total` | Counter | — | Total embedding API calls |
| `kb_embedding_latency_seconds` | Histogram | — | Embedding call latency |
| `kb_slack_events_total` | Counter | `type` | Total Slack events received |
| `kb_auto_respond_total` | Counter | `status` | Auto-respond attempts (replied/no_match/error/circuit_open) |
| `kb_feedback_total` | Counter | `feedback` | Feedback actions (helpful/not_helpful) |
| `kb_feedback_boost_applied_total` | Counter | — | Times feedback boosting adjusted scores |
| `kb_feedback_boost_skipped_total` | Counter | — | Times feedback boosting was skipped |
| `kb_gaps_recorded_total` | Counter | — | Knowledge gap events recorded |
| `kb_gaps_resolved_total` | Counter | `method` | Gaps resolved (auto/manual) |
| `kb_broadcast_total` | Counter | `scope` | Broadcasts created (tenant/global) |
| `kb_broadcast_deliveries_total` | Counter | `status` | Broadcast delivery attempts (sent/failed) |

### Logging

Configured centrally in `utils/logging_config.py`:
- **Console**: human-readable format with short timestamps (`HH:MM:SS`)
- **File**: `TimedRotatingFileHandler` writing to `LOG_DIR/kb.log` with daily rotation and configurable retention
- Logger names follow `kb.<module>` convention

## Multi-Tenancy

Multiple bot instances (e.g., Customer Support, HR, Engineering) can share the same database. Each instance sets a unique `TENANT_ID` in its `.env`.

- All tables include a `tenant_id` column
- The `SupabaseDB` client auto-injects `tenant_id` into every CRUD and RPC call
- Data is fully isolated — each bot only sees its own data
- Global broadcasts are the only cross-tenant feature (uses explicit bypass)

## Testing

```bash
uv run pytest
```

Tests cover: Confluence pipeline (HTML parsing, chunking, section extraction, hashing, tree rendering), DM command parsing, circuit breaker logic, query rewriting, Slack connectivity, and Supabase connectivity.

## Architectural Patterns

| Pattern | Description |
|---|---|
| **Content hashing** | SHA-256 change detection — skip re-processing unchanged threads/pages |
| **Batch embedding** | Multiple texts embedded in one API call (configurable batch size) |
| **Circuit breakers** | Separate breakers for DB and LLM; auto-recover after timeout; throttled degradation notices |
| **Debounced ingestion** | Thread ingestion waits for quiet period (default 5 min) before processing |
| **Streaming responses** | LLM tokens streamed to Slack via progressive message updates (~1.5s intervals) |
| **Lazy singletons** | Settings, DB client, HTTP clients initialized once via `lru_cache` or module-level guards |
| **Retry with backoff** | DB operations retry 3x with exponential backoff on transient errors |
| **Conversation compression** | When thread history exceeds token limit, older messages are LLM-summarized |
| **Source citation** | LLM outputs `SOURCES_USED: 1, 3` which is parsed to show only cited sources |
| **Table-aware chunking** | Tables split per-row for search precision; reconstructed at query time via neighbor expansion |
