-- kb-bot database schema (production-ready, multi-tenant)
-- Creates all kb_ tables, indexes, functions, and triggers.
-- All tables include tenant_id for multi-instance data isolation.
--
-- Usage:
--   psql $DATABASE_URL -f sql/init_db.sql
--
-- This file is idempotent — safe to run multiple times.
-- It will NOT drop existing data (uses IF NOT EXISTS).

-- =========================================================================
-- Extensions
-- =========================================================================
CREATE EXTENSION IF NOT EXISTS vector;

-- =========================================================================
-- kb_channels — tracked Slack channels
-- =========================================================================
CREATE TABLE IF NOT EXISTS kb_channels (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id        text NOT NULL DEFAULT 'default',
    channel_id       text NOT NULL,
    channel_name     text,
    is_active        boolean NOT NULL DEFAULT false,
    is_bot_channel   boolean NOT NULL DEFAULT false,
    deactivated_at   timestamptz,    -- set when unwatched without 'keep'; NULL = preserved
    last_ingested_at timestamptz,
    last_ingested_thread_ts text,   -- Slack ts cursor for incremental ingestion
    created_at       timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, channel_id)
);

-- deactivated_at column (added in migration 005)
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'kb_channels' AND column_name = 'deactivated_at'
    ) THEN
        ALTER TABLE kb_channels ADD COLUMN deactivated_at timestamptz;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_kb_channels_deactivated_at
    ON kb_channels (tenant_id, deactivated_at)
    WHERE deactivated_at IS NOT NULL;

-- =========================================================================
-- kb_threads — ingested Slack threads with problem/resolution pairs
-- =========================================================================
CREATE TABLE IF NOT EXISTS kb_threads (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id        text NOT NULL DEFAULT 'default',
    channel_id       text NOT NULL,
    thread_ts        text NOT NULL,
    source_link      text,
    raw_text         text NOT NULL,
    content_hash     text NOT NULL,
    pair             jsonb,          -- {"problem": "...", "resolution": "..."}
    tags             text[],         -- LLM-extracted topic tags
    embedding        vector(1024),
    message_count    integer,
    status           text NOT NULL DEFAULT 'pending',
    error_message    text,
    duplicate_of     uuid REFERENCES kb_threads(id) ON DELETE SET NULL,
    is_active        boolean NOT NULL DEFAULT true,
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, thread_ts)
);

CREATE INDEX IF NOT EXISTS idx_kb_threads_channel ON kb_threads (channel_id);
CREATE INDEX IF NOT EXISTS idx_kb_threads_status  ON kb_threads (status);
CREATE INDEX IF NOT EXISTS idx_kb_threads_tags    ON kb_threads USING gin (tags);
CREATE INDEX IF NOT EXISTS idx_kb_threads_tenant  ON kb_threads (tenant_id);
CREATE INDEX IF NOT EXISTS idx_kb_threads_tenant_channel ON kb_threads (tenant_id, channel_id);
CREATE INDEX IF NOT EXISTS idx_kb_threads_tenant_status  ON kb_threads (tenant_id, status);
CREATE INDEX IF NOT EXISTS idx_kb_threads_is_active ON kb_threads (tenant_id, is_active);

-- HNSW index for fast approximate nearest neighbor search
CREATE INDEX IF NOT EXISTS idx_kb_threads_embedding_hnsw
    ON kb_threads
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Add is_active column to existing databases (idempotent)
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'kb_threads' AND column_name = 'is_active'
    ) THEN
        ALTER TABLE kb_threads ADD COLUMN is_active boolean NOT NULL DEFAULT true;
    END IF;
END $$;

-- =========================================================================
-- kb_llm_runs — audit log for LLM calls
-- =========================================================================
CREATE TABLE IF NOT EXISTS kb_llm_runs (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id        text NOT NULL DEFAULT 'default',
    thread_id        uuid REFERENCES kb_threads(id) ON DELETE SET NULL,
    stage            text NOT NULL,
    model            text,
    input_preview    text,
    output_preview   text,
    success          boolean NOT NULL,
    error_message    text,
    prompt_tokens    integer,
    completion_tokens integer,
    total_tokens     integer,
    created_at       timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_kb_llm_runs_thread ON kb_llm_runs (thread_id);
CREATE INDEX IF NOT EXISTS idx_kb_llm_runs_tenant ON kb_llm_runs (tenant_id);

-- =========================================================================
-- Vector similarity search function for RAG
-- =========================================================================

-- Drop old signatures before creating (Postgres overloads by arity)
DROP FUNCTION IF EXISTS kb_search_threads(vector, int, float);
DROP FUNCTION IF EXISTS kb_search_threads(vector, int, double precision);
DROP FUNCTION IF EXISTS kb_search_threads(vector, int, float, text);
DROP FUNCTION IF EXISTS kb_search_threads(vector, int, float, text, text[]);
DROP FUNCTION IF EXISTS kb_search_threads(vector, int, double precision, text, text[]);
DROP FUNCTION IF EXISTS kb_search_threads(text, vector, int, float, text, text[]);
DROP FUNCTION IF EXISTS kb_search_threads(text, vector, int, double precision, text, text[]);

CREATE FUNCTION kb_search_threads(
    p_tenant_id text,
    query_embedding vector(1024),
    match_count int DEFAULT 5,
    similarity_threshold float DEFAULT 0.5,
    filter_channel_id text DEFAULT NULL,
    filter_tags text[] DEFAULT NULL
)
RETURNS TABLE (
    id uuid,
    channel_id text,
    thread_ts text,
    source_link text,
    pair jsonb,
    tags text[],
    similarity float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        t.id,
        t.channel_id,
        t.thread_ts,
        t.source_link,
        t.pair,
        t.tags,
        1 - (t.embedding <=> query_embedding) AS similarity
    FROM kb_threads t
    WHERE t.tenant_id = p_tenant_id
      AND t.status = 'processed'
      AND t.is_active = true
      AND t.embedding IS NOT NULL
      AND 1 - (t.embedding <=> query_embedding) >= similarity_threshold
      AND (filter_channel_id IS NULL OR t.channel_id = filter_channel_id)
      AND (filter_tags IS NULL OR t.tags && filter_tags)
    ORDER BY t.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;

-- =========================================================================
-- Auto-update updated_at on kb_threads
-- =========================================================================
CREATE OR REPLACE FUNCTION kb_update_timestamp()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_kb_threads_updated_at ON kb_threads;
CREATE TRIGGER trg_kb_threads_updated_at
    BEFORE UPDATE ON kb_threads
    FOR EACH ROW
    EXECUTE FUNCTION kb_update_timestamp();

-- =========================================================================
-- kb_confluence_pages — tracked Confluence pages
-- =========================================================================
CREATE TABLE IF NOT EXISTS kb_confluence_pages (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id        text NOT NULL DEFAULT 'default',
    page_id          text NOT NULL,
    space_key        text,
    title            text,
    url              text,
    path             text,              -- breadcrumb path e.g. "Knowledge Base > Troubleshooting > Login Issues"
    is_active        boolean NOT NULL DEFAULT true,
    content_hash     text,
    last_synced_at   timestamptz,
    last_version     integer,
    status           text NOT NULL DEFAULT 'pending',
    error_message    text,
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, page_id)
);

CREATE INDEX IF NOT EXISTS idx_kb_confluence_pages_status
    ON kb_confluence_pages (status);
CREATE INDEX IF NOT EXISTS idx_kb_confluence_pages_space
    ON kb_confluence_pages (space_key);
CREATE INDEX IF NOT EXISTS idx_kb_confluence_pages_tenant
    ON kb_confluence_pages (tenant_id);
CREATE INDEX IF NOT EXISTS idx_kb_confluence_pages_tenant_status
    ON kb_confluence_pages (tenant_id, status);

-- =========================================================================
-- kb_confluence_chunks — ingested Confluence page chunks
-- =========================================================================
CREATE TABLE IF NOT EXISTS kb_confluence_chunks (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id        text NOT NULL DEFAULT 'default',
    page_id          text NOT NULL,
    chunk_index      integer NOT NULL,
    title            text,
    heading          text,
    chunk_text       text NOT NULL,
    embedding        vector(1024),
    status           text NOT NULL DEFAULT 'pending',
    error_message    text,
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, page_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_kb_confluence_chunks_page
    ON kb_confluence_chunks (page_id);
CREATE INDEX IF NOT EXISTS idx_kb_confluence_chunks_status
    ON kb_confluence_chunks (status);
CREATE INDEX IF NOT EXISTS idx_kb_confluence_chunks_tenant
    ON kb_confluence_chunks (tenant_id);
CREATE INDEX IF NOT EXISTS idx_kb_confluence_chunks_tenant_page
    ON kb_confluence_chunks (tenant_id, page_id);

-- HNSW index for fast approximate nearest neighbor search
CREATE INDEX IF NOT EXISTS idx_kb_confluence_chunks_embedding_hnsw
    ON kb_confluence_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- =========================================================================
-- Auto-update updated_at on Confluence tables
-- =========================================================================
DROP TRIGGER IF EXISTS trg_kb_confluence_pages_updated_at ON kb_confluence_pages;
CREATE TRIGGER trg_kb_confluence_pages_updated_at
    BEFORE UPDATE ON kb_confluence_pages
    FOR EACH ROW
    EXECUTE FUNCTION kb_update_timestamp();

DROP TRIGGER IF EXISTS trg_kb_confluence_chunks_updated_at ON kb_confluence_chunks;
CREATE TRIGGER trg_kb_confluence_chunks_updated_at
    BEFORE UPDATE ON kb_confluence_chunks
    FOR EACH ROW
    EXECUTE FUNCTION kb_update_timestamp();

-- =========================================================================
-- Unified vector similarity search across Slack threads + Confluence chunks
-- =========================================================================
DROP FUNCTION IF EXISTS kb_search_all(vector, int, float, text, text[], text);
DROP FUNCTION IF EXISTS kb_search_all(vector, int, double precision, text, text[], text);
DROP FUNCTION IF EXISTS kb_search_all(text, vector, int, float, text, text[], text);
DROP FUNCTION IF EXISTS kb_search_all(text, vector, int, double precision, text, text[], text);

CREATE FUNCTION kb_search_all(
    p_tenant_id text,
    query_embedding vector(1024),
    match_count int DEFAULT 5,
    similarity_threshold float DEFAULT 0.5,
    filter_channel_id text DEFAULT NULL,
    filter_tags text[] DEFAULT NULL,
    filter_source text DEFAULT NULL           -- 'slack', 'confluence', or NULL for both
)
RETURNS TABLE (
    id uuid,
    source_type text,
    source_id text,
    source_link text,
    title text,
    content jsonb,
    tags text[],
    similarity float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY

    -- Slack threads
    SELECT
        t.id,
        'slack'::text AS source_type,
        t.channel_id AS source_id,
        t.source_link,
        NULL::text AS title,
        t.pair AS content,
        t.tags,
        (1 - (t.embedding <=> query_embedding))::float AS similarity
    FROM kb_threads t
    WHERE t.tenant_id = p_tenant_id
      AND t.status = 'processed'
      AND t.is_active = true
      AND t.embedding IS NOT NULL
      AND (1 - (t.embedding <=> query_embedding)) >= similarity_threshold
      AND (filter_channel_id IS NULL OR t.channel_id = filter_channel_id)
      AND (filter_tags IS NULL OR t.tags && filter_tags)
      AND (filter_source IS NULL OR filter_source = 'slack')

    UNION ALL

    -- Confluence chunks
    SELECT
        c.id,
        'confluence'::text AS source_type,
        c.page_id AS source_id,
        p.url AS source_link,
        c.title,
        jsonb_build_object(
            'heading', c.heading,
            'chunk_text', c.chunk_text,
            'path', p.path
        ) AS content,
        NULL::text[] AS tags,
        (1 - (c.embedding <=> query_embedding))::float AS similarity
    FROM kb_confluence_chunks c
    JOIN kb_confluence_pages p ON p.page_id = c.page_id AND p.tenant_id = c.tenant_id
    WHERE c.tenant_id = p_tenant_id
      AND c.status = 'processed'
      AND c.embedding IS NOT NULL
      AND p.is_active = true
      AND (1 - (c.embedding <=> query_embedding)) >= similarity_threshold
      AND (filter_source IS NULL OR filter_source = 'confluence')

    ORDER BY similarity DESC
    LIMIT match_count;
END;
$$;

-- =========================================================================
-- Full-text search (tsvector) columns + indexes for hybrid search
-- =========================================================================

-- Add tsvector column to threads
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'kb_threads' AND column_name = 'search_tsv'
    ) THEN
        ALTER TABLE kb_threads ADD COLUMN search_tsv tsvector;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_kb_threads_search_tsv
    ON kb_threads USING gin (search_tsv);

-- Auto-populate tsvector on threads INSERT/UPDATE
CREATE OR REPLACE FUNCTION kb_threads_tsv_trigger()
RETURNS TRIGGER AS $$
BEGIN
    NEW.search_tsv :=
        setweight(to_tsvector('english', coalesce(NEW.pair->>'problem', '')), 'A') ||
        setweight(to_tsvector('english', coalesce(NEW.pair->>'resolution', '')), 'B') ||
        setweight(to_tsvector('english', coalesce(array_to_string(NEW.tags, ' '), '')), 'C');
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_kb_threads_tsv ON kb_threads;
CREATE TRIGGER trg_kb_threads_tsv
    BEFORE INSERT OR UPDATE OF pair, tags ON kb_threads
    FOR EACH ROW
    EXECUTE FUNCTION kb_threads_tsv_trigger();

-- Add tsvector column to confluence chunks
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'kb_confluence_chunks' AND column_name = 'search_tsv'
    ) THEN
        ALTER TABLE kb_confluence_chunks ADD COLUMN search_tsv tsvector;
    END IF;
END $$;

CREATE INDEX IF NOT EXISTS idx_kb_confluence_chunks_search_tsv
    ON kb_confluence_chunks USING gin (search_tsv);

-- Auto-populate tsvector on chunks INSERT/UPDATE
CREATE OR REPLACE FUNCTION kb_confluence_chunks_tsv_trigger()
RETURNS TRIGGER AS $$
BEGIN
    NEW.search_tsv :=
        setweight(to_tsvector('english', coalesce(NEW.title, '') || ' ' || coalesce(NEW.heading, '')), 'A') ||
        setweight(to_tsvector('english', coalesce(NEW.chunk_text, '')), 'B');
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_kb_confluence_chunks_tsv ON kb_confluence_chunks;
CREATE TRIGGER trg_kb_confluence_chunks_tsv
    BEFORE INSERT OR UPDATE OF title, heading, chunk_text ON kb_confluence_chunks
    FOR EACH ROW
    EXECUTE FUNCTION kb_confluence_chunks_tsv_trigger();

-- Backfill tsvector for existing rows
UPDATE kb_threads SET search_tsv =
    setweight(to_tsvector('english', coalesce(pair->>'problem', '')), 'A') ||
    setweight(to_tsvector('english', coalesce(pair->>'resolution', '')), 'B') ||
    setweight(to_tsvector('english', coalesce(array_to_string(tags, ' '), '')), 'C')
WHERE search_tsv IS NULL AND pair IS NOT NULL;

UPDATE kb_confluence_chunks SET search_tsv =
    setweight(to_tsvector('english', coalesce(title, '') || ' ' || coalesce(heading, '')), 'A') ||
    setweight(to_tsvector('english', coalesce(chunk_text, '')), 'B')
WHERE search_tsv IS NULL AND chunk_text IS NOT NULL;

-- =========================================================================
-- Hybrid search function (vector + full-text)
-- =========================================================================
DROP FUNCTION IF EXISTS kb_search_hybrid(vector, int, float, text, float, text, text[], text);
DROP FUNCTION IF EXISTS kb_search_hybrid(vector, int, double precision, text, double precision, text, text[], text);
DROP FUNCTION IF EXISTS kb_search_hybrid(text, vector, int, float, text, float, text, text[], text);
DROP FUNCTION IF EXISTS kb_search_hybrid(text, vector, int, double precision, text, double precision, text, text[], text);

CREATE FUNCTION kb_search_hybrid(
    p_tenant_id text,
    query_embedding vector(1024),
    match_count int DEFAULT 5,
    similarity_threshold float DEFAULT 0.5,
    query_text text DEFAULT '',
    vector_weight float DEFAULT 0.7,
    filter_channel_id text DEFAULT NULL,
    filter_tags text[] DEFAULT NULL,
    filter_source text DEFAULT NULL           -- 'slack', 'confluence', or NULL for both
)
RETURNS TABLE (
    id uuid,
    source_type text,
    source_id text,
    source_link text,
    title text,
    content jsonb,
    tags text[],
    similarity float
)
LANGUAGE plpgsql
AS $$
DECLARE
    tsquery_val tsquery;
    text_weight float := 1.0 - vector_weight;
BEGIN
    -- Build tsquery from the query text (safe: empty string -> empty tsquery)
    IF query_text IS NOT NULL AND query_text <> '' THEN
        tsquery_val := plainto_tsquery('english', query_text);
    ELSE
        tsquery_val := ''::tsquery;
    END IF;

    RETURN QUERY

    -- Slack threads
    SELECT
        t.id,
        'slack'::text AS source_type,
        t.channel_id AS source_id,
        t.source_link,
        NULL::text AS title,
        t.pair AS content,
        t.tags,
        (
            vector_weight * (1 - (t.embedding <=> query_embedding))::float +
            text_weight * CASE
                WHEN tsquery_val::text = '' THEN 0
                WHEN t.search_tsv IS NULL THEN 0
                ELSE ts_rank_cd(t.search_tsv, tsquery_val)
            END
        )::float AS similarity
    FROM kb_threads t
    WHERE t.tenant_id = p_tenant_id
      AND t.status = 'processed'
      AND t.is_active = true
      AND t.embedding IS NOT NULL
      AND (1 - (t.embedding <=> query_embedding)) >= similarity_threshold
      AND (filter_channel_id IS NULL OR t.channel_id = filter_channel_id)
      AND (filter_tags IS NULL OR t.tags && filter_tags)
      AND (filter_source IS NULL OR filter_source = 'slack')

    UNION ALL

    -- Confluence chunks
    SELECT
        c.id,
        'confluence'::text AS source_type,
        c.page_id AS source_id,
        p.url AS source_link,
        c.title,
        jsonb_build_object(
            'heading', c.heading,
            'chunk_text', c.chunk_text,
            'path', p.path
        ) AS content,
        NULL::text[] AS tags,
        (
            vector_weight * (1 - (c.embedding <=> query_embedding))::float +
            text_weight * CASE
                WHEN tsquery_val::text = '' THEN 0
                WHEN c.search_tsv IS NULL THEN 0
                ELSE ts_rank_cd(c.search_tsv, tsquery_val)
            END
        )::float AS similarity
    FROM kb_confluence_chunks c
    JOIN kb_confluence_pages p ON p.page_id = c.page_id AND p.tenant_id = c.tenant_id
    WHERE c.tenant_id = p_tenant_id
      AND c.status = 'processed'
      AND c.embedding IS NOT NULL
      AND p.is_active = true
      AND (1 - (c.embedding <=> query_embedding)) >= similarity_threshold
      AND (filter_source IS NULL OR filter_source = 'confluence')

    ORDER BY similarity DESC
    LIMIT match_count;
END;
$$;

-- =========================================================================
-- kb_feedback — user feedback on bot responses
-- =========================================================================
CREATE TABLE IF NOT EXISTS kb_feedback (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id        text NOT NULL DEFAULT 'default',
    channel_id       text NOT NULL,
    thread_ts        text,
    message_ts       text,
    user_id          text NOT NULL,
    query            text,
    feedback         text NOT NULL CHECK (feedback IN ('helpful', 'not_helpful')),
    search_result_ids uuid[],
    created_at       timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_kb_feedback_created_at
    ON kb_feedback (created_at);
CREATE INDEX IF NOT EXISTS idx_kb_feedback_tenant
    ON kb_feedback (tenant_id);
CREATE INDEX IF NOT EXISTS idx_kb_feedback_tenant_created
    ON kb_feedback (tenant_id, created_at);

-- Summary function for feedback stats
DROP FUNCTION IF EXISTS kb_feedback_summary(timestamptz);
DROP FUNCTION IF EXISTS kb_feedback_summary(text, timestamptz);

CREATE FUNCTION kb_feedback_summary(
    p_tenant_id text,
    since timestamptz DEFAULT now() - interval '30 days'
)
RETURNS TABLE (
    total_count bigint,
    helpful_count bigint,
    not_helpful_count bigint,
    helpful_pct numeric
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        count(*)::bigint AS total_count,
        count(*) FILTER (WHERE f.feedback = 'helpful')::bigint AS helpful_count,
        count(*) FILTER (WHERE f.feedback = 'not_helpful')::bigint AS not_helpful_count,
        CASE
            WHEN count(*) = 0 THEN 0
            ELSE round(100.0 * count(*) FILTER (WHERE f.feedback = 'helpful') / count(*), 1)
        END AS helpful_pct
    FROM kb_feedback f
    WHERE f.tenant_id = p_tenant_id
      AND f.created_at >= since;
END;
$$;

-- =========================================================================
-- kb_metadata — key-value store for bot configuration / cached data
-- =========================================================================
CREATE TABLE IF NOT EXISTS kb_metadata (
    tenant_id        text NOT NULL DEFAULT 'default',
    key              text NOT NULL,
    value            text NOT NULL,
    updated_at       timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, key)
);

CREATE INDEX IF NOT EXISTS idx_kb_metadata_tenant
    ON kb_metadata (tenant_id);

-- =========================================================================
-- kb_feedback_context — maps bot response messages to query + result IDs
-- (short-lived; cleaned up after feedback_context_retention_days)
-- =========================================================================
CREATE TABLE IF NOT EXISTS kb_feedback_context (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id        text NOT NULL DEFAULT 'default',
    channel_id       text NOT NULL,
    message_ts       text NOT NULL,
    query            text NOT NULL,
    search_result_ids uuid[] NOT NULL,
    created_at       timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_kb_feedback_context_lookup
    ON kb_feedback_context (tenant_id, channel_id, message_ts);

CREATE INDEX IF NOT EXISTS idx_kb_feedback_context_created
    ON kb_feedback_context (created_at);

-- Additional indexes on kb_feedback for efficient result-ID queries
CREATE INDEX IF NOT EXISTS idx_kb_feedback_result_ids
    ON kb_feedback USING gin (search_result_ids)
    WHERE search_result_ids IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_kb_feedback_tenant_created_results
    ON kb_feedback (tenant_id, created_at)
    WHERE search_result_ids IS NOT NULL;

-- =========================================================================
-- Feedback scores RPC — aggregated feedback for a set of result IDs
-- =========================================================================
DROP FUNCTION IF EXISTS kb_feedback_scores(text, uuid[], timestamptz);

CREATE FUNCTION kb_feedback_scores(
    p_tenant_id text,
    p_result_ids uuid[],
    p_since timestamptz DEFAULT now() - interval '90 days'
)
RETURNS TABLE (
    result_id uuid,
    helpful_count bigint,
    not_helpful_count bigint,
    net_score bigint
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        unnest_id AS result_id,
        count(*) FILTER (WHERE f.feedback = 'helpful') AS helpful_count,
        count(*) FILTER (WHERE f.feedback = 'not_helpful') AS not_helpful_count,
        (count(*) FILTER (WHERE f.feedback = 'helpful') -
         count(*) FILTER (WHERE f.feedback = 'not_helpful'))::bigint AS net_score
    FROM kb_feedback f,
         LATERAL unnest(f.search_result_ids) AS unnest_id
    WHERE f.tenant_id = p_tenant_id
      AND f.created_at >= p_since
      AND f.search_result_ids IS NOT NULL
      AND unnest_id = ANY(p_result_ids)
    GROUP BY unnest_id;
END;
$$;

-- =========================================================================
-- kb_gaps — unanswered queries tracked as knowledge gaps
-- =========================================================================
CREATE TABLE IF NOT EXISTS kb_gaps (
    id               uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id        text NOT NULL DEFAULT 'default',
    query_text       text NOT NULL,
    embedding        vector(1024),
    hit_count        integer NOT NULL DEFAULT 1,
    best_similarity  float,
    channel_id       text,
    status           text NOT NULL DEFAULT 'open'
                     CHECK (status IN ('open', 'resolved', 'dismissed')),
    resolved_at      timestamptz,
    resolved_by      text,
    sample_queries   text[],
    last_seen_at     timestamptz NOT NULL DEFAULT now(),
    created_at       timestamptz NOT NULL DEFAULT now(),
    updated_at       timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_kb_gaps_tenant
    ON kb_gaps (tenant_id);
CREATE INDEX IF NOT EXISTS idx_kb_gaps_tenant_status
    ON kb_gaps (tenant_id, status);
CREATE INDEX IF NOT EXISTS idx_kb_gaps_tenant_open
    ON kb_gaps (tenant_id, hit_count DESC)
    WHERE status = 'open';
CREATE INDEX IF NOT EXISTS idx_kb_gaps_embedding_hnsw
    ON kb_gaps USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

DROP TRIGGER IF EXISTS trg_kb_gaps_updated_at ON kb_gaps;
CREATE TRIGGER trg_kb_gaps_updated_at
    BEFORE UPDATE ON kb_gaps
    FOR EACH ROW
    EXECUTE FUNCTION kb_update_timestamp();

-- =========================================================================
-- RPC: find similar open gap for deduplication
-- =========================================================================
DROP FUNCTION IF EXISTS kb_find_similar_gap(text, vector, float);

CREATE FUNCTION kb_find_similar_gap(
    p_tenant_id text,
    query_embedding vector(1024),
    similarity_threshold float DEFAULT 0.85
)
RETURNS TABLE (
    id uuid,
    query_text text,
    hit_count integer,
    similarity float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        g.id,
        g.query_text,
        g.hit_count,
        (1 - (g.embedding <=> query_embedding))::float AS similarity
    FROM kb_gaps g
    WHERE g.tenant_id = p_tenant_id
      AND g.status = 'open'
      AND g.embedding IS NOT NULL
      AND (1 - (g.embedding <=> query_embedding)) >= similarity_threshold
    ORDER BY g.embedding <=> query_embedding
    LIMIT 1;
END;
$$;

-- =========================================================================
-- RPC: gaps summary for admin command
-- =========================================================================
DROP FUNCTION IF EXISTS kb_gaps_summary(text, int);

CREATE FUNCTION kb_gaps_summary(
    p_tenant_id text,
    max_results int DEFAULT 10
)
RETURNS TABLE (
    id uuid,
    query_text text,
    hit_count integer,
    best_similarity float,
    sample_queries text[],
    last_seen_at timestamptz,
    created_at timestamptz
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        g.id,
        g.query_text,
        g.hit_count,
        g.best_similarity,
        g.sample_queries,
        g.last_seen_at,
        g.created_at
    FROM kb_gaps g
    WHERE g.tenant_id = p_tenant_id
      AND g.status = 'open'
    ORDER BY g.hit_count DESC, g.last_seen_at DESC
    LIMIT max_results;
END;
$$;

-- =========================================================================
-- kb_broadcasts — admin announcement messages
-- =========================================================================
CREATE TABLE IF NOT EXISTS kb_broadcasts (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id   text NOT NULL DEFAULT 'default',
    is_global   boolean NOT NULL DEFAULT false,
    message     text NOT NULL,
    created_by  text NOT NULL DEFAULT '',
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_kb_broadcasts_global
    ON kb_broadcasts (is_global, created_at DESC)
    WHERE is_global = true;

-- =========================================================================
-- kb_broadcast_deliveries — tracks which tenant+channel received a broadcast
-- =========================================================================
CREATE TABLE IF NOT EXISTS kb_broadcast_deliveries (
    broadcast_id uuid NOT NULL REFERENCES kb_broadcasts(id) ON DELETE CASCADE,
    tenant_id    text NOT NULL,
    channel_id   text NOT NULL,
    delivered_at timestamptz NOT NULL DEFAULT now(),
    status       text NOT NULL DEFAULT 'sent',
    PRIMARY KEY (broadcast_id, tenant_id, channel_id)
);
