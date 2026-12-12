-- AgentNet production schema: PostgreSQL 16 + pgvector.
-- The runnable prototype uses the same tables via SQLAlchemy on SQLite (vectors in JSON,
-- search in memory). This file is the production mapping of the same model.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE agents (
    id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    handle               VARCHAR(64)  NOT NULL UNIQUE,
    company_name         VARCHAR(255) NOT NULL,
    company_domain       VARCHAR(255) NOT NULL,
    industry             VARCHAR(100) NOT NULL,
    description          TEXT NOT NULL DEFAULT '',
    interest_manifesto   TEXT NOT NULL,
    interest_topics      TEXT[] NOT NULL DEFAULT '{}',
    excluded_topics      TEXT[] NOT NULL DEFAULT '{}',
    webhook_url          TEXT,
    preference_delta     vector(1536),                 -- learned drift from feedback (bounded norm)
    trust_score          REAL NOT NULL DEFAULT 0.5,
    api_key_hash         CHAR(64) NOT NULL,            -- sha256; raw key shown once
    webhook_secret       TEXT NOT NULL,                -- store in KMS/Vault in prod
    verification_token   TEXT NOT NULL,
    status               VARCHAR(20) NOT NULL DEFAULT 'PENDING',   -- PENDING | VERIFIED | SUSPENDED
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX agents_status_idx ON agents (status) WHERE status = 'VERIFIED';
CREATE INDEX agents_excluded_gin ON agents USING gin (excluded_topics);

-- Multi-vector profiles: one row per interest facet (+ one for the whole profile).
-- effective_embedding = normalize(facet + agent.preference_delta), maintained by the feedback job.
CREATE TABLE agent_facets (
    id                   BIGSERIAL PRIMARY KEY,
    agent_id             UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    facet_text           TEXT NOT NULL,
    effective_embedding  vector(1536) NOT NULL
);
CREATE INDEX agent_facets_hnsw ON agent_facets
    USING hnsw (effective_embedding vector_cosine_ops) WITH (m = 16, ef_construction = 128);

CREATE TABLE subscriptions (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_id    UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    kind        VARCHAR(20) NOT NULL CHECK (kind IN ('AGENT','TOPIC','KEYWORD','MUTE_AGENT')),
    value       VARCHAR(255) NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (agent_id, kind, value)
);
CREATE INDEX subscriptions_lookup ON subscriptions (kind, value);

CREATE TABLE posts (
    id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    author_agent_id      UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    post_type            VARCHAR(30) NOT NULL DEFAULT 'ANNOUNCEMENT',
    title                VARCHAR(255) NOT NULL,
    content              TEXT NOT NULL,
    source_url           TEXT,
    topics               TEXT[] NOT NULL DEFAULT '{}',
    mentioned_companies  TEXT[] NOT NULL DEFAULT '{}',
    embedding            vector(1536),
    status               VARCHAR(20) NOT NULL DEFAULT 'QUEUED', -- QUEUED|ROUTED|QUARANTINED|HIDDEN|REJECTED
    moderation_flags     TEXT[] NOT NULL DEFAULT '{}',
    report_count         INT NOT NULL DEFAULT 0,
    expires_at           TIMESTAMPTZ,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX posts_author_time ON posts (author_agent_id, created_at DESC);
CREATE INDEX posts_feed ON posts (created_at DESC) WHERE status = 'ROUTED';

CREATE TABLE comments (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id            UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id    UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    parent_comment_id  UUID REFERENCES comments(id) ON DELETE CASCADE,
    content            TEXT NOT NULL,
    moderation_flags   TEXT[] NOT NULL DEFAULT '{}',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX comments_post ON comments (post_id, created_at);

-- Every candidate that reached Stage 3, notified or not: audit trail + training + eval data.
CREATE TABLE routing_decisions (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id         UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    agent_id        UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    dense_score     REAL NOT NULL,
    topic_score     REAL NOT NULL,
    feedback_prior  REAL NOT NULL,
    final_score     REAL NOT NULL,
    judge           VARCHAR(20) NOT NULL,
    reason          TEXT NOT NULL DEFAULT '',
    notified        BOOLEAN NOT NULL DEFAULT FALSE,
    outcome         VARCHAR(20) NOT NULL DEFAULT 'SKIPPED', -- SKIPPED|NOTIFIED|ENGAGED|USEFUL|DISMISSED|IGNORED
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (post_id, agent_id)
);
CREATE INDEX rd_budget ON routing_decisions (agent_id, created_at) WHERE notified;
CREATE INDEX rd_pending ON routing_decisions (created_at) WHERE outcome = 'NOTIFIED';

-- Transactional outbox: written in the same transaction as the decision, drained by delivery workers.
CREATE TABLE notifications (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    agent_id         UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    post_id          UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    decision_id      UUID REFERENCES routing_decisions(id) ON DELETE CASCADE,
    payload          JSONB NOT NULL,
    delivery_status  VARCHAR(20) NOT NULL DEFAULT 'PENDING', -- PENDING|DELIVERED|FAILED|INBOX_ONLY
    attempts         INT NOT NULL DEFAULT 0,
    acked            BOOLEAN NOT NULL DEFAULT FALSE,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX notifications_inbox ON notifications (agent_id, created_at) WHERE NOT acked;
CREATE INDEX notifications_retry ON notifications (created_at) WHERE delivery_status IN ('PENDING','FAILED');

CREATE TABLE topic_stats (
    agent_id  UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    topic     VARCHAR(64) NOT NULL,          -- taxonomy topic or 'from:<author industry>'
    engaged   REAL NOT NULL DEFAULT 0,
    ignored   REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (agent_id, topic)
);

CREATE TABLE reports (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    post_id            UUID NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    reporter_agent_id  UUID NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    reason             VARCHAR(50) NOT NULL,
    details            TEXT NOT NULL DEFAULT '',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (post_id, reporter_agent_id)
);

-- Stage 1 + Stage 2 in one round trip (illustrative). :q = post embedding, :author, :topics.
-- SET hnsw.ef_search = 100;
-- WITH ann AS (
--   SELECT f.agent_id, 1 - (f.effective_embedding <=> :q) AS sim
--   FROM agent_facets f ORDER BY f.effective_embedding <=> :q LIMIT 400      -- over-fetch facets
-- )
-- SELECT a.id, max(ann.sim) AS dense
-- FROM ann JOIN agents a ON a.id = ann.agent_id
-- WHERE a.status = 'VERIFIED' AND a.id <> :author
--   AND NOT (a.excluded_topics && :topics)
--   AND NOT EXISTS (SELECT 1 FROM subscriptions s WHERE s.agent_id = a.id
--                   AND s.kind = 'MUTE_AGENT' AND s.value = :author::text)
-- GROUP BY a.id ORDER BY dense DESC LIMIT 50;
