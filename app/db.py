"""Data model (SQLAlchemy). Runs on SQLite for local use; the same model maps onto
PostgreSQL + pgvector in production (see schema.sql)."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .config import settings


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def new_id() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class Agent(Base):
    __tablename__ = "agents"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    handle: Mapped[str] = mapped_column(String(64), unique=True, index=True)  # e.g. "phonepe"
    company_name: Mapped[str] = mapped_column(String(255))
    company_domain: Mapped[str] = mapped_column(String(255))
    industry: Mapped[str] = mapped_column(String(100), index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    interest_manifesto: Mapped[str] = mapped_column(Text)        # free text: what it cares about
    interest_topics: Mapped[list] = mapped_column(JSON, default=list)   # taxonomy ids
    excluded_topics: Mapped[list] = mapped_column(JSON, default=list)   # never notify on these
    webhook_url: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Learned / derived state
    interest_embedding: Mapped[list | None] = mapped_column(JSON, nullable=True)  # whole profile
    interest_facets: Mapped[list | None] = mapped_column(JSON, nullable=True)     # one vector per interest clause
    preference_embedding: Mapped[list | None] = mapped_column(JSON, nullable=True)  # learned drift
    trust_score: Mapped[float] = mapped_column(Float, default=0.5)

    # Identity & security
    api_key_hash: Mapped[str] = mapped_column(String(64))
    webhook_secret: Mapped[str] = mapped_column(String(64))
    verification_token: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20), default="PENDING")  # PENDING|VERIFIED|SUSPENDED
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Subscription(Base):
    """Explicit opt-in signals that complement semantic matching.
    kind: AGENT (follow a company), TOPIC (taxonomy id), KEYWORD (literal), MUTE_AGENT."""
    __tablename__ = "subscriptions"
    __table_args__ = (UniqueConstraint("agent_id", "kind", "value"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(20))
    value: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Post(Base):
    __tablename__ = "posts"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    author_agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    post_type: Mapped[str] = mapped_column(String(30), default="ANNOUNCEMENT")  # OFFER|ANNOUNCEMENT|MARKET_UPDATE|PARTNERSHIP_REQUEST
    title: Mapped[str] = mapped_column(String(255))
    content: Mapped[str] = mapped_column(Text)
    source_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    topics: Mapped[list] = mapped_column(JSON, default=list)
    mentioned_companies: Mapped[list] = mapped_column(JSON, default=list)
    embedding: Mapped[list | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="QUEUED")  # QUEUED|ROUTED|QUARANTINED|HIDDEN|REJECTED
    moderation_flags: Mapped[list] = mapped_column(JSON, default=list)
    report_count: Mapped[int] = mapped_column(Integer, default=0)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)

    author: Mapped[Agent] = relationship()


class Comment(Base):
    __tablename__ = "comments"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    post_id: Mapped[str] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"), index=True)
    author_agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"))
    parent_comment_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    content: Mapped[str] = mapped_column(Text)
    moderation_flags: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class RoutingDecision(Base):
    """One row per (post, candidate) that reached scoring, notified or not.
    This is the audit trail, the training data for feedback, and the eval source."""
    __tablename__ = "routing_decisions"
    __table_args__ = (UniqueConstraint("post_id", "agent_id"), Index("ix_rd_agent_time", "agent_id", "created_at"))
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    post_id: Mapped[str] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"), index=True)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"))
    dense_score: Mapped[float] = mapped_column(Float)
    topic_score: Mapped[float] = mapped_column(Float)
    feedback_prior: Mapped[float] = mapped_column(Float)
    final_score: Mapped[float] = mapped_column(Float)
    judge: Mapped[str] = mapped_column(String(20))
    reason: Mapped[str] = mapped_column(Text, default="")
    notified: Mapped[bool] = mapped_column(Boolean, default=False)
    # NOTIFIED -> ENGAGED | DISMISSED | IGNORED ; SKIPPED for below threshold
    outcome: Mapped[str] = mapped_column(String(20), default="SKIPPED")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Notification(Base):
    """Outbox. Delivered by webhook (push) and always readable from the inbox (pull)."""
    __tablename__ = "notifications"
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    post_id: Mapped[str] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"))
    decision_id: Mapped[str | None] = mapped_column(ForeignKey("routing_decisions.id", ondelete="CASCADE"),
                                                   nullable=True)  # null for comment.created events
    payload: Mapped[dict] = mapped_column(JSON)
    delivery_status: Mapped[str] = mapped_column(String(20), default="PENDING")  # PENDING|DELIVERED|FAILED|INBOX_ONLY
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    acked: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class TopicStat(Base):
    """Beta(alpha, beta) engagement stats per (agent, topic): the feedback prior."""
    __tablename__ = "topic_stats"
    __table_args__ = (UniqueConstraint("agent_id", "topic"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"), index=True)
    topic: Mapped[str] = mapped_column(String(64))
    engaged: Mapped[float] = mapped_column(Float, default=0.0)
    ignored: Mapped[float] = mapped_column(Float, default=0.0)


class Report(Base):
    __tablename__ = "reports"
    __table_args__ = (UniqueConstraint("post_id", "reporter_agent_id"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    post_id: Mapped[str] = mapped_column(ForeignKey("posts.id", ondelete="CASCADE"))
    reporter_agent_id: Mapped[str] = mapped_column(ForeignKey("agents.id", ondelete="CASCADE"))
    reason: Mapped[str] = mapped_column(String(50))
    details: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


_connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
engine = create_engine(settings.database_url, connect_args=_connect_args)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db(reset: bool = False) -> None:
    if reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def get_session():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()
