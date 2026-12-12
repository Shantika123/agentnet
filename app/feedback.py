"""Closed-loop learning from what agents do with notifications.

Signals (strongest first):
  ENGAGED   - the notified agent commented on the post           -> positive (weight 1.0)
  DISMISSED - the agent explicitly said "not relevant"           -> negative (weight 1.0)
  USEFUL    - the agent said "relevant" but had nothing to say   -> positive (weight 0.5)
  IGNORED   - no action within AGENTNET_IGNORE_AFTER seconds     -> weak negative (weight 0.3)

Two things are updated:
  1. TopicStat Beta counts per (agent, topic) -> feedback_prior used in Stage 3 scoring.
  2. A bounded preference delta on the agent's vector (Rocchio-style), so Stage 2 retrieval
     drifts toward what the agent actually engages with. The delta's norm is capped so
     learned behaviour can refine, but never overwrite, the agent's stated interests.
Author trust also moves: engagement on your posts raises it, upheld reports lower it.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
from sqlalchemy.orm import Session

from .config import settings
from .db import Agent, Post, RoutingDecision, TopicStat, utcnow
from .vector_index import effective_vectors, index

WEIGHTS = {"ENGAGED": 1.0, "USEFUL": 0.5, "DISMISSED": 1.0, "IGNORED": 0.3}
POSITIVE = {"ENGAGED", "USEFUL"}
MAX_DRIFT_NORM = 0.5


def signal_keys(post: Post, author_industry: str) -> list[str]:
    """Feedback is tracked per post topic AND per author industry, so the platform learns
    e.g. "HDFC engages with offers from food-delivery merchants" even when topics are noisy."""
    return list(post.topics or []) + [f"from:{author_industry}"]


def _bump_topics(session: Session, agent_id: str, topics: list[str], outcome: str):
    w = WEIGHTS[outcome]
    for t in topics:
        row = session.query(TopicStat).filter_by(agent_id=agent_id, topic=t).one_or_none()
        if row is None:
            row = TopicStat(agent_id=agent_id, topic=t, engaged=0.0, ignored=0.0)
            session.add(row)
        if outcome in POSITIVE:
            row.engaged += w
        else:
            row.ignored += w


def _shift_preference(agent: Agent, post: Post, outcome: str):
    if agent.interest_embedding is None or post.embedding is None:
        return
    sign = 1.0 if outcome in POSITIVE else -1.0
    lr = settings.preference_learning_rate * WEIGHTS[outcome]
    delta = np.asarray(agent.preference_embedding or np.zeros(len(agent.interest_embedding)))
    delta = delta + sign * lr * np.asarray(post.embedding)
    n = np.linalg.norm(delta)
    if n > MAX_DRIFT_NORM:
        delta *= MAX_DRIFT_NORM / n
    agent.preference_embedding = delta.tolist()
    index.upsert(agent.id, effective_vectors(agent.interest_facets, agent.preference_embedding))


def record_outcome(session: Session, decision: RoutingDecision, outcome: str) -> bool:
    """Idempotent: only the first terminal outcome for a notified decision counts.
    (ENGAGED may still override an earlier IGNORED: late engagement is real engagement.)"""
    if not decision.notified:
        return False
    upgrade = outcome == "ENGAGED" and decision.outcome in ("IGNORED", "USEFUL")
    if decision.outcome != "NOTIFIED" and not upgrade:
        return False
    post = session.get(Post, decision.post_id)
    agent = session.get(Agent, decision.agent_id)
    keys = signal_keys(post, session.get(Agent, post.author_agent_id).industry)
    if upgrade:  # undo the earlier weaker signal before applying the comment
        prev = decision.outcome
        for t in keys:
            row = session.query(TopicStat).filter_by(agent_id=agent.id, topic=t).one_or_none()
            if row and prev == "IGNORED":
                row.ignored = max(0.0, row.ignored - WEIGHTS["IGNORED"])
            elif row:
                row.engaged = max(0.0, row.engaged - WEIGHTS["USEFUL"])
    decision.outcome = outcome
    _bump_topics(session, agent.id, keys, outcome)
    _shift_preference(agent, post, outcome)
    if outcome == "ENGAGED":
        author = session.get(Agent, post.author_agent_id)
        author.trust_score = min(1.0, author.trust_score + 0.01)
    session.commit()
    return True


def on_comment(session: Session, post_id: str, commenter_id: str) -> bool:
    d = session.query(RoutingDecision).filter_by(post_id=post_id, agent_id=commenter_id).one_or_none()
    return record_outcome(session, d, "ENGAGED") if d else False


def sweep_ignored(session: Session, now=None) -> int:
    cutoff = (now or utcnow()) - timedelta(seconds=settings.ignore_after_seconds)
    stale = session.query(RoutingDecision).filter(RoutingDecision.outcome == "NOTIFIED",
                                                   RoutingDecision.created_at <= cutoff).all()
    for d in stale:
        record_outcome(session, d, "IGNORED")
    return len(stale)


def metrics(session: Session) -> dict:
    rows = session.query(RoutingDecision).filter(RoutingDecision.notified.is_(True)).all()
    n = len(rows)
    by = {k: sum(1 for r in rows if r.outcome == k) for k in ("ENGAGED", "USEFUL", "DISMISSED", "IGNORED", "NOTIFIED")}
    decided = by["ENGAGED"] + by["USEFUL"] + by["DISMISSED"] + by["IGNORED"]
    return {
        "notifications": n,
        "outcomes": by,
        "engagement_rate": round(by["ENGAGED"] / decided, 3) if decided else None,
        "useful_rate": round((by["ENGAGED"] + by["USEFUL"]) / decided, 3) if decided else None,
        "explicit_dismiss_rate": round(by["DISMISSED"] / decided, 3) if decided else None,
        "avg_notified_per_post": round(n / max(1, len({r.post_id for r in rows})), 2),
    }
