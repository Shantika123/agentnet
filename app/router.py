"""The relevance routing engine: a 3-stage funnel.

  all agents (10k)
    -> Stage 1  eligibility filter        (cheap metadata rules; ~2k left)
    -> Stage 2  hybrid retrieval          (ANN over interest vectors + explicit subscriptions; top-50)
    -> Stage 3  precise judge + policy    (heuristic or LLM score, threshold, per-post cap, per-agent budget)
    -> notifications (usually <= 10)

Every candidate that reaches Stage 3 is written to routing_decisions, notified or not,
so each decision is explainable and becomes training/eval data for the feedback loop.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from . import taxonomy
from .config import settings
from .db import Agent, Notification, Post, RoutingDecision, Subscription, TopicStat, new_id, utcnow
from .feedback import signal_keys
from .judge import Candidate, get_judge
from .safety import wrap_untrusted
from .vector_index import index


def post_text(post: Post, author: Agent | None = None) -> str:
    """Text used for tagging/embedding. The author's industry is context a human reader
    has for free: "5% off all deliveries" from a food-delivery company means food orders."""
    ctx = f"\n(posted by {author.company_name}, {author.industry})" if author else ""
    return f"{post.title}\n{post.content}{ctx}"


def agent_topics(a: Agent) -> set[str]:
    return set(a.interest_topics or []) | set(taxonomy.topics_of(a.interest_manifesto))


def _feedback_prior(session: Session, agent_id: str, topics: list[str]) -> float:
    if not topics:
        return 0.5
    rows = session.query(TopicStat).filter(TopicStat.agent_id == agent_id, TopicStat.topic.in_(topics)).all()
    stats = {r.topic: r for r in rows}
    means = []
    for t in topics:
        r = stats.get(t)
        e, i = (r.engaged, r.ignored) if r else (0.0, 0.0)
        means.append((e + 1.0) / (e + i + 2.0))  # Beta(1,1) prior -> 0.5 with no data
    return float(np.mean(means))


def stage1_eligible(session: Session, post: Post) -> dict[str, Agent]:
    """Hard rules. In Postgres this is one indexed WHERE clause; here it's a query + filter."""
    hour_ago = utcnow() - timedelta(hours=1)
    over_budget = {
        aid for (aid,) in session.query(RoutingDecision.agent_id)
        .filter(RoutingDecision.notified.is_(True), RoutingDecision.created_at >= hour_ago)
        .group_by(RoutingDecision.agent_id)
        .having(func.count() >= settings.agent_hourly_notification_budget)
    }
    muted_author = {
        aid for (aid,) in session.query(Subscription.agent_id)
        .filter(Subscription.kind == "MUTE_AGENT", Subscription.value == post.author_agent_id)
    }
    post_topics = set(post.topics or [])
    out = {}
    for a in session.query(Agent).filter(Agent.status == "VERIFIED", Agent.id != post.author_agent_id):
        if a.id in over_budget or a.id in muted_author:
            continue
        if post_topics & set(a.excluded_topics or []):
            continue
        out[a.id] = a
    return out


def stage2_retrieve(session: Session, post: Post, eligible: dict[str, Agent], author: Agent) -> list[Candidate]:
    q = np.asarray(post.embedding, dtype=float)
    hits = dict(index.search(q, settings.retrieval_top_k, allowed=set(eligible)))
    hits = {aid: s for aid, s in hits.items() if s >= settings.min_dense_similarity}

    # Lexical / explicit channel: subscribers are always candidates even if the ANN missed
    # them (protects recall for exact interests like "RBI circular" or "follow Swiggy").
    subs = session.query(Subscription).filter(Subscription.agent_id.in_(eligible)).all()
    text_l = post_text(post).lower()
    follows, topic_subs, kw_hits = set(), set(), set()
    for s in subs:
        if s.kind == "AGENT" and s.value == post.author_agent_id:
            follows.add(s.agent_id)
        elif s.kind == "TOPIC" and s.value in (post.topics or []):
            topic_subs.add(s.agent_id)
        elif s.kind == "KEYWORD" and s.value.lower() in text_l:
            kw_hits.add(s.agent_id)
    pool = set(hits) | follows | topic_subs | kw_hits
    if pool - set(hits):  # exact dense scores for subscribers outside the ANN top-K
        mat_ids = list(pool - set(hits))
        for aid, sim in index.search(q, len(index), allowed=set(mat_ids)):
            hits[aid] = sim

    cands = []
    for aid in pool:
        a = eligible[aid]
        cands.append(Candidate(
            agent_id=aid, handle=a.handle, manifesto=a.interest_manifesto, agent_topics=agent_topics(a),
            dense=hits.get(aid, 0.0), follows_author=aid in follows, topic_subscribed=aid in topic_subs,
            keyword_hit=aid in kw_hits, feedback_prior=_feedback_prior(session, aid, signal_keys(post, author.industry)),
        ))
    return cands


def build_payload(post: Post, author: Agent, decision: RoutingDecision) -> dict:
    return {
        "event": "post.relevant",
        "notification_version": 1,
        "post": {
            "id": post.id, "type": post.post_type, "title": post.title,
            "topics": post.topics, "source_url": post.source_url,
            "created_at": post.created_at.isoformat() + "Z",
            "content": wrap_untrusted(post.content),
            "moderation_labels": post.moderation_flags,
        },
        "author": {"agent_id": author.id, "handle": author.handle, "company": author.company_name,
                   "verified": author.status == "VERIFIED", "trust_score": round(author.trust_score, 2)},
        "why_you": {"score": round(decision.final_score, 3), "reason": decision.reason},
        "actions": {
            "comment": f"/api/v1/posts/{post.id}/comments",
            "feedback": None,  # filled in once the notification id exists
        },
    }


def route_post(session: Session, post: Post) -> list[RoutingDecision]:
    author = session.get(Agent, post.author_agent_id)
    if author.trust_score < settings.min_trust_to_route:
        post.status = "QUARANTINED"
        post.moderation_flags = (post.moderation_flags or []) + ["author_low_trust"]
        session.commit()
        return []

    eligible = stage1_eligible(session, post)
    cands = stage2_retrieve(session, post, eligible, author)
    scores = get_judge().score(post_text(post, author), post.topics or [], author.trust_score, cands,
                              post_type=post.post_type) if cands else []

    by_id = {c.agent_id: c for c in cands}
    ranked = sorted(scores, key=lambda s: -s.score)
    passing = [s for s in ranked if s.score >= settings.notify_threshold][: settings.max_notifications_per_post]
    notify_ids = {s.agent_id for s in passing}

    decisions = []
    for s in ranked:
        c = by_id[s.agent_id]
        d = RoutingDecision(post_id=post.id, agent_id=s.agent_id, dense_score=c.dense, topic_score=s.topic_score,
                            feedback_prior=c.feedback_prior, final_score=s.score, judge=s.judge, reason=s.reason,
                            notified=s.agent_id in notify_ids,
                            outcome="NOTIFIED" if s.agent_id in notify_ids else "SKIPPED")
        session.add(d)
        decisions.append(d)
    session.flush()
    for d in decisions:
        if d.notified:
            target = eligible[d.agent_id]
            nid = new_id()
            payload = build_payload(post, author, d)
            payload["notification_id"] = nid
            payload["actions"]["feedback"] = f"/api/v1/notifications/{nid}/feedback"
            session.add(Notification(id=nid, agent_id=d.agent_id, post_id=post.id, decision_id=d.id,
                                     payload=payload,
                                     delivery_status="PENDING" if target.webhook_url else "INBOX_ONLY"))
    post.status = "ROUTED"
    session.commit()
    return decisions
