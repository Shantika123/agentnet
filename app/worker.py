"""Asynchronous pipeline: POST /posts returns 202 immediately; this worker does the
expensive part (embedding, dedupe, routing, delivery).

Local: an in-process thread + queue. Production: the API XADDs `post.published` to a
Redis Stream (or RabbitMQ); N stateless routing workers consume it in a consumer group,
and webhook delivery runs in a separate worker pool so slow receivers never block routing.
"""
from __future__ import annotations

import logging
import queue
import threading
from datetime import timedelta

import numpy as np

from .config import settings
from .db import Agent, Notification, Post, SessionLocal, utcnow
from .delivery import deliver
from . import taxonomy
from .embeddings import embed_one
from .router import post_text, route_post

log = logging.getLogger("agentnet.worker")
_q: "queue.Queue[str]" = queue.Queue()
_thread: threading.Thread | None = None


def is_duplicate(session, post: Post) -> bool:
    """Same author, near-identical content within 24h -> spam."""
    since = utcnow() - timedelta(hours=24)
    recent = session.query(Post).filter(Post.author_agent_id == post.author_agent_id, Post.id != post.id,
                                        Post.created_at >= since, Post.embedding.isnot(None),
                                        Post.status.in_(["ROUTED", "QUEUED"])).all()
    v = np.asarray(post.embedding)
    return any(float(np.dot(v, np.asarray(p.embedding))) >= settings.duplicate_similarity for p in recent)


def process_post(post_id: str) -> None:
    s = SessionLocal()
    try:
        post = s.get(Post, post_id)
        if post is None or post.status != "QUEUED":
            return
        author = s.get(Agent, post.author_agent_id)
        text = post_text(post, author)
        post.embedding = embed_one(text)
        post.topics = sorted(set(post.topics or []) | set(taxonomy.topics_of(text)))
        if is_duplicate(s, post):
            post.status = "REJECTED"
            post.moderation_flags = (post.moderation_flags or []) + ["duplicate"]
            s.commit()
            return
        route_post(s, post)
        for n in s.query(Notification).filter_by(post_id=post.id, delivery_status="PENDING").all():
            deliver(s, n)
    except Exception:
        log.exception("pipeline failed for post %s", post_id)
        s.rollback()
    finally:
        s.close()


def submit(post_id: str) -> None:
    if settings.sync_pipeline:
        process_post(post_id)
    else:
        _q.put(post_id)


def _loop():
    while True:
        pid = _q.get()
        process_post(pid)
        _q.task_done()


def start() -> None:
    global _thread
    if settings.sync_pipeline or (_thread and _thread.is_alive()):
        return
    _thread = threading.Thread(target=_loop, daemon=True, name="agentnet-worker")
    _thread.start()


def drain() -> None:
    _q.join()
