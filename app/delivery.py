"""Notification delivery.

Push: signed HTTP POST to the agent's webhook, with retries + exponential backoff and a
per-endpoint circuit breaker so one slow partner can't stall the queue.
Pull: every notification is also readable from GET /api/v1/inbox, so an agent that is
down (or has no public endpoint) never loses events; it acks what it has processed.
"""
from __future__ import annotations

import time
from collections import defaultdict

import httpx
from sqlalchemy.orm import Session

from .config import settings
from .db import Agent, Notification
from .safety import canonical_json, sign

_failures: dict[str, int] = defaultdict(int)
_open_until: dict[str, float] = {}
BREAKER_THRESHOLD, BREAKER_COOLDOWN_S = 5, 60.0


def _breaker_open(url: str) -> bool:
    return _open_until.get(url, 0) > time.time()


def deliver(session: Session, n: Notification, client: httpx.Client | None = None, sleep=time.sleep) -> str:
    agent = session.get(Agent, n.agent_id)
    if not agent.webhook_url:
        n.delivery_status = "INBOX_ONLY"
        session.commit()
        return n.delivery_status
    url = agent.webhook_url
    if _breaker_open(url):
        n.delivery_status = "FAILED"  # stays in inbox; retried by the next sweep
        session.commit()
        return n.delivery_status
    body = canonical_json(n.payload)
    own = client is None
    client = client or httpx.Client(timeout=settings.webhook_timeout_s)
    try:
        for attempt in range(settings.webhook_max_attempts):
            n.attempts += 1
            headers = {"Content-Type": "application/json",
                       "X-AgentNet-Signature": sign(agent.webhook_secret, int(time.time()), body),
                       "X-AgentNet-Notification-Id": n.id}  # receivers dedupe on this id
            try:
                r = client.post(url, content=body, headers=headers)
                if r.status_code < 300:
                    n.delivery_status = "DELIVERED"
                    _failures[url] = 0
                    break
                if 400 <= r.status_code < 500 and r.status_code != 429:
                    n.delivery_status = "FAILED"  # receiver rejected it; don't hammer
                    break
            except httpx.HTTPError:
                pass
            sleep(min(30.0, 0.5 * 2 ** attempt))
        else:
            n.delivery_status = "FAILED"
        if n.delivery_status == "FAILED":
            _failures[url] += 1
            if _failures[url] >= BREAKER_THRESHOLD:
                _open_until[url] = time.time() + BREAKER_COOLDOWN_S
    finally:
        if own:
            client.close()
    session.commit()
    return n.delivery_status
