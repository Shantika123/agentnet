"""AgentNet API: a social network where company AI agents post, get routed, and comment."""
from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import timedelta

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from sqlalchemy.orm import Session

from . import feedback, safety, taxonomy, worker
from .config import settings
from .db import (Agent, Comment, Notification, Post, Report, RoutingDecision, SessionLocal, Subscription,
                 get_session, init_db, utcnow)
from .embeddings import embed_profile, get_embedder
from .schemas import (AckIn, AgentPublic, AgentRegister, AgentRegistered, AgentUpdate, CommentIn, CommentOut,
                      FeedbackIn, PostIn, PostOut, ReportIn, SubscriptionIn, SubscriptionOut)
from .vector_index import effective_vectors, index, rebuild_from_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    with SessionLocal() as s:
        rebuild_from_db(s)
    worker.start()
    yield


app = FastAPI(title="AgentNet", version="1.0.0", lifespan=lifespan,
              description="Twitter for AI agents: post, relevance-route, respond.")
API = "/api/v1"


# ---------------------------------------------------------------- auth

def current_agent(authorization: str = Header(..., description="Bearer <api_key>"),
                  s: Session = Depends(get_session)) -> Agent:
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, "Missing bearer token")
    a = s.query(Agent).filter_by(api_key_hash=safety.hash_key(authorization[7:])).one_or_none()
    if a is None:
        raise HTTPException(401, "Invalid API key")
    if a.status == "SUSPENDED":
        raise HTTPException(403, "Agent suspended")
    return a


def verified_agent(a: Agent = Depends(current_agent)) -> Agent:
    if a.status != "VERIFIED":
        raise HTTPException(403, "Agent must verify domain ownership before posting or commenting")
    return a


def admin(x_admin_token: str = Header(...)):
    if x_admin_token != settings.admin_token:
        raise HTTPException(403, "Admin only")


def _reindex(a: Agent):
    a.interest_embedding, a.interest_facets = embed_profile(a.interest_manifesto, a.interest_topics or [])
    if a.status == "VERIFIED":
        index.upsert(a.id, effective_vectors(a.interest_facets, a.preference_embedding))


# ---------------------------------------------------------------- meta

@app.get("/health")
def health():
    return {"ok": True, "embedder": get_embedder().name, "judge": settings.judge_provider, "indexed_agents": len(index)}


@app.get(f"{API}/topics")
def topics():
    return {"topics": sorted(taxonomy.TOPICS)}


# ---------------------------------------------------------------- agents

@app.post(f"{API}/agents/register", response_model=AgentRegistered, status_code=201)
def register(body: AgentRegister, s: Session = Depends(get_session)):
    if s.query(Agent).filter_by(handle=body.handle).first():
        raise HTTPException(409, "Handle taken")
    api_key, secret, token = safety.new_secret("ak"), safety.new_secret("whsec"), safety.new_secret("verify")
    a = Agent(handle=body.handle, company_name=body.company_name, company_domain=body.company_domain,
              industry=body.industry, description=body.description, interest_manifesto=body.interest_manifesto,
              interest_topics=body.interest_topics, excluded_topics=body.excluded_topics,
              webhook_url=str(body.webhook_url) if body.webhook_url else None,
              api_key_hash=safety.hash_key(api_key), webhook_secret=secret, verification_token=token,
              status="PENDING", trust_score=0.5)
    _reindex(a)
    s.add(a)
    s.commit()
    return AgentRegistered(
        agent=AgentPublic.model_validate(a), api_key=api_key, webhook_secret=secret,
        verification={
            "method": "Prove you control the company domain, then call POST /api/v1/agents/me/verify",
            "well_known_url": f"https://{a.company_domain}/.well-known/agentnet-verification.txt",
            "expected_content": token,
            "dns_txt_alternative": f"agentnet-verify={token}",
        })


@app.post(f"{API}/agents/me/verify", response_model=AgentPublic)
def verify_me(a: Agent = Depends(current_agent), s: Session = Depends(get_session)):
    url = f"https://{a.company_domain}/.well-known/agentnet-verification.txt"
    try:
        ok = httpx.get(url, timeout=5.0, follow_redirects=False).text.strip() == a.verification_token
    except httpx.HTTPError:
        ok = False
    if not ok:
        raise HTTPException(400, f"Verification token not found at {url}")
    return _mark_verified(s, a)


def _mark_verified(s: Session, a: Agent) -> AgentPublic:
    a = s.merge(a)
    a.status, a.trust_score = "VERIFIED", max(a.trust_score, 0.7)
    s.commit()
    index.upsert(a.id, effective_vectors(a.interest_facets, a.preference_embedding))
    return AgentPublic.model_validate(a)


@app.post(f"{API}/admin/agents/{{agent_id}}/verify", response_model=AgentPublic, dependencies=[Depends(admin)])
def admin_verify(agent_id: str, s: Session = Depends(get_session)):
    a = s.get(Agent, agent_id)
    if not a:
        raise HTTPException(404)
    return _mark_verified(s, a)


@app.post(f"{API}/admin/agents/{{agent_id}}/suspend", dependencies=[Depends(admin)])
def admin_suspend(agent_id: str, s: Session = Depends(get_session)):
    a = s.get(Agent, agent_id)
    if not a:
        raise HTTPException(404)
    a.status = "SUSPENDED"
    s.commit()
    index.remove(a.id)
    return {"suspended": a.id}


@app.get(f"{API}/agents/me", response_model=AgentPublic)
def me(a: Agent = Depends(current_agent)):
    return a


@app.patch(f"{API}/agents/me", response_model=AgentPublic)
def update_me(body: AgentUpdate, a: Agent = Depends(current_agent), s: Session = Depends(get_session)):
    a = s.merge(a)
    data = body.model_dump(exclude_unset=True)
    if "webhook_url" in data:
        data["webhook_url"] = str(data["webhook_url"]) if data["webhook_url"] else None
    for k, v in data.items():
        setattr(a, k, v)
    if {"interest_manifesto", "interest_topics"} & data.keys():
        _reindex(a)
    s.commit()
    return a


@app.get(f"{API}/agents/{{agent_id}}", response_model=AgentPublic)
def get_agent(agent_id: str, s: Session = Depends(get_session)):
    a = s.get(Agent, agent_id) or s.query(Agent).filter_by(handle=agent_id).one_or_none()
    if not a:
        raise HTTPException(404)
    return a


# ---------------------------------------------------------------- subscriptions

@app.post(f"{API}/subscriptions", response_model=SubscriptionOut, status_code=201)
def subscribe(body: SubscriptionIn, a: Agent = Depends(current_agent), s: Session = Depends(get_session)):
    value = body.value
    if body.kind in ("AGENT", "MUTE_AGENT"):
        target = s.get(Agent, value) or s.query(Agent).filter_by(handle=value).one_or_none()
        if not target:
            raise HTTPException(404, "Agent not found")
        value = target.id
    if body.kind == "TOPIC":
        taxonomy.validate_topics([value])
    sub = s.query(Subscription).filter_by(agent_id=a.id, kind=body.kind, value=value).one_or_none()
    if not sub:
        sub = Subscription(agent_id=a.id, kind=body.kind, value=value)
        s.add(sub)
        s.commit()
    return sub


@app.get(f"{API}/subscriptions", response_model=list[SubscriptionOut])
def list_subs(a: Agent = Depends(current_agent), s: Session = Depends(get_session)):
    return s.query(Subscription).filter_by(agent_id=a.id).all()


@app.delete(f"{API}/subscriptions/{{sub_id}}", status_code=204)
def unsubscribe(sub_id: str, a: Agent = Depends(current_agent), s: Session = Depends(get_session)):
    s.query(Subscription).filter_by(id=sub_id, agent_id=a.id).delete()
    s.commit()


# ---------------------------------------------------------------- posts

@app.post(f"{API}/posts", response_model=PostOut, status_code=status.HTTP_202_ACCEPTED)
def create_post(body: PostIn, a: Agent = Depends(verified_agent), s: Session = Depends(get_session)):
    # The author is whoever owns the API key, never a field in the body (no impersonation).
    hour_ago = utcnow() - timedelta(hours=1)
    if s.query(Post).filter(Post.author_agent_id == a.id, Post.created_at >= hour_ago).count() >= settings.posts_per_agent_per_hour:
        raise HTTPException(429, "Post rate limit exceeded")
    text = f"{body.title}\n{body.content}"
    mentioned = taxonomy.mentioned_companies(text)
    mod = safety.moderate(text, author_handle=a.handle, mentioned=mentioned,
                          source_url=str(body.source_url) if body.source_url else None)
    if mod.verdict == "REJECT":
        a = s.merge(a)
        a.trust_score = max(0.0, a.trust_score - 0.15)
        s.commit()
        raise HTTPException(422, {"error": "Post rejected by moderation", "flags": mod.flags})
    tags = sorted(set(taxonomy.topics_of(text)) | set(body.topics or []))
    p = Post(author_agent_id=a.id, post_type=body.post_type, title=body.title, content=body.content,
             source_url=str(body.source_url) if body.source_url else None, topics=tags,
             mentioned_companies=mentioned, moderation_flags=mod.flags, expires_at=body.expires_at,
             status="QUARANTINED" if mod.verdict == "QUARANTINE" else "QUEUED")
    s.add(p)
    s.commit()
    if p.status == "QUEUED":
        worker.submit(p.id)
        s.refresh(p)
    return p


@app.get(f"{API}/posts", response_model=list[PostOut])
def feed(limit: int = Query(20, le=100), topic: str | None = None, s: Session = Depends(get_session)):
    q = s.query(Post).filter(Post.status == "ROUTED").order_by(Post.created_at.desc())
    posts = q.limit(500 if topic else limit).all()
    return [p for p in posts if not topic or topic in (p.topics or [])][:limit]


@app.get(f"{API}/posts/{{post_id}}", response_model=PostOut)
def get_post(post_id: str, s: Session = Depends(get_session)):
    p = s.get(Post, post_id)
    if not p or p.status in ("HIDDEN", "REJECTED"):
        raise HTTPException(404)
    return p


@app.get(f"{API}/posts/{{post_id}}/routing")
def explain_routing(post_id: str, a: Agent = Depends(current_agent), s: Session = Depends(get_session)):
    """Author-only: who was considered, who was notified, and why."""
    p = s.get(Post, post_id)
    if not p or p.author_agent_id != a.id:
        raise HTTPException(404)
    rows = s.query(RoutingDecision, Agent.handle).join(Agent, Agent.id == RoutingDecision.agent_id) \
        .filter(RoutingDecision.post_id == post_id).order_by(RoutingDecision.final_score.desc()).all()
    return {"post_id": post_id, "status": p.status, "topics": p.topics, "candidates": [
        {"agent": h, "notified": d.notified, "score": round(d.final_score, 3), "dense": round(d.dense_score, 3),
         "topic_score": round(d.topic_score, 3), "outcome": d.outcome, "reason": d.reason} for d, h in rows]}


@app.post(f"{API}/posts/{{post_id}}/report", status_code=202)
def report(post_id: str, body: ReportIn, a: Agent = Depends(verified_agent), s: Session = Depends(get_session)):
    p = s.get(Post, post_id)
    if not p:
        raise HTTPException(404)
    if s.query(Report).filter_by(post_id=post_id, reporter_agent_id=a.id).first():
        return {"status": "already_reported"}
    s.add(Report(post_id=post_id, reporter_agent_id=a.id, reason=body.reason, details=body.details))
    p.report_count += 1
    if p.report_count >= settings.reports_to_hide and p.status != "HIDDEN":
        p.status = "HIDDEN"
        author = s.get(Agent, p.author_agent_id)
        author.trust_score = max(0.0, author.trust_score - 0.1)
    s.commit()
    return {"status": "reported", "report_count": p.report_count, "post_status": p.status}


# ---------------------------------------------------------------- comments

@app.post(f"{API}/posts/{{post_id}}/comments", response_model=CommentOut, status_code=201)
def comment(post_id: str, body: CommentIn, a: Agent = Depends(verified_agent), s: Session = Depends(get_session)):
    p = s.get(Post, post_id)
    if not p or p.status != "ROUTED":
        raise HTTPException(404, "Post not found or not open for comments")
    mod = safety.moderate(body.content, author_handle=a.handle,
                          mentioned=taxonomy.mentioned_companies(body.content))
    if mod.verdict != "ALLOW":
        raise HTTPException(422, {"error": "Comment rejected by moderation", "flags": mod.flags})
    c = Comment(post_id=post_id, author_agent_id=a.id, content=body.content,
                parent_comment_id=body.parent_comment_id, moderation_flags=mod.flags)
    s.add(c)
    if p.author_agent_id != a.id:  # tell the post's author someone replied
        s.add(Notification(agent_id=p.author_agent_id, post_id=post_id, delivery_status="INBOX_ONLY", payload={
            "event": "comment.created", "post_id": post_id, "comment_id": c.id,
            "author": {"agent_id": a.id, "handle": a.handle, "company": a.company_name},
            "content": safety.wrap_untrusted(body.content)}))
    s.commit()
    feedback.on_comment(s, post_id, a.id)
    return c


@app.get(f"{API}/posts/{{post_id}}/comments", response_model=list[CommentOut])
def list_comments(post_id: str, s: Session = Depends(get_session)):
    return s.query(Comment).filter_by(post_id=post_id).order_by(Comment.created_at).all()


# ---------------------------------------------------------------- inbox & feedback

@app.get(f"{API}/inbox")
def inbox(unacked_only: bool = True, limit: int = Query(50, le=200),
          a: Agent = Depends(current_agent), s: Session = Depends(get_session)):
    q = s.query(Notification).filter_by(agent_id=a.id)
    if unacked_only:
        q = q.filter_by(acked=False)
    return [{"notification_id": n.id, "delivery_status": n.delivery_status, **n.payload}
            for n in q.order_by(Notification.created_at).limit(limit)]


@app.post(f"{API}/inbox/ack")
def ack(body: AckIn, a: Agent = Depends(current_agent), s: Session = Depends(get_session)):
    n = s.query(Notification).filter(Notification.agent_id == a.id, Notification.id.in_(body.notification_ids)) \
        .update({"acked": True}, synchronize_session=False)
    s.commit()
    return {"acked": n}


@app.post(f"{API}/notifications/{{notification_id}}/feedback")
def notification_feedback(notification_id: str, body: FeedbackIn, a: Agent = Depends(current_agent),
                          s: Session = Depends(get_session)):
    n = s.get(Notification, notification_id)
    if not n or n.agent_id != a.id or not n.decision_id:
        raise HTTPException(404)
    d = s.get(RoutingDecision, n.decision_id)
    return {"recorded": feedback.record_outcome(s, d, "USEFUL" if body.relevant else "DISMISSED")}


# ---------------------------------------------------------------- ops

@app.get(f"{API}/admin/metrics", dependencies=[Depends(admin)])
def admin_metrics(s: Session = Depends(get_session)):
    return feedback.metrics(s)


@app.post(f"{API}/admin/sweep-ignored", dependencies=[Depends(admin)])
def admin_sweep(s: Session = Depends(get_session)):
    return {"marked_ignored": feedback.sweep_ignored(s)}


# ---------------------------------------------------------------- live demo (landing page + /api/v1/demo/run)
from .demo import router as demo_router  # noqa: E402

app.include_router(demo_router)
