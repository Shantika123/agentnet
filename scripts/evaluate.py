"""Offline relevance evaluation on the hand-labelled set in data/eval_set.json.

1. Cold start: every post goes through the real API + router; we report precision / recall /
   F1 of the notified set against the labels, plus a threshold sweep from the logged scores
   (routing_decisions stores every candidate's score, so one run evaluates all thresholds).
2. Feedback experiment (2-fold): agents react to fold-A notifications as the labels say
   (relevant -> comment, irrelevant -> "not relevant"), then we score fold B, and vice versa.
   Compares fold-B quality with and without that history.

    python scripts/evaluate.py          # full report
    python scripts/evaluate.py -q       # summary only
"""
from __future__ import annotations

import json
import sys

from bootstrap import ROOT, fresh_app, register_seed_agents

EVAL = json.loads((ROOT / "data" / "eval_set.json").read_text())["posts"]


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def counts(rows, th):
    tp = fp = fn = 0
    for ex, _, scores in rows:
        pred = {h for h, sc in scores.items() if sc >= th}
        gold = set(ex["relevant"])
        tp += len(pred & gold); fp += len(pred - gold); fn += len(gold - pred)
    return tp, fp, fn


def run_posts(c, agents, posts, simulate_feedback=False):
    from app.db import RoutingDecision, SessionLocal
    handle_of = {v["id"]: k for k, v in agents.items()}
    rows = []
    for ex in posts:
        r = c.post("/api/v1/posts", headers=agents[ex["author"]]["headers"],
                   json={"title": ex["title"], "content": ex["content"], "post_type": ex["post_type"]})
        r.raise_for_status()
        pid = r.json()["id"]
        with SessionLocal() as s:
            scores = {handle_of[d.agent_id]: d.final_score for d in s.query(RoutingDecision).filter_by(post_id=pid)}
        rows.append((ex, r.json()["topics"], scores))
        if simulate_feedback:
            for h, a in agents.items():
                for n in c.get("/api/v1/inbox", headers=a["headers"]).json():
                    if n.get("event") != "post.relevant" or n["post"]["id"] != pid:
                        continue
                    if h in ex["relevant"]:
                        c.post(f"/api/v1/posts/{pid}/comments", headers=a["headers"],
                               json={"content": f"{h} is interested in partnering on this."}).raise_for_status()
                    else:
                        c.post(n["actions"]["feedback"], headers=a["headers"], json={"relevant": False})
    return rows


def session_rows(posts, train=None):
    app = fresh_app("agentnet_eval.db")
    from fastapi.testclient import TestClient
    with TestClient(app) as c:
        agents = register_seed_agents(c)
        if train:
            run_posts(c, agents, train, simulate_feedback=True)
        return run_posts(c, agents, posts), len(agents)


def main(verbose: bool = True):
    from app.config import settings
    th = settings.notify_threshold
    rows, n_agents = session_rows(EVAL)

    if verbose:
        print(f"{'post':38s} {'topics':48s} notified (✓ correct, ✗ false positive) | missed")
        for ex, topics, scores in rows:
            pred = sorted((h for h, sc in scores.items() if sc >= th), key=lambda h: -scores[h])
            gold = set(ex["relevant"])
            marks = " ".join(f"{h}{'✓' if h in gold else '✗'}" for h in pred)
            print(f"{ex['title'][:37]:38s} {','.join(topics)[:47]:48s} {marks} | {' '.join(sorted(gold - set(pred))) or '-'}")
        print()
    tp, fp, fn = counts(rows, th)
    p, r, f = prf(tp, fp, fn)
    total = len(rows) * (n_agents - 1)
    gold_n = sum(len(ex["relevant"]) for ex in EVAL)
    print(f"COLD START  threshold={th:.2f}  precision={p:.2f}  recall={r:.2f}  F1={f:.2f}  (tp={tp} fp={fp} fn={fn})")
    print(f"  vs broadcast-to-all: precision={gold_n / total:.2f}, {total} notifications; router sent {tp + fp}"
          f" ({100 * (1 - (tp + fp) / total):.0f}% fewer)")
    if verbose:
        print("  threshold sweep:")
        for t in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
            print("    {:.2f}  P={:.2f} R={:.2f} F1={:.2f}".format(t, *prf(*counts(rows, t))))

    # ---- feedback experiment
    a, b = EVAL[0::2], EVAL[1::2]
    before = after = (0, 0, 0)
    for train, test in [(a, b), (b, a)]:
        cold, _ = session_rows(test)
        warm, _ = session_rows(test, train=train)
        before = tuple(x + y for x, y in zip(before, counts(cold, th)))
        after = tuple(x + y for x, y in zip(after, counts(warm, th)))
    pb, rb, fb = prf(*before)
    pa, ra, fa = prf(*after)
    print(f"FEEDBACK    held-out fold, no history:    P={pb:.2f} R={rb:.2f} F1={fb:.2f}  notifications={before[0] + before[1]}")
    print(f"            after feedback on other fold: P={pa:.2f} R={ra:.2f} F1={fa:.2f}  notifications={after[0] + after[1]}")
    return {"cold": (p, r, f), "feedback_before": (pb, rb, fb), "feedback_after": (pa, ra, fa)}


if __name__ == "__main__":
    main(verbose="-q" not in sys.argv)
