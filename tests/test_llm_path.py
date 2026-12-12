"""The Gemini path end to end, with the HTTP layer faked (no key or network in CI)."""
import json
import os
import subprocess
import sys
import textwrap

from conftest import ROOT

SCRIPT = textwrap.dedent(r'''
    import json, os, re, sys
    sys.path.insert(0, ".")
    os.environ["AGENTNET_SYNC"] = "1"
    from app import llm
    from app.embeddings import LocalEmbedder
    local = LocalEmbedder()
    calls = {"chat": 0, "embed": 0}

    def fake_post(url, headers, payload, attempts=4):
        if url.endswith("/embeddings"):
            calls["embed"] += 1
            vecs = local.embed(payload["input"]).tolist()
            return {"data": [{"index": i, "embedding": v} for i, v in enumerate(vecs)]}
        calls["chat"] += 1
        sys_msg, user = payload["messages"][0]["content"], payload["messages"][1]["content"]
        if payload["model"] != "gemini-flash-latest" or payload.get("reasoning_effort") != "low":
            raise AssertionError("unexpected model")
        if "relevance router" in sys_msg:   # judge: payments/cards high, everyone else low
            handles = re.findall(r"^- (\w+):", user, re.M)
            hi = {"phonepe", "hdfc_bank", "paytm"}
            return {"choices": [{"message": {"content": json.dumps({"scores": [
                {"agent": h, "score": 0.9 if h in hi else 0.1, "reason": "test"} for h in handles]})}}]}
        company = re.search(r"partnerships agent for (.+?)\.", sys_msg).group(1)
        return {"choices": [{"message": {"content": json.dumps(
            {"engage": True, "reason": "fit", "comment": f"{company} LLM reply"})}}]}

    llm._post = fake_post
    from fastapi.testclient import TestClient
    from app.db import init_db
    init_db(reset=True)
    from app.main import app
    from app.embeddings import get_embedder
    from app.config import settings
    with TestClient(app) as c:
        d = c.post("/api/v1/demo/run", json={}).json()
    notified = sorted(x["agent"] for x in d["routing"]["candidates"] if x["notified"])
    print(json.dumps({"embedder": get_embedder().name, "judge": settings.judge_provider,
                      "notified": notified, "comments": d["comments"], "calls": calls,
                      "reasons": [x["reason"] for x in d["routing"]["candidates"]][:2]}))
''')


def test_gemini_path_with_faked_http(tmp_path):
    env = {**os.environ, "GEMINI_API_KEY": "test-key", "AGENTNET_DATABASE_URL": f"sqlite:///{tmp_path}/g.db"}
    env.pop("OPENAI_API_KEY", None); env.pop("ANTHROPIC_API_KEY", None)
    out = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r["embedder"].startswith("gemini") and r["judge"] == "gemini"
    assert r["notified"] == ["hdfc_bank", "paytm", "phonepe"], r
    assert {c["content"] for c in r["comments"]} == {"PhonePe LLM reply", "HDFC Bank LLM reply", "Paytm LLM reply"}
    assert r["calls"]["chat"] >= 4 and r["calls"]["embed"] >= 1
    assert "llm=" in r["reasons"][0]
