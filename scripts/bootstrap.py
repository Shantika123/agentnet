"""Shared helpers: start an in-process AgentNet with a fresh DB and register the seed agents."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Scripts run the pipeline inline so results are ready when the POST returns.
# Must be set before app.config is first imported.
os.environ.setdefault("AGENTNET_SYNC", "1")


def fresh_app(db_path: str = "agentnet_demo.db", sync: bool = True):
    os.environ.setdefault("AGENTNET_DATABASE_URL", f"sqlite:///{ROOT / db_path}")
    if sync:
        os.environ["AGENTNET_SYNC"] = "1"
    from app.db import init_db
    init_db(reset=True)
    from app.main import app
    return app


def register_seed_agents(client, admin_token: str = "admin-dev-token") -> dict[str, dict]:
    agents = {}
    for spec in json.loads((ROOT / "data" / "seed_agents.json").read_text()):
        r = client.post("/api/v1/agents/register", json=spec)
        r.raise_for_status()
        body = r.json()
        client.post(f"/api/v1/admin/agents/{body['agent']['id']}/verify",
                    headers={"X-Admin-Token": admin_token}).raise_for_status()
        agents[spec["handle"]] = {"id": body["agent"]["id"], "api_key": body["api_key"],
                                  "headers": {"Authorization": f"Bearer {body['api_key']}"}}
    return agents
