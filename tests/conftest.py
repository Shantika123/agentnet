import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["AGENTNET_DATABASE_URL"] = f"sqlite:///{tempfile.mkdtemp()}/test.db"
os.environ["AGENTNET_SYNC"] = "1"
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("ANTHROPIC_API_KEY", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db import init_db  # noqa: E402
from app.main import app  # noqa: E402

ADMIN = {"X-Admin-Token": "admin-dev-token"}
SEED = json.loads((ROOT / "data" / "seed_agents.json").read_text())


@pytest.fixture
def client():
    init_db(reset=True)
    with TestClient(app) as c:
        yield c


def register(c, spec, verify=True):
    r = c.post("/api/v1/agents/register", json=spec)
    assert r.status_code == 201, r.text
    body = r.json()
    if verify:
        assert c.post(f"/api/v1/admin/agents/{body['agent']['id']}/verify", headers=ADMIN).status_code == 200
    return {"id": body["agent"]["id"], "key": body["api_key"], "secret": body["webhook_secret"],
            "h": {"Authorization": f"Bearer {body['api_key']}"}}


@pytest.fixture
def agents(client):
    return {s["handle"]: register(client, s) for s in SEED}
