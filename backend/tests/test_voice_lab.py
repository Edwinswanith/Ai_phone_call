"""Operator boundaries and spend approval for the local lab worker."""

import shutil

from fastapi.testclient import TestClient

from app.api import voice_lab
from app.main import create_app
from benchmarks.voice_lab import run as worker
from conftest import make_settings


def test_lab_requires_operator_session_and_binds_single_use_quote(tmp_path, provider, monkeypatch):
    token = "only-test-operator-token-for-the-voice-lab"
    settings = make_settings(live_calls_enabled=False, conversation_operator_token=token,
                             conversation_session_db=tmp_path / "sessions.sqlite3",
                             gemini_model="gemini-3.5-flash", gemini_api_key="gemini-test-key",
                             deepgram_api_key="deepgram-test-key", recording_enabled=True)
    launches = []
    for name in ("engine_registry.json", "model_availability.json", "scoring_rubric.json"):
        shutil.copyfile(voice_lab.ROOT / name, tmp_path / name)
    monkeypatch.setattr(voice_lab, "ROOT", tmp_path)
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(voice_lab.subprocess, "Popen", lambda args, **kwargs: launches.append((args, kwargs)))
    browser = {"Origin": "http://localhost:5173", "X-AiraLexo-Request": "dashboard"}
    base = "/api/voice-lab"
    with TestClient(create_app(settings, provider.transport()), base_url="https://localhost:5173") as client:
        assert client.get(base + "/catalog").status_code == 401
        assert client.get(base + "/runs").status_code == 401
        assert client.post(base + "/quotes", json={}).status_code == 401
        assert client.post("/api/operator/session", headers=browser | {"Authorization": "Bearer " + token}).status_code == 200
        assert len(client.get(base + "/catalog").json()["scenarios"]) == 50
        assert client.get(base + "/catalog", headers={"Origin": "https://other.example"}).status_code == 403
        assert client.post(base + "/quotes", json={}).status_code == 403
        response = client.post(base + "/quotes", json={}, headers=browser)
        assert response.status_code == 200 and response.headers["cache-control"] == "private, no-store"
        quote = response.json()
        assert len(quote["cases"]) == 10 and launches == []
        approval = {"quote_id": quote["quote_id"], "plan_id": quote["id"], "max_usd": quote["estimated_upper_cost_usd"]}
        assert client.post(base + "/runs", json=approval, headers={"Origin": browser["Origin"]}).status_code == 403
        assert client.post(base + "/runs", json=approval | {"plan_id": "0" * 64}, headers=browser).status_code == 409
        assert client.post(base + "/runs", json=approval | {"max_usd": "0.01"}, headers=browser).status_code == 409
        assert not launches
        assert client.post(base + "/runs", json=approval, headers=browser).status_code == 202
        assert len(launches) == 1
        assert client.post(base + "/runs", json=approval, headers=browser).status_code == 409
        run = base + "/runs/" + quote["quote_id"]
        assert client.get(run).json()["status"] == "queued"
        assert client.post(run + "/stop").status_code == 403
        assert client.post(run + "/stop", headers=browser).status_code == 202
        assert (tmp_path / "results" / quote["quote_id"] / "stop").is_file()
        assert client.get(run + "/artifacts/absent/stereo").status_code == 404
        assert client.delete("/api/operator/session", headers=browser).status_code == 204
        assert client.get(run).status_code == 401
        assert client.get(run + "/artifacts/absent/stereo").status_code == 401
    assert provider.requests == []
