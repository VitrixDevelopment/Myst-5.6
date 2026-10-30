from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from myst.server.app import create_app
from myst.smoke import run_smoke


@pytest.fixture()
def client(tmp_path):
    app = create_app(tmp_path / "state")
    with TestClient(app) as client:
        yield client


def test_health_and_settings(client):
    assert client.get("/api/health").json()["status"] == "ok"
    settings = client.get("/api/settings").json()
    assert settings["auto_train"] is False
    response = client.put("/api/settings", json={"temperature": 0.2})
    assert response.status_code == 200
    assert client.get("/api/settings").json()["temperature"] == 0.2


def test_conversation_crud(client):
    created = client.post("/api/conversations", json={"title": "Test"}).json()
    assert client.get("/api/conversations").json()[0]["id"] == created["id"]
    assert client.patch(f"/api/conversations/{created['id']}", json={"title": "Renamed"}).status_code == 200
    assert client.delete(f"/api/conversations/{created['id']}").status_code == 200
    assert client.get(f"/api/conversations/{created['id']}").status_code == 404


def test_chat_requires_model(client):
    created = client.post("/api/conversations", json={"title": "Test"}).json()
    response = client.post("/api/chat", json={"conversation_id": created["id"], "content": "hi"})
    assert response.status_code == 409


def test_job_rejects_missing_files(client):
    response = client.post("/api/jobs", json={"config": {"train_files": ["missing.bin"], "eval_files": ["missing.bin"]}})
    assert response.status_code == 400


def test_cross_origin_write_blocked(client):
    response = client.post("/api/conversations", json={"title": "x"}, headers={"Origin": "https://evil.example"})
    assert response.status_code == 403


def test_chat_stream_with_tiny_model(tmp_path):
    smoke = run_smoke(tmp_path / "smoke")
    app = create_app(tmp_path / "state")
    with TestClient(app) as client:
        best = str(Path(smoke["output"]) / "run" / "best")
        response = client.post("/api/model/load", json={"path": best, "device": "cpu", "quantization": "none"})
        assert response.status_code == 200, response.text
        conversation = client.post("/api/conversations", json={"title": "New chat"}).json()
        with client.stream("POST", "/api/chat", json={"conversation_id": conversation["id"], "content": "hello", "max_new_tokens": 4, "temperature": 0}) as stream:
            assert stream.status_code == 200
            body = "".join(stream.iter_text())
        assert "event: done" in body
        stored = client.get(f"/api/conversations/{conversation['id']}").json()
        assert len(stored["messages"]) == 2
