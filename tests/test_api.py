import copy
import os
import subprocess
import sys
import time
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
    assert settings["generated_python_consent"] is False
    response = client.put("/api/settings", json={"temperature": 0.2})
    assert response.status_code == 200
    assert client.get("/api/settings").json()["temperature"] == 0.2


@pytest.mark.parametrize("body", [
    {"temperature": -0.1},
    {"temperature": True},
    {"top_p": 0},
    {"max_new_tokens": True},
    {"max_new_tokens": 0},
    {"idle_minutes": -2},
    {"verification_timeout_seconds": 30},
    {"generated_python_consent": 1},
    {"unknown": True},
])
def test_settings_reject_invalid_values(client, body):
    assert client.put("/api/settings", json=body).status_code == 400


def test_auto_training_consent_cannot_be_revoked_while_enabled(client):
    assert client.put("/api/settings", json={"auto_train_consent": True}).status_code == 200
    assert client.put("/api/settings", json={"auto_train": True}).status_code == 200
    assert client.put("/api/settings", json={"auto_train_consent": False}).status_code == 400
    settings = client.get("/api/settings").json()
    assert settings["auto_train"] is True and settings["auto_train_consent"] is True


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


def test_stream_job_api_validates_limits_and_resume(client, tmp_path, monkeypatch):
    calls = []

    def fake_train(config, cancel, pause, callback):
        calls.append(config)
        return {
            "status": "completed", "steps": config.max_steps, "tokens_processed": 0,
            "evaluation": {}, "checkpoint": config.output_dir, "best_checkpoint": None,
        }

    monkeypatch.setattr("myst.server.jobs.train", fake_train)
    config = {
        "train_files": [], "eval_files": [], "output_dir": str(tmp_path / "api-stream"),
        "preset": "tiny", "sequence_length": 8, "max_steps": 1,
        "stream": {
            "revision": "a" * 40, "max_records": 50, "max_document_tokens": 64,
            "tokenizer_records": 24, "vocab_size": 512,
        },
    }
    response = client.post("/api/jobs", json={"config": config})
    assert response.status_code == 201, response.text
    identifier = response.json()["id"]
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        item = client.get(f"/api/jobs/{identifier}").json()
        if item["status"] not in ("queued", "running", "paused"):
            break
        time.sleep(0.01)
    assert item["status"] == "completed", item
    assert item["config"]["train_files"] == item["config"]["eval_files"] == []
    assert len(calls) == 1

    invalid = copy.deepcopy(config)
    invalid["stream"]["max_records"] = None
    response = client.post("/api/jobs", json={"config": invalid})
    assert response.status_code == 400
    assert "max_records" in response.json()["detail"]

    invalid = copy.deepcopy(config)
    invalid["resume"] = True
    response = client.post("/api/jobs", json={"config": invalid})
    assert response.status_code == 400
    assert "Resume requires an existing checkpoint" in response.json()["detail"]
    assert len(calls) == 1
    assert len(client.get("/api/jobs").json()) == 1


def test_cross_origin_write_blocked(client):
    response = client.post("/api/conversations", json={"title": "x"}, headers={"Origin": "https://evil.example"})
    assert response.status_code == 403


def test_local_origin_requires_same_host_or_explicit_allowlist(client, monkeypatch):
    response = client.post("/api/conversations", json={"title": "x"}, headers={"Origin": "http://localhost:9999"})
    assert response.status_code == 403
    monkeypatch.setenv("MYST_ALLOWED_ORIGINS", "https://trusted.example")
    response = client.post("/api/conversations", json={"title": "x"}, headers={"Origin": "https://trusted.example"})
    assert response.status_code == 201


def test_scene_presets_and_validation_run_without_a_model(client):
    presets = client.get("/api/scenes/presets").json()
    assert len(presets) >= 5
    wave = client.get("/api/scenes/presets/wave").json()
    assert wave["valid"] is True
    assert wave["stats"]["triangles"] == 3528
    invalid = client.post("/api/scenes/validate", json={"scene": {"schema": "wrong", "objects": []}})
    assert invalid.status_code == 200
    assert invalid.json()["valid"] is False
    assert any(check["status"] == "failed" for check in invalid.json()["checks"])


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
        assert '"verification"' in body
        stored = client.get(f"/api/conversations/{conversation['id']}").json()
        assert len(stored["messages"]) == 2
        report = stored["messages"][1]["metrics"]["verification"]
        assert {'request_contract', 'context_budget', 'response_contract'} <= {check['id'] for check in report['checks']}
        rejected = client.post("/api/chat", json={"conversation_id": conversation["id"], "content": "<|end|>", "max_new_tokens": 4})
        assert rejected.status_code == 400
        assert rejected.json()["verification"]["status"] == "failed"
        assert len(client.get(f"/api/conversations/{conversation['id']}").json()["messages"]) == 2
        oversized = client.post("/api/chat", json={"conversation_id": conversation["id"], "content": "hello " * 1000, "max_new_tokens": 4})
        assert oversized.status_code == 413
        assert len(client.get(f"/api/conversations/{conversation['id']}").json()["messages"]) == 2


def test_chat_preparation_exception_releases_operation_lock(tmp_path, monkeypatch):
    smoke = run_smoke(tmp_path / "smoke")
    app = create_app(tmp_path / "state")
    with TestClient(app, raise_server_exceptions=False) as client:
        best = str(Path(smoke["output"]) / "run" / "best")
        assert client.post("/api/model/load", json={"path": best, "device": "cpu", "quantization": "none"}).status_code == 200
        conversation = client.post("/api/conversations", json={"title": "Test"}).json()
        payload = {"conversation_id": conversation["id"], "content": "hello", "max_new_tokens": 2}
        original_settings = app.state.storage.settings
        def broken_settings():
            raise RuntimeError("settings read failed")
        monkeypatch.setattr(app.state.storage, "settings", broken_settings)
        assert client.post("/api/chat", json=payload).status_code == 500
        monkeypatch.setattr(app.state.storage, "settings", original_settings)
        def stop_preparation(*args, **kwargs):
            raise ValueError("preparation stopped")
        monkeypatch.setattr(app.state.runtime, "prepare_messages", stop_preparation)
        response = client.post("/api/chat", json=payload)
        assert response.status_code == 400
        assert "preparation stopped" in response.text


def test_server_import_has_no_global_state_side_effects(tmp_path):
    home = tmp_path / "import-state"
    environment = {**os.environ, "MYST_HOME": str(home)}
    completed = subprocess.run(
        [sys.executable, "-c", "import myst.server.app as module; assert not hasattr(module, 'app')"],
        env=environment, capture_output=True, text=True, timeout=60, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert not home.exists()


def test_evaluation_start_failure_releases_operation_lock(tmp_path, monkeypatch):
    import myst.server.app as server_module

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    dataset = tmp_path / "eval.jsonl"
    dataset.write_text("{}\n")
    app = create_app(tmp_path / "state")
    original_write = server_module.write_json_atomic
    with TestClient(app, raise_server_exceptions=False) as client:
        def broken_write(*args, **kwargs):
            raise OSError("disk full")
        monkeypatch.setattr(server_module, "write_json_atomic", broken_write)
        response = client.post("/api/evaluations", json={
            "checkpoint": str(checkpoint), "dataset": str(dataset), "task": "exact",
            "limit": 1, "max_new_tokens": 1,
        })
        assert response.status_code == 500
        monkeypatch.setattr(server_module, "write_json_atomic", original_write)
        response = client.post("/api/model/load", json={"path": str(checkpoint), "device": "cpu"})
        assert response.status_code == 400
