import json
import time
from threading import Event, Lock

import pytest

from myst.server.jobs import JobManager


def stream_recipe(output):
    return {
        "train_files": [], "eval_files": [], "output_dir": str(output),
        "mode": "pretrain", "backend": "native", "preset": "tiny",
        "sequence_length": 8, "max_steps": 2, "micro_batch_size": 1,
        "gradient_accumulation_steps": 1, "learning_rate": 1e-3, "warmup_steps": 0,
        "save_every": 1, "eval_every": 1, "log_every": 1, "max_eval_batches": 1,
        "device": "cpu", "precision": "fp32", "gradient_checkpointing": False,
        "stream": {
            "revision": "a" * 40, "eval_fraction": 0.25, "max_records": 50,
            "max_document_tokens": 64, "tokenizer_records": 24, "vocab_size": 512,
        },
    }


def wait_for_job(manager, identifier, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        item = manager.get(identifier)
        if item["status"] not in ("queued", "running", "paused"):
            return item
        time.sleep(0.01)
    raise AssertionError(f"Job did not finish: {manager.get(identifier)}")


class FakeRuntime:
    def __init__(self):
        self.state = {"path": "/models/previous", "device": "cpu", "quantization": "none", "attn_backend": "sdpa"}
        self.restore_calls = []

    def checkpoint_state(self):
        return dict(self.state) if self.state else None

    def unload(self):
        self.state = None

    def load(self, **state):
        self.state = dict(state)
        self.restore_calls.append(dict(state))
        return {"loaded": True}


def test_job_waits_for_active_operation_and_restores_model(tmp_path, monkeypatch):
    train_file = tmp_path / "train.bin"
    eval_file = tmp_path / "eval.bin"
    tokenizer_dir = tmp_path / "tokenizer"
    train_file.write_bytes(b"train")
    eval_file.write_bytes(b"eval")
    tokenizer_dir.mkdir()
    lock = Lock()
    runtime = FakeRuntime()
    manager = JobManager(tmp_path / "state", lock, runtime)
    started = Event()

    def fake_train(config, cancel, pause, callback):
        started.set()
        return {"status": "completed", "steps": 1, "checkpoint": config.output_dir}

    monkeypatch.setattr("myst.server.jobs.train", fake_train)
    lock.acquire()
    try:
        item = manager.submit({
            "train_files": [str(train_file)], "eval_files": [str(eval_file)],
                "output_dir": str(tmp_path / "output"), "max_steps": 1, "tokenizer_dir": str(tokenizer_dir),
                "warmup_steps": 0, "save_every": 1, "eval_every": 1, "log_every": 1,
        })
        assert not started.wait(0.25)
        assert manager.get(item["id"])["status"] == "queued"
    finally:
        lock.release()
    try:
        assert started.wait(2)
        deadline = time.monotonic() + 2
        while manager.get(item["id"])["status"] in ("queued", "running") and time.monotonic() < deadline:
            time.sleep(0.01)
        assert manager.get(item["id"])["status"] == "completed"
        assert runtime.restore_calls == [{
            "path": "/models/previous", "device": "cpu", "quantization": "none", "attn_backend": "sdpa",
        }]
    finally:
        manager.shutdown()


def test_streaming_job_runs_offline_with_empty_local_file_lists(tmp_path, monkeypatch):
    rows = [
        {"id": f"doc-{index}", "text": f"document {index}\n" + "def add(a, b): return a + b\n" * 8}
        for index in range(48)
    ]
    monkeypatch.setattr("myst.data.streaming._load_records", lambda subset, revision: iter(rows))
    manager = JobManager(tmp_path / "state", Lock())
    output = tmp_path / "stream-output"
    try:
        submitted = manager.submit(stream_recipe(output))
        assert submitted["config"]["train_files"] == []
        assert submitted["config"]["eval_files"] == []
        item = wait_for_job(manager, submitted["id"])
        assert item["status"] == "completed", item["error"]
        assert item["result"]["tokens_processed"] == 16
        assert item["result"]["stream"]["train"]["windows_yielded"] == 2
        assert item["result"]["stream"]["eval"]["cached_batches"] == 1
        assert not list(output.rglob("*.jsonl"))
        assert not list(output.rglob("*.bin"))
        assert {event["event"] for event in manager.events(submitted["id"])} >= {
            "ready", "checkpoint", "evaluation", "done",
        }
    finally:
        manager.shutdown()


@pytest.mark.parametrize("existing", ["missing", "empty", "checkpoint", "incomplete", "requested-resume"])
def test_auto_training_selects_resume_conservatively(tmp_path, monkeypatch, existing):
    output = tmp_path / "auto-output"
    if existing == "empty":
        output.mkdir()
    elif existing == "checkpoint":
        output.mkdir()
        (output / "training_state.pt").write_bytes(b"checkpoint marker; worker is stopped")
    elif existing == "incomplete":
        output.mkdir()
        (output / "model.safetensors").write_bytes(b"incomplete weights")

    recipe = tmp_path / "auto.json"
    recipe_config = stream_recipe(output)
    if existing == "requested-resume":
        recipe_config["resume"] = True
    recipe.write_text(json.dumps(recipe_config))
    settings = {"auto_train": False}
    manager = JobManager(tmp_path / "state", Lock(), settings_provider=lambda: settings)
    manager.shutdown()  # Unit-test the scheduling decision without running its worker.
    settings.update({
        "auto_train": True, "auto_train_consent": True, "auto_train_config": str(recipe),
        "idle_minutes": 1, "require_ac": True,
    })
    monkeypatch.setattr("myst.server.jobs.snapshot", lambda: {
        "idle_seconds": 3600, "on_ac_power": True, "vram_free_gb": 32,
    })
    try:
        manager._auto_once()
        items = manager.list()
        if existing in ("incomplete", "requested-resume"):
            assert items == []
            expected = "refuses to overwrite" if existing == "incomplete" else "requests resume"
            assert expected in manager.auto_state["last_error"]
        else:
            assert len(items) == 1
            assert items[0]["source"] == "auto"
            assert items[0]["config"]["resume"] is (existing == "checkpoint")
            assert manager.auto_state["last_error"] is None
    finally:
        manager.shutdown()


def test_submit_rejects_resume_without_checkpoint(tmp_path):
    manager = JobManager(tmp_path / "state", Lock())
    try:
        config = stream_recipe(tmp_path / "missing")
        config["resume"] = True
        with pytest.raises(ValueError, match="Resume requires an existing checkpoint"):
            manager.submit(config)
        assert manager.list() == []
    finally:
        manager.shutdown()
