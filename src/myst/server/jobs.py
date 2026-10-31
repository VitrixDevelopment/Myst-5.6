"""Single-worker, resource-aware training queue with explicit auto-training consent."""

from __future__ import annotations

import hashlib
import json
import queue
import time
import uuid
from pathlib import Path
from threading import Event, Lock, Thread

from myst.hardware import snapshot
from myst.model.checkpoint import write_json_atomic
from myst.training.config import TrainConfig
from myst.training.trainer import train

DEFAULT_SETTINGS = {
    "system_prompt": "You are Myst, a local coding and reasoning assistant. Give accurate, concise answers. Explain important steps and assumptions. State uncertainty.",
    "temperature": 0.6, "top_p": 0.9, "max_new_tokens": 512,
    "auto_train": False, "auto_train_config": "", "auto_train_consent": False,
    "idle_minutes": 10, "require_ac": True, "min_free_vram_gb": 10,
    "auto_train_interval_hours": 24,
}


class JobManager:
    def __init__(self, directory: Path, operation_lock: Lock, runtime=None, settings_provider=None):
        self.directory = directory / "jobs"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.operation_lock = operation_lock
        self.runtime = runtime
        self.settings_provider = settings_provider or (lambda: DEFAULT_SETTINGS.copy())
        self.items: dict[str, dict] = {}
        self.controls: dict[str, dict] = {}
        self.queue: queue.Queue[str] = queue.Queue()
        self.stop = Event()
        self.lock = Lock()
        self.auto_state = {"last_fingerprint": None, "last_attempt": 0, "last_error": None}
        state_path = self.directory / "auto_state.json"
        if state_path.exists():
            try:
                self.auto_state.update(json.loads(state_path.read_text()))
            except ValueError:
                pass
        for path in self.directory.glob("*/job.json"):
            try:
                item = json.loads(path.read_text())
                if item["status"] in ("queued", "running", "paused"):
                    item["status"] = "interrupted"
                    item["error"] = "Application restarted. Resume explicitly from the last checkpoint."
                    write_json_atomic(path, item)
                self.items[item["id"]] = item
            except (OSError, ValueError, KeyError):
                continue
        self.worker = Thread(target=self._work, name="myst-training", daemon=True)
        self.worker.start()
        self.auto = Thread(target=self._auto, name="myst-auto-scheduler", daemon=True)
        self.auto.start()

    def persist(self, item: dict):
        write_json_atomic(self.directory / item["id"] / "job.json", item)

    def list(self) -> list[dict]:
        with self.lock:
            return sorted(self.items.values(), key=lambda x: x["created"], reverse=True)

    def get(self, identifier: str) -> dict | None:
        with self.lock:
            return self.items.get(identifier)

    def submit(self, config: dict, source: str = "manual") -> dict:
        validated = TrainConfig(**config)
        identifier = str(uuid.uuid4())
        item = {"id": identifier, "name": Path(validated.output_dir).name or "training",
                "status": "queued", "source": source, "created": time.time(), "updated": time.time(),
                "config": validated.to_dict(), "progress": None, "error": None, "result": None}
        with self.lock:
            self.items[identifier] = item
            self.controls[identifier] = {"cancel": Event(), "pause": Event()}
        self.persist(item)
        (self.directory / identifier / "events.jsonl").write_text("", encoding="utf-8")
        self.queue.put(identifier)
        return item

    def control(self, identifier: str, action: str) -> dict:
        with self.lock:
            item = self.items.get(identifier)
            controls = self.controls.get(identifier)
            if item is None:
                raise KeyError("Job not found")
            if action == "cancel":
                if item["status"] in ("queued", "running", "paused"):
                    controls["cancel"].set()
                    controls["pause"].clear()
                    if item["status"] == "queued":
                        item["status"] = "cancelled"
            elif action in ("pause", "resume"):
                if item["status"] not in ("running", "paused"):
                    raise ValueError("Only a running job can be paused or resumed.")
                if action == "pause":
                    controls["pause"].set()
                    item["status"] = "paused"
                else:
                    controls["pause"].clear()
                    item["status"] = "running"
            else:
                raise ValueError("Unknown job action.")
            item["updated"] = time.time()
            self.persist(item)
            return item

    def events(self, identifier: str, tail: int = 100) -> list[dict]:
        path = self.directory / identifier / "events.jsonl"
        if not path.exists():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()[-tail:]
        return [json.loads(line) for line in lines if line.strip()]

    def _emit(self, identifier: str, event: dict):
        with self.lock:
            item = self.items[identifier]
            if event["event"] == "progress":
                item["progress"] = event
            if event["event"] == "checkpoint":
                item["last_checkpoint"] = event["path"]
            item["updated"] = time.time()
            self.persist(item)
            with (self.directory / identifier / "events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event) + "\n")

    def _work(self):
        while not self.stop.is_set():
            try:
                identifier = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            controls = self.controls[identifier]
            if controls["cancel"].is_set():
                self.queue.task_done()
                continue
            if not self.operation_lock.acquire(blocking=False):
                with self.lock:
                    self.items[identifier].update(status="failed", error="Another model operation is active. Retry when idle.")
                    self.persist(self.items[identifier])
                self.queue.task_done()
                continue
            try:
                if self.runtime is not None:
                    self.runtime.unload()
                with self.lock:
                    self.items[identifier]["status"] = "running"
                    self.persist(self.items[identifier])
                config = TrainConfig(**self.items[identifier]["config"])
                result = train(config, controls["cancel"], controls["pause"], lambda e, job_id=identifier: self._emit(job_id, e))
                with self.lock:
                    self.items[identifier].update(status=result["status"], result=result)
                    self.persist(self.items[identifier])
            except Exception as exc:
                with self.lock:
                    self.items[identifier].update(status="failed", error=f"{type(exc).__name__}: {exc}")
                    self.persist(self.items[identifier])
            finally:
                self.operation_lock.release()
                self.queue.task_done()

    def _fingerprint(self, config_path: Path) -> str:
        digest = hashlib.sha256(config_path.read_bytes())
        config = TrainConfig(**json.loads(config_path.read_text()))
        for name in [*config.train_files, *config.eval_files]:
            path = Path(name)
            stat = path.stat()
            digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        return digest.hexdigest()

    def _auto_once(self):
        settings = {**DEFAULT_SETTINGS, **self.settings_provider()}
        if not settings["auto_train"] or not settings["auto_train_consent"]:
            return
        if any(item["status"] in ("queued", "running", "paused") for item in self.list()):
            return
        path = Path(str(settings["auto_train_config"])).expanduser()
        if not path.is_file():
            self.auto_state["last_error"] = "Auto-training config file not found."
            return
        try:
            fingerprint = self._fingerprint(path)
            now = time.time()
            interval = float(settings["auto_train_interval_hours"]) * 3600
            if fingerprint == self.auto_state["last_fingerprint"] and now - self.auto_state["last_attempt"] < interval:
                return
            system = snapshot()
            idle = system.get("idle_seconds")
            if idle is None or idle < float(settings["idle_minutes"]) * 60:
                return
            if settings["require_ac"] and system.get("on_ac_power") is False:
                return
            config = TrainConfig(**json.loads(path.read_text()))
            if config.backend in ("qlora", "unsloth") and (system.get("vram_free_gb") or 0) < float(settings["min_free_vram_gb"]):
                return
            if not self.operation_lock.acquire(blocking=False):
                return
            self.operation_lock.release()
            config.resume = True
            self.submit(config.to_dict(), source="auto")
            self.auto_state.update(last_fingerprint=fingerprint, last_attempt=now, last_error=None)
            write_json_atomic(self.directory / "auto_state.json", self.auto_state)
        except Exception as exc:
            self.auto_state["last_error"] = f"{type(exc).__name__}: {exc}"
            write_json_atomic(self.directory / "auto_state.json", self.auto_state)

    def _auto(self):
        while not self.stop.is_set():
            try:
                self._auto_once()
            except Exception:
                pass
            self.stop.wait(15)

    def shutdown(self):
        self.stop.set()
        for controls in self.controls.values():
            controls["cancel"].set()
            controls["pause"].clear()
