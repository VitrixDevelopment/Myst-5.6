"""FastAPI application. Default deployment is loopback-only; no cloud calls."""

from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Literal
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
    field_validator,
)

from myst import __version__
from myst.hardware import snapshot
from myst.inference import ModelRuntime
from myst.model.checkpoint import write_json_atomic
from myst.paths import state_home
from myst.server.jobs import DEFAULT_SETTINGS, JobManager
from myst.server.storage import Storage
from myst.verification import (
    VerificationEngine,
    build_verification_prompt,
    classify_request,
    get_scene_preset,
    list_scene_presets,
    strip_workbench_blocks,
    validate_scene,
)

STATIC = Path(__file__).parent / "static"


class LoadModel(BaseModel):
    path: str = Field(min_length=1, max_length=2048)
    device: str = "auto"
    quantization: str = "auto"
    attention: str = "sdpa"


class ConversationCreate(BaseModel):
    title: str = Field(default="New chat", min_length=1, max_length=100)

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank.")
        return value


class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=100)

    @field_validator("title")
    @classmethod
    def title_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Title cannot be blank.")
        return value


class ChatRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=128)
    content: str = Field(min_length=1, max_length=32768)
    temperature: float | None = Field(default=None, ge=0, le=2, allow_inf_nan=False)
    top_p: float | None = Field(default=None, gt=0, le=1, allow_inf_nan=False)
    max_new_tokens: int | None = Field(default=None, ge=1, le=4096)
    mode: Literal["auto", "reasoning", "code", "scene"] = "auto"

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message cannot be blank.")
        return value

    @field_validator("temperature", "top_p", mode="before")
    @classmethod
    def reject_boolean_sampling_values(cls, value):
        if isinstance(value, bool):
            raise ValueError("Sampling values must be numbers, not booleans.")
        return value


class SettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_prompt: str = Field(default=DEFAULT_SETTINGS["system_prompt"], min_length=1, max_length=8000)
    temperature: float = Field(default=DEFAULT_SETTINGS["temperature"], ge=0, le=2, allow_inf_nan=False)
    top_p: float = Field(default=DEFAULT_SETTINGS["top_p"], gt=0, le=1, allow_inf_nan=False)
    max_new_tokens: StrictInt = Field(default=DEFAULT_SETTINGS["max_new_tokens"], ge=1, le=4096)
    verification_timeout_seconds: StrictInt = Field(default=DEFAULT_SETTINGS["verification_timeout_seconds"], ge=1, le=10)
    generated_python_consent: StrictBool = DEFAULT_SETTINGS["generated_python_consent"]
    auto_train: StrictBool = DEFAULT_SETTINGS["auto_train"]
    auto_train_config: str = Field(default=DEFAULT_SETTINGS["auto_train_config"], max_length=2048)
    auto_train_consent: StrictBool = DEFAULT_SETTINGS["auto_train_consent"]
    idle_minutes: StrictInt = Field(default=DEFAULT_SETTINGS["idle_minutes"], ge=1, le=10080)
    require_ac: StrictBool = DEFAULT_SETTINGS["require_ac"]
    min_free_vram_gb: float = Field(default=DEFAULT_SETTINGS["min_free_vram_gb"], ge=0, le=1024, allow_inf_nan=False)
    auto_train_interval_hours: StrictInt = Field(default=DEFAULT_SETTINGS["auto_train_interval_hours"], ge=1, le=8760)

    @field_validator("system_prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("System prompt cannot be blank.")
        return value

    @field_validator("temperature", "top_p", "min_free_vram_gb", mode="before")
    @classmethod
    def reject_boolean_numbers(cls, value):
        if isinstance(value, bool):
            raise ValueError("Expected a number, not a boolean.")
        return value


class JobRequest(BaseModel):
    config: dict


class JobControl(BaseModel):
    action: str


class EvaluationRequest(BaseModel):
    checkpoint: str = Field(min_length=1, max_length=2048)
    dataset: str = Field(min_length=1, max_length=2048)
    task: Literal["gsm8k", "exact", "loss"] = "gsm8k"
    limit: int = Field(default=100, ge=1, le=10000)
    max_new_tokens: int = Field(default=512, ge=1, le=4096)


class SceneValidationRequest(BaseModel):
    scene: dict


def _validation_detail(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors())


def create_app(home: str | Path | None = None) -> FastAPI:
    directory = Path(home) if home else state_home()
    storage = Storage(directory)
    runtime = ModelRuntime()
    operation_lock = Lock()
    settings = {**DEFAULT_SETTINGS, **storage.settings()}
    manager = JobManager(directory, operation_lock, runtime, lambda: {**DEFAULT_SETTINGS, **storage.settings()})
    active_cancel: Event | None = None
    eval_dir = directory / "evaluations"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        for path in eval_dir.glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("status") == "running":
                    record.update(status="interrupted", error="Application restarted before evaluation completed.")
                    write_json_atomic(path, record)
            except (OSError, ValueError):
                continue
        yield
        manager.shutdown()
        if active_cancel:
            active_cancel.set()

    app = FastAPI(title="Myst Local", version=__version__, lifespan=lifespan)
    app.state.storage = storage
    app.state.runtime = runtime
    app.state.jobs = manager

    @app.middleware("http")
    async def local_origin_guard(request: Request, call_next):
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            if origin:
                parsed = urlparse(origin)
                allowed = {request.headers.get("host", ""), request.url.netloc}
                for item in os.environ.get("MYST_ALLOWED_ORIGINS", "").split(","):
                    item = item.strip()
                    if item:
                        extra = urlparse(item if "://" in item else f"//{item}")
                        allowed.add(extra.netloc or item)
                if parsed.netloc not in allowed:
                    return JSONResponse({"detail": "Cross-origin writes are not allowed."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "local": True,
                "verification": "python", "scene_schema": "myst.scene.v1"}

    @app.get("/api/system")
    def system():
        return snapshot()

    @app.get("/api/model")
    def model_info():
        return runtime.info()

    @app.post("/api/model/load")
    def load_model(body: LoadModel):
        if not operation_lock.acquire(blocking=False):
            raise HTTPException(409, "Training or generation is active. Wait for it to finish.")
        try:
            return runtime.load(body.path, body.device, body.quantization, body.attention)
        except Exception as exc:
            raise HTTPException(400, f"{type(exc).__name__}: {exc}") from exc
        finally:
            operation_lock.release()

    @app.post("/api/model/unload")
    def unload_model():
        if not operation_lock.acquire(blocking=False):
            raise HTTPException(409, "Model is busy.")
        try:
            runtime.unload()
            return {"loaded": False}
        finally:
            operation_lock.release()

    @app.get("/api/settings")
    def get_settings():
        return {**DEFAULT_SETTINGS, **storage.settings()}

    @app.put("/api/settings")
    def put_settings(body: dict):
        try:
            parsed = SettingsUpdate.model_validate(body)
        except ValidationError as exc:
            raise HTTPException(400, _validation_detail(exc)) from exc
        updates = parsed.model_dump(exclude_unset=True)
        candidate = {**settings, **updates}
        if candidate["auto_train"] and not candidate["auto_train_consent"]:
            raise HTTPException(400, "Auto-training requires explicit consent and cannot remain enabled without it.")
        storage.update_settings(updates)
        settings.clear()
        settings.update(candidate)
        return {**DEFAULT_SETTINGS, **storage.settings()}

    @app.get("/api/conversations")
    def list_conversations():
        return storage.list_conversations()

    @app.post("/api/conversations", status_code=201)
    def create_conversation(body: ConversationCreate):
        return storage.create_conversation(body.title)

    @app.get("/api/conversations/{identifier}")
    def get_conversation(identifier: str):
        item = storage.get_conversation(identifier)
        if item is None:
            raise HTTPException(404, "Conversation not found")
        return item

    @app.patch("/api/conversations/{identifier}")
    def rename_conversation(identifier: str, body: ConversationRename):
        if not storage.rename_conversation(identifier, body.title):
            raise HTTPException(404, "Conversation not found")
        return {"ok": True}

    @app.delete("/api/conversations/{identifier}")
    def delete_conversation(identifier: str):
        if not storage.delete_conversation(identifier):
            raise HTTPException(404, "Conversation not found")
        return {"ok": True}

    @app.post("/api/chat/stop")
    def stop_chat():
        if active_cancel:
            active_cancel.set()
        return {"ok": True}

    @app.post("/api/chat")
    async def chat(body: ChatRequest, request: Request):
        nonlocal active_cancel
        conversation = storage.get_conversation(body.conversation_id)
        if conversation is None:
            raise HTTPException(404, "Conversation not found")
        if runtime.model is None:
            raise HTTPException(409, "No model loaded. Open Model setup and load a checkpoint.")
        if not operation_lock.acquire(blocking=False):
            raise HTTPException(409, "Myst is busy with another operation.")
        worker_started = False
        cancel = None
        try:
            current = {**DEFAULT_SETTINGS, **storage.settings()}
            options = {
                "max_new_tokens": body.max_new_tokens if body.max_new_tokens is not None else current["max_new_tokens"],
                "temperature": body.temperature if body.temperature is not None else current["temperature"],
                "top_p": body.top_p if body.top_p is not None else current["top_p"],
            }
            engine = VerificationEngine(current["verification_timeout_seconds"],
                                        generated_python_consent=current["generated_python_consent"])
            intents = classify_request(body.content, body.mode)
            system_prompt = build_verification_prompt(
                current["system_prompt"], intents,
                generated_python_consent=current["generated_python_consent"],
            )
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend({"role": message["role"], "content": message["content"]}
                            for message in conversation["messages"][-64:] if message["role"] in ("user", "assistant"))
            messages.append({"role": "user", "content": body.content})
            prepared = None
            preparation_error = None
            for compact in (False, True):
                messages[0]["content"] = build_verification_prompt(
                    current["system_prompt"], intents, compact=compact,
                    generated_python_consent=current["generated_python_consent"],
                )
                try:
                    prepared = runtime.prepare_messages(messages, **options)
                    break
                except Exception as exc:
                    preparation_error = exc
                    if "exceeds context" not in str(exc) or compact:
                        break
            if prepared is None:
                report = engine.preflight(body.content, body.mode, context=runtime.context,
                                          max_new_tokens=options["max_new_tokens"], preparation_error=str(preparation_error))
                status = 413 if "exceeds context" in str(preparation_error) else 400
                return JSONResponse({"detail": str(preparation_error), "verification": report}, status_code=status)
            preflight = engine.preflight(
                body.content, body.mode, prompt_tokens=prepared.prompt_tokens,
                context=runtime.context, max_new_tokens=options["max_new_tokens"],
                dropped_messages=prepared.dropped_messages,
            )
            if preflight["status"] == "failed":
                return JSONResponse({"detail": "Request preflight failed.", "verification": preflight}, status_code=400)
            storage.add_message(body.conversation_id, "user", body.content)
            if conversation["title"] == "New chat":
                storage.rename_conversation(body.conversation_id, body.content.strip()[:60])
            cancel = Event()
            active_cancel = cancel
            queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def worker():
                nonlocal active_cancel
                text = ""
                done_event = None
                try:
                    for event in runtime.generate(prepared.messages, cancel_event=cancel, **options):
                        if event["event"] == "token":
                            text = event["text"] if event.get("replace") else text + event["text"]
                            loop.call_soon_threadsafe(queue.put_nowait, event)
                        elif event["event"] == "done":
                            text = event["text"]
                            done_event = event
                    if done_event is not None:
                        if done_event["finish_reason"] == "cancelled" and not text:
                            report = {**preflight, "status": "unverified",
                                      "scope": "Generation was cancelled before a response was produced."}
                        else:
                            loop.call_soon_threadsafe(queue.put_nowait, {"event": "verifying", "verification_id": preflight["id"]})
                            report = engine.verify_response(body.content, text, body.mode, preflight)
                        done_event.update(text=text, display_text=strip_workbench_blocks(text),
                                          verification=report, dropped_messages=prepared.dropped_messages)
                        loop.call_soon_threadsafe(queue.put_nowait, done_event)
                        if text:
                            storage.add_message(body.conversation_id, "assistant", text, done_event)
                except Exception as exc:
                    detail = f"{type(exc).__name__}: {exc}"
                    if text:
                        partial_report = {**preflight, "status": "unverified",
                                          "scope": "Generation stopped before response verification completed."}
                        storage.add_message(body.conversation_id, "assistant", text,
                                            {"partial": True, "error": detail, "verification": partial_report})
                    loop.call_soon_threadsafe(queue.put_nowait, {"event": "error", "detail": detail})
                finally:
                    if active_cancel is cancel:
                        active_cancel = None
                    operation_lock.release()
                    loop.call_soon_threadsafe(queue.put_nowait, {"event": "__end__"})

            try:
                Thread(target=worker, name="myst-generation", daemon=True).start()
                worker_started = True
            except Exception:
                active_cancel = None
                raise

            async def stream():
                try:
                    while True:
                        if await request.is_disconnected():
                            cancel.set()
                            break
                        try:
                            event = await asyncio.wait_for(queue.get(), timeout=0.25)
                        except TimeoutError:
                            continue
                        if event["event"] == "__end__":
                            break
                        yield f"event: {event['event']}\ndata: {json.dumps(event, allow_nan=False)}\n\n"
                finally:
                    cancel.set()

            return StreamingResponse(stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})
        finally:
            if not worker_started:
                if cancel is not None and active_cancel is cancel:
                    active_cancel = None
                operation_lock.release()

    @app.get("/api/scenes/presets")
    def scenes():
        return list_scene_presets()

    @app.get("/api/scenes/presets/{identifier}")
    def scene_preset(identifier: str):
        try:
            return get_scene_preset(identifier)
        except KeyError as exc:
            raise HTTPException(404, "Scene preset not found") from exc

    @app.post("/api/scenes/validate")
    def validate_scene_endpoint(body: SceneValidationRequest):
        return validate_scene(body.scene)

    @app.get("/api/jobs")
    def list_jobs():
        return manager.list()

    @app.post("/api/jobs", status_code=201)
    def create_job(body: JobRequest):
        try:
            return manager.submit(body.config)
        except Exception as exc:
            raise HTTPException(400, f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/jobs/{identifier}")
    def get_job(identifier: str):
        item = manager.get(identifier)
        if item is None:
            raise HTTPException(404, "Job not found")
        return item

    @app.get("/api/jobs/{identifier}/events")
    def job_events(identifier: str):
        if manager.get(identifier) is None:
            raise HTTPException(404, "Job not found")
        return manager.events(identifier)

    @app.post("/api/jobs/{identifier}/control")
    def control_job(identifier: str, body: JobControl):
        try:
            return manager.control(identifier, body.action)
        except KeyError as exc:
            raise HTTPException(404, "Job not found") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    def evaluation_records() -> list[dict]:
        records = []
        for path in eval_dir.glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                record.pop("predictions", None)
                records.append(record)
            except (OSError, ValueError):
                continue
        return sorted(records, key=lambda record: record.get("created", 0), reverse=True)

    @app.get("/api/evaluations")
    def list_evaluations():
        return evaluation_records()

    @app.get("/api/evaluations/{identifier}")
    def get_evaluation(identifier: str):
        try:
            normalized = str(uuid.UUID(identifier))
        except ValueError as exc:
            raise HTTPException(404, "Evaluation not found") from exc
        path = eval_dir / f"{normalized}.json"
        if not path.is_file():
            raise HTTPException(404, "Evaluation not found")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise HTTPException(500, "Evaluation record is corrupt") from exc

    @app.post("/api/evaluations", status_code=202)
    def start_evaluation(body: EvaluationRequest):
        checkpoint = Path(body.checkpoint).expanduser()
        dataset = Path(body.dataset).expanduser()
        if not checkpoint.is_dir():
            raise HTTPException(400, f"Checkpoint directory not found: {checkpoint}")
        if not dataset.is_file():
            raise HTTPException(400, f"Evaluation dataset not found: {dataset}")
        if not operation_lock.acquire(blocking=False):
            raise HTTPException(409, "Myst is busy.")
        identifier = str(uuid.uuid4())
        record = {"id": identifier, "status": "running", "created": time.time(), "request": body.model_dump()}
        worker_started = False
        try:
            write_json_atomic(eval_dir / f"{identifier}.json", record)
            previous = runtime.checkpoint_state()

            def worker():
                try:
                    from myst.evaluation import evaluate
                    runtime.unload()
                    runtime.load(body.checkpoint)
                    result = evaluate(runtime, dataset, body.task, body.limit, body.max_new_tokens)
                    record.update(status="completed", **result)
                except Exception as exc:
                    record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                finally:
                    try:
                        try:
                            runtime.unload()
                        except Exception as exc:
                            record["runtime_warning"] = f"Evaluation cleanup could not unload the runtime: {type(exc).__name__}: {exc}"
                        if previous is not None:
                            try:
                                runtime.load(**previous)
                            except Exception as exc:
                                record["runtime_warning"] = f"Evaluation finished, but the previous model could not be restored: {type(exc).__name__}: {exc}"
                        write_json_atomic(eval_dir / f"{identifier}.json", record)
                    finally:
                        operation_lock.release()

            Thread(target=worker, name="myst-evaluation", daemon=True).start()
            worker_started = True
            return {**record}
        except Exception as exc:
            record.update(status="failed", error=f"Evaluation could not start: {type(exc).__name__}: {exc}")
            try:
                write_json_atomic(eval_dir / f"{identifier}.json", record)
            except Exception:
                pass
            raise
        finally:
            if not worker_started:
                operation_lock.release()

    if (STATIC / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "API route not found")
        index = STATIC / "index.html"
        if index.exists():
            return FileResponse(index)
        return JSONResponse({"message": "Frontend not built. Run: cd frontend && npm install && npm run build", "api": "/api/health"}, status_code=503)

    return app
