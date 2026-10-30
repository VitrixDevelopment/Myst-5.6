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
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from myst import __version__
from myst.hardware import snapshot
from myst.inference import ModelRuntime
from myst.model.checkpoint import write_json_atomic
from myst.paths import state_home
from myst.server.jobs import DEFAULT_SETTINGS, JobManager
from myst.server.storage import Storage

STATIC = Path(__file__).parent / "static"


class LoadModel(BaseModel):
    path: str = Field(min_length=1, max_length=2048)
    device: str = "auto"
    quantization: str = "auto"
    attention: str = "sdpa"


class ConversationCreate(BaseModel):
    title: str = Field(default="New chat", min_length=1, max_length=100)


class ConversationRename(BaseModel):
    title: str = Field(min_length=1, max_length=100)


class ChatRequest(BaseModel):
    conversation_id: str
    content: str = Field(min_length=1, max_length=32768)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_new_tokens: int | None = Field(default=None, ge=1, le=4096)


class JobRequest(BaseModel):
    config: dict


class JobControl(BaseModel):
    action: str


class EvaluationRequest(BaseModel):
    checkpoint: str
    dataset: str
    task: str = "gsm8k"
    limit: int = Field(default=100, ge=1, le=10000)
    max_new_tokens: int = Field(default=512, ge=1, le=4096)


def create_app(home: str | Path | None = None) -> FastAPI:
    directory = Path(home) if home else state_home()
    storage = Storage(directory)
    runtime = ModelRuntime()
    operation_lock = Lock()
    settings = {**DEFAULT_SETTINGS, **storage.settings()}
    manager = JobManager(directory, operation_lock, runtime, lambda: {**DEFAULT_SETTINGS, **storage.settings()})
    active_cancel: Event | None = None
    evaluations: dict[str, dict] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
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
                extra = os.environ.get("MYST_ALLOWED_ORIGINS", "")
                allowed.update(x.strip() for x in extra.split(",") if x.strip())
                host = parsed.netloc
                local = host.startswith(("localhost:", "127.0.0.1:")) or host in ("localhost", "127.0.0.1")
                if host not in allowed and not local:
                    return JSONResponse({"detail": "Cross-origin writes are not allowed."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__, "local": True}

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
            runtime.unload()
            return runtime.load(body.path, body.device, body.quantization, body.attention)
        except Exception as exc:
            runtime.unload()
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
        unknown = set(body) - set(DEFAULT_SETTINGS)
        if unknown:
            raise HTTPException(400, f"Unknown settings: {sorted(unknown)}")
        for key, value in body.items():
            expected = type(DEFAULT_SETTINGS[key])
            if expected is float and isinstance(value, int):
                body[key] = float(value)
            elif not isinstance(value, expected):
                raise HTTPException(400, f"Invalid type for {key}")
        if body.get("auto_train") and not body.get("auto_train_consent", settings.get("auto_train_consent")):
            raise HTTPException(400, "Auto-training requires explicit consent.")
        storage.update_settings(body)
        settings.update(body)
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
        current = {**DEFAULT_SETTINGS, **storage.settings()}
        messages = [{"role": "system", "content": current["system_prompt"]}]
        messages.extend({"role": m["role"], "content": m["content"]} for m in conversation["messages"][-64:] if m["role"] in ("user", "assistant"))
        messages.append({"role": "user", "content": body.content})
        storage.add_message(body.conversation_id, "user", body.content)
        if conversation["title"] == "New chat":
            storage.rename_conversation(body.conversation_id, body.content[:60])
        cancel = Event()
        active_cancel = cancel
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        options = {
            "max_new_tokens": body.max_new_tokens or current["max_new_tokens"],
            "temperature": body.temperature if body.temperature is not None else current["temperature"],
            "top_p": body.top_p if body.top_p is not None else current["top_p"],
        }

        def worker():
            nonlocal active_cancel
            text, metrics = "", None
            try:
                for event in runtime.generate(messages, cancel_event=cancel, **options):
                    if event["event"] == "token":
                        text = event["text"] if event.get("replace") else text + event["text"]
                    if event["event"] == "done":
                        text, metrics = event["text"], event
                    loop.call_soon_threadsafe(queue.put_nowait, event)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, {"event": "error", "detail": f"{type(exc).__name__}: {exc}"})
            finally:
                if text:
                    storage.add_message(body.conversation_id, "assistant", text, metrics)
                active_cancel = None
                operation_lock.release()
                loop.call_soon_threadsafe(queue.put_nowait, {"event": "__end__"})

        Thread(target=worker, name="myst-generation", daemon=True).start()

        async def stream():
            try:
                while True:
                    if await request.is_disconnected():
                        cancel.set()
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=0.25)
                    except TimeoutError:
                        continue
                    if event["event"] == "__end__":
                        break
                    yield f"event: {event['event']}\ndata: {json.dumps(event)}\n\n"
            finally:
                cancel.set()

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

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

    @app.get("/api/evaluations")
    def list_evaluations():
        results = []
        for path in sorted((directory / "evaluations").glob("*.json"), reverse=True):
            try:
                results.append(json.loads(path.read_text()))
            except ValueError:
                continue
        return results

    @app.post("/api/evaluations", status_code=202)
    def start_evaluation(body: EvaluationRequest):
        if not operation_lock.acquire(blocking=False):
            raise HTTPException(409, "Myst is busy.")
        identifier = str(uuid.uuid4())
        record = {"id": identifier, "status": "running", "created": time.time(), "request": body.model_dump()}
        evaluations[identifier] = record
        eval_dir = directory / "evaluations"
        write_json_atomic(eval_dir / f"{identifier}.json", record)

        def worker():
            try:
                from myst.evaluation import evaluate
                runtime.unload()
                runtime.load(body.checkpoint)
                result = evaluate(runtime, body.dataset, body.task, body.limit, body.max_new_tokens)
                record.update(status="completed", **result)
            except Exception as exc:
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                runtime.unload()
                operation_lock.release()
                write_json_atomic(eval_dir / f"{identifier}.json", record)

        Thread(target=worker, name="myst-evaluation", daemon=True).start()
        return record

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


app = create_app()
