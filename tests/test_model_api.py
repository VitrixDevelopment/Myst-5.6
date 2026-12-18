import json
import os
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from myst.agent import ToolLoop, _tool_content
from myst.model_api import (
    LocalProviderAdapter,
    OpenAICompatibleClient,
    ProviderCancelled,
    ProviderError,
    normalize_provider,
    provider_endpoint,
    public_provider,
)
from myst.server.app import create_app
from myst.server.storage import Storage
from myst.tools import ToolBroker
from myst.verification import VerificationEngine, strip_workbench_blocks


@contextmanager
def provider_server(responder):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            requests.append({"path": self.path, "payload": payload, "headers": dict(self.headers)})
            status, body, content_type = responder(payload, len(requests))
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def config(url, **updates):
    return normalize_provider({
        "kind": "openai_compatible", "base_url": url, "model": "test-model",
        "api_key": "secret-test-key", "stream": False, **updates,
    })


def test_provider_validation_endpoint_and_secret_redaction():
    assert provider_endpoint("https://api.openai.com/v1") == "https://api.openai.com/v1/chat/completions"
    assert provider_endpoint("https://example.test/v1/chat/completions") == "https://example.test/v1/chat/completions"
    assert provider_endpoint("https://example.test") == "https://example.test/v1/chat/completions"
    with pytest.raises(ValueError, match="HTTPS"):
        normalize_provider({"kind": "openai_compatible", "base_url": "http://example.test/v1", "model": "x"})
    with pytest.raises(ValueError, match="credentials"):
        normalize_provider({"kind": "openai_compatible", "base_url": "https://user:pass@example.test/v1", "model": "x"})
    public = public_provider(config("https://example.test/v1"))
    assert public["api_key_configured"] is True
    assert "api_key" not in public
    assert "secret-test-key" not in json.dumps(public)


def test_real_nonstreaming_http_client_sends_auth_and_parses_tool_call():
    def responder(payload, count):
        assert payload["model"] == "test-model"
        assert payload["stream"] is False
        return 200, {
            "choices": [{"message": {"content": "", "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "myst_calculate", "arguments": '{"expression":"6*7"}'},
            }]}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4},
        }, "application/json"

    with provider_server(responder) as (url, requests):
        step = OpenAICompatibleClient(config(url)).complete([{"role": "user", "content": "calculate"}])
        assert step["tool_calls"][0]["function"]["name"] == "myst_calculate"
        assert json.loads(step["tool_calls"][0]["function"]["arguments"]) == {"expression": "6*7"}
        assert step["usage"]["prompt_tokens"] == 10
        assert requests[0]["path"] == "/v1/chat/completions"
        assert requests[0]["headers"]["Authorization"] == "Bearer secret-test-key"


def test_real_streaming_http_client_assembles_content_and_tool_arguments():
    frames = [
        {"choices": [{"delta": {"content": "Working"}, "finish_reason": None}]},
        {"choices": [{
            "delta": {"tool_calls": [{
                "index": 0, "id": "call_1",
                "function": {"name": "myst_calculate", "arguments": '{"express'},
            }]},
            "finish_reason": None,
        }]},
        {"choices": [{
            "delta": {"tool_calls": [{
                "index": 0, "function": {"arguments": 'ion":"2+2"}'},
            }]},
            "finish_reason": "tool_calls",
        }]},
    ]

    def responder(payload, count):
        assert payload["stream"] is True
        body = "".join(f"data: {json.dumps(frame)}\n\n" for frame in frames) + "data: [DONE]\n\n"
        return 200, body.encode(), "text/event-stream"

    with provider_server(responder) as (url, _):
        tokens = []
        step = OpenAICompatibleClient(config(url, stream=True)).complete(
            [{"role": "user", "content": "calculate"}],
            on_token=lambda text, replace: tokens.append((text, replace)),
        )
        assert step["text"] == "Working"
        assert tokens == [("Working", False)]
        assert step["finish_reason"] == "tool_calls"
        assert json.loads(step["tool_calls"][0]["function"]["arguments"]) == {"expression": "2+2"}


def test_full_api_chat_automatically_executes_and_returns_tool_result():
    def responder(payload, count):
        if count == 1:
            return 200, {"choices": [{"message": {"content": "", "tool_calls": [{
                "id": "call_42", "type": "function",
                "function": {"name": "myst_calculate", "arguments": '{"expression":"6*7"}'},
            }]}, "finish_reason": "tool_calls"}]}, "application/json"
        return 200, {
            "choices": [{"message": {"content": "The independent result is 42."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 6},
        }, "application/json"

    with provider_server(responder) as (url, requests):
        app = create_app(_tmp_path("api-tool-loop"))
        with TestClient(app) as client:
            saved = client.put("/api/provider", json={
                "kind": "openai_compatible", "base_url": url, "model": "test-model",
                "api_key": "secret-test-key", "stream": False, "auto_tools": True,
                "max_tool_rounds": 3,
            })
            assert saved.status_code == 200, saved.text
            assert "api_key" not in saved.json()
            assert "secret-test-key" not in client.get("/api/settings").text
            conversation = client.post("/api/conversations", json={"title": "Tool test"}).json()
            with client.stream("POST", "/api/chat", json={
                "conversation_id": conversation["id"], "content": "Calculate 6*7", "max_new_tokens": 64,
            }) as stream:
                assert stream.status_code == 200
                body = "".join(stream.iter_text())
            assert "event: tool_result" in body
            assert "event: done" in body
            stored = client.get(f"/api/conversations/{conversation['id']}").json()
            metrics = stored["messages"][-1]["metrics"]
            assert metrics["provider"] == "openai_compatible"
            assert metrics["model_steps"] == 2
            assert metrics["tool_results"][0]["value"] == 42
            assert metrics["tool_results"][0]["status"] == "passed"
            tools = client.get("/api/tools").json()
            assert tools["auto_run"] is True
            assert len(tools["recent_calls"]) == 1
            assert tools["recent_calls"][0]["name"] == "myst_calculate"

        assert len(requests) == 2
        for request in requests:
            names = {tool["function"]["name"] for tool in request["payload"]["tools"]}
            assert {"myst_calculate", "myst_validate_scene", "myst_verify_response", "myst_python_test"} <= names
        second_messages = requests[1]["payload"]["messages"]
        assert second_messages[-2]["role"] == "assistant"
        assert second_messages[-2]["tool_calls"][0]["id"] == "call_42"
        assert second_messages[-1]["role"] == "tool"
        assert second_messages[-1]["tool_call_id"] == "call_42"
        assert json.loads(second_messages[-1]["content"])["value"] == 42


def test_provider_test_endpoint_makes_real_minimal_request():
    def responder(payload, count):
        assert payload["max_tokens"] == 8
        assert payload["stream"] is False
        assert "tools" not in payload
        return 200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}, "application/json"

    with provider_server(responder) as (url, requests):
        app = create_app(_tmp_path("provider-test"))
        with TestClient(app) as client:
            assert client.put("/api/provider", json={
                "kind": "openai_compatible", "base_url": url, "model": "test-model", "stream": True,
            }).status_code == 200
            response = client.post("/api/provider/test")
            assert response.status_code == 200, response.text
            assert response.json()["ok"] is True
            assert response.json()["sample"] == "OK"
        assert len(requests) == 1


def test_tool_loop_is_bounded_and_cancellation_is_honest():
    broker = ToolBroker()
    calls = []

    def always_tool(messages, **kwargs):
        calls.append(messages)
        return {"text": "", "tool_calls": [{"id": str(len(calls)), "function": {
            "name": "myst_calculate", "arguments": '{"expression":"1+1"}',
        }}], "finish_reason": "tool_calls", "usage": {}}

    result = ToolLoop(broker, max_rounds=2).run([], always_tool, options={})
    assert result["finish_reason"] == "tool_limit"
    assert len(calls) == 3
    assert len(result["tool_results"]) == 2

    def cancelled(messages, **kwargs):
        raise ProviderCancelled("stop")

    result = ToolLoop(broker).run([], cancelled, options={})
    assert result["finish_reason"] == "cancelled"


def test_python_tool_requires_consent_and_unknown_tools_fail_closed(monkeypatch):
    def should_not_run(*args, **kwargs):
        raise AssertionError("Python executed without consent")

    monkeypatch.setattr("myst.tools.execute_python_tests", should_not_run)
    broker = ToolBroker(generated_python_consent=False)
    result = broker.execute({"id": "py", "function": {
        "name": "myst_python_test", "arguments": json.dumps({
            "code": "x=1", "tests": "def test_x():\n assert x == 1",
        }),
    }})
    assert result["status"] == "unverified"
    unknown = broker.execute({"id": "shell", "function": {
        "name": "shell", "arguments": '{"command":"whoami"}',
    }})
    assert unknown["status"] == "failed"
    assert "Unknown or disabled tool" in unknown["error"]


def test_tool_loop_preserves_earlier_rounds_during_replacement():
    calls = []

    def complete(messages, **kwargs):
        calls.append(messages)
        on_token = kwargs["on_token"]
        if len(calls) == 1:
            on_token("Before ", False)
            return {"text": "Before ", "tool_calls": [{"id": "calc", "function": {
                "name": "myst_calculate", "arguments": '{"expression":"2+2"}',
            }}], "finish_reason": "tool_calls", "usage": {}}
        on_token("After", True)
        return {"text": "After", "tool_calls": [], "finish_reason": "stop", "usage": {}}

    events = []
    result = ToolLoop(ToolBroker()).run([], complete, options={}, emit=events.append)
    displayed = ""
    for event in events:
        if event["event"] == "token":
            displayed = event["text"] if event.get("replace") else displayed + event["text"]
    assert displayed == "Before After"
    assert result["text"] == "Before After"
    assert result["tool_results"][0]["value"] == 4


def test_local_tool_fences_never_leak_into_streamed_or_final_display():
    class Runtime:
        def __init__(self):
            self.calls = 0

        def generate(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raw = ('Before\n```myst-tool\n{"name":"myst_calculate",'
                       '"arguments":{"expression":"2+2"}}\n```')
                for index in range(0, len(raw), 5):
                    yield {"event": "token", "text": raw[index:index + 5], "replace": False}
                yield {"event": "done", "text": raw, "finish_reason": "stop"}
            else:
                assert messages[-1]["role"] == "tool"
                assert json.loads(messages[-1]["content"])["value"] == 4
                yield {"event": "token", "text": "After", "replace": True}
                yield {"event": "done", "text": "After", "finish_reason": "stop"}

    runtime = Runtime()
    events = []
    loop = ToolLoop(ToolBroker(), message_style="myst", provider="local")
    result = loop.run([], LocalProviderAdapter(runtime).complete, options={}, emit=events.append)
    displayed = ""
    for event in events:
        if event["event"] == "token":
            displayed = event["text"] if event.get("replace") else displayed + event["text"]
            assert "myst-tool" not in displayed
            assert '"expression"' not in displayed
    assert "Before" in displayed and "After" in displayed
    assert "Before" in result["text"] and "After" in result["text"]
    assert "myst-tool" not in result["text"]
    assert result["tool_results"][0]["value"] == 4


@pytest.mark.parametrize("arguments", [
    "{", "[]", '{"expression":"1+1","expression":"2+2"}', '{"expression":NaN}',
    '{"expression":4}', '{"expression":""}', '{"expression":"' + "1" * 257 + '"}',
    '{}', '{"expression":"1+1","command":"whoami"}',
])
def test_tool_arguments_fail_closed_before_execution(monkeypatch, arguments):
    executed = []
    monkeypatch.setattr("myst.tools.evaluate_expression", lambda expression: executed.append(expression) or 4)
    result = ToolBroker().execute({"id": "bad", "function": {
        "name": "myst_calculate", "arguments": arguments,
    }})
    assert result["status"] == "failed"
    assert executed == []
    assert len(json.dumps(result, allow_nan=False).encode()) <= 60_000


def test_malformed_call_shapes_return_valid_failed_results():
    broker = ToolBroker()
    for call in ({"id": "bad", "function": None}, {"id": "bad", "function": {
        "name": "myst_calculate", "arguments": object(),
    }}):
        result = broker.execute(call)
        assert result["status"] == "failed"
        assert len(json.dumps(result, allow_nan=False).encode()) <= 60_000


@pytest.mark.parametrize("value", [10 ** 5000, float("nan"), float("inf")],
                         ids=["huge-integer", "nan", "infinity"])
def test_unencodable_tool_values_return_explicit_failed_json(monkeypatch, value):
    monkeypatch.setattr("myst.tools.evaluate_expression", lambda expression: value)
    result = ToolBroker().execute({"id": "number", "function": {
        "name": "myst_calculate", "arguments": '{"expression":"1+1"}',
    }})
    assert result["status"] == "failed"
    assert result["truncated"] is True
    assert len(json.dumps(result, allow_nan=False).encode()) <= 60_000


def test_local_tool_content_remains_bounded_valid_json_after_escaping():
    result = {"status": "passed", "checks": [{"message": "<|tool|>" * 500} for _ in range(14)]}
    assert len(json.dumps(result, separators=(",", ":")).encode()) < 60_000
    content = _tool_content(result, local=True)
    assert len(content.encode()) <= 60_000
    assert isinstance(json.loads(content), dict)


def test_every_fixed_tool_rejects_unknown_fields_before_execution(monkeypatch):
    executed = []
    monkeypatch.setattr("myst.tools.evaluate_expression", lambda *args: executed.append("calculate"))
    monkeypatch.setattr("myst.tools.validate_scene", lambda *args: executed.append("scene"))
    monkeypatch.setattr("myst.tools.VerificationEngine.verify_response",
                        lambda *args, **kwargs: executed.append("verify"))
    monkeypatch.setattr("myst.tools.execute_python_tests",
                        lambda *args, **kwargs: executed.append("python"))
    broker = ToolBroker(generated_python_consent=True)
    valid = {
        "myst_calculate": {"expression": "1+1"},
        "myst_validate_scene": {"scene": {}},
        "myst_verify_response": {"response": "hello"},
        "myst_python_test": {"code": "x=1", "tests": "def test_x():\n assert x == 1"},
    }
    for name, arguments in valid.items():
        result = broker.execute({"id": name, "function": {
            "name": name, "arguments": json.dumps({**arguments, "unexpected": True}),
        }})
        assert result["status"] == "failed"
        assert "unknown field" in result["error"]
    assert executed == []


def test_consented_python_tool_executes_explicit_test_code():
    result = ToolBroker(generated_python_consent=True).execute({"id": "py", "function": {
        "name": "myst_python_test", "arguments": json.dumps({
            "code": "x=1", "tests": "def test_x():\n assert x == 1",
        }),
    }})
    assert result["status"] == "passed", result


def test_tool_fence_display_stripping_does_not_bless_unexecuted_artifacts():
    raw = 'Before\n```myst-tool\n{"name":"myst_calculate","arguments":{}}\n```'
    assert strip_workbench_blocks(raw) == "Before"
    report = VerificationEngine(timeout=1).verify_response("hello", raw)
    artifact = next(check for check in report["checks"] if check["id"] == "workbench_artifacts")
    assert artifact["status"] == "failed"
    assert report["status"] == "failed"


def test_provider_update_preserves_saved_key_without_returning_it():
    def responder(payload, count):
        return 200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}, "application/json"

    with provider_server(responder) as (url, requests):
        app = create_app(_tmp_path("credential-preservation"))
        with TestClient(app) as client:
            assert client.put("/api/provider", json={
                "kind": "openai_compatible", "base_url": url, "model": "test-model",
                "api_key": "secret-test-key", "stream": True,
            }).status_code == 200
            updated = client.put("/api/provider", json={"stream": False, "max_tool_rounds": 2})
            assert updated.status_code == 200, updated.text
            assert updated.json()["api_key_configured"] is True
            assert "api_key" not in updated.json()
            assert "secret-test-key" not in updated.text
            assert "secret-test-key" not in client.get("/api/settings").text
            assert client.post("/api/provider/test").status_code == 200
        assert requests[-1]["headers"]["Authorization"] == "Bearer secret-test-key"


def test_provider_errors_redact_the_saved_api_key():
    def responder(payload, count):
        return 400, {"error": {"message": "Rejected credential secret-test-key"}}, "application/json"

    with provider_server(responder) as (url, _):
        with pytest.raises(ProviderError) as caught:
            OpenAICompatibleClient(config(url)).complete([{"role": "user", "content": "hello"}])
        assert "secret-test-key" not in str(caught.value)
        assert "[redacted]" in str(caught.value)


def test_posix_provider_database_permissions_are_restrictive():
    storage = Storage(_tmp_path("storage-permissions"))
    storage.update_provider(config("https://example.test/v1"))
    if os.name == "posix":
        assert storage.directory.stat().st_mode & 0o777 == 0o700
        assert storage.database.stat().st_mode & 0o777 == 0o600


def _tmp_path(name):
    # Each test gets an isolated state directory without sharing provider secrets.
    import tempfile
    from pathlib import Path
    return Path(tempfile.mkdtemp(prefix=f"myst-{name}-"))
