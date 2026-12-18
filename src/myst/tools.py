"""Fixed, bounded tools exposed to model providers.

There are deliberately no shell, filesystem, credential, device, or MCP adapters
in this registry.  Adding a capability requires a separate consent and isolation
review; a model cannot expand this registry at runtime.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from decimal import Decimal
from threading import RLock

from myst.verification import VerificationEngine, validate_scene
from myst.verification.python_sandbox import execute_python_tests
from myst.verification.scene import evaluate_expression

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "myst_calculate",
            "description": "Evaluate a bounded arithmetic expression with Myst's safe AST evaluator; no eval or system access.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "minLength": 1, "maxLength": 256}},
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "myst_validate_scene",
            "description": "Validate untrusted myst.scene.v1 JSON data and return structural/geometry checks without rendering or executing JavaScript.",
            "parameters": {
                "type": "object",
                "properties": {"scene": {"type": "object"}},
                "required": ["scene"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "myst_verify_response",
            "description": "Run Myst structural and capability-specific verification on a draft response. Generated Python behavior remains unverified unless separately consented.",
            "parameters": {
                "type": "object",
                "properties": {
                    "response": {"type": "string", "minLength": 1, "maxLength": 200000},
                    "request": {"type": "string", "maxLength": 32768},
                    "mode": {"type": "string", "enum": ["auto", "reasoning", "code", "scene"]},
                },
                "required": ["response"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "myst_python_test",
            "description": "Check a Python implementation and test_* functions. Executes behavior only when the user has explicitly enabled generated Python consent; otherwise returns unverified.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "maxLength": 50000},
                    "tests": {"type": "string", "maxLength": 50000},
                },
                "required": ["code", "tests"],
                "additionalProperties": False,
            },
        },
    },
]


_TOOL_SCHEMAS = {
    item["function"]["name"]: item["function"]["parameters"]
    for item in TOOL_DEFINITIONS
}


def _validate_schema(value, schema: dict, path: str = "arguments") -> None:
    """Validate the small JSON-schema subset used by the fixed registry."""

    expected = schema.get("type")
    type_checks = {
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
        "string": lambda item: isinstance(item, str),
        "boolean": lambda item: isinstance(item, bool),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
    }
    if expected in type_checks and not type_checks[expected](value):
        raise ValueError(f"{path} must be {expected}.")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} must be one of {schema['enum']}.")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            raise ValueError(f"{path} is shorter than minLength.")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ValueError(f"{path} exceeds maxLength ({schema['maxLength']}).")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise ValueError(f"{path}.{key} is required.")
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                raise ValueError(f"{path} contains unknown field(s): {', '.join(unknown)}.")
        for key, item in value.items():
            if key in properties:
                _validate_schema(item, properties[key], f"{path}.{key}")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for index, item in enumerate(value[:100]):
            _validate_schema(item, schema["items"], f"{path}[{index}]")


def _object_without_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def _safe_json(value, depth=0):
    """Convert provider/tool data to bounded, finite JSON-compatible values."""

    if depth > 8:
        return "[nested value omitted]"
    if value is None or isinstance(value, (str, bool)):
        return value[:4000] if isinstance(value, str) else value
    if isinstance(value, int):
        if value.bit_length() > 1024:
            raise ValueError("Tool result integer is too large to encode safely.")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Tool result contains a non-finite number.")
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Tool result contains a non-finite number.")
        return str(value)
    if isinstance(value, dict):
        return {str(key)[:200]: _safe_json(item, depth + 1) for key, item in list(value.items())[:100]}
    if isinstance(value, (list, tuple)):
        return [_safe_json(item, depth + 1) for item in value[:100]]
    return str(value)[:4000]


class ToolBroker:
    """Validate and execute only the fixed tool registry, with a local audit trail."""

    def __init__(self, *, generated_python_consent: bool = False, timeout: float = 3,
                 max_argument_bytes: int = 32_768, max_result_bytes: int = 60_000):
        self.generated_python_consent = generated_python_consent is True
        self.timeout = min(10.0, max(1.0, float(timeout)))
        self.max_argument_bytes = max_argument_bytes
        self.max_result_bytes = max_result_bytes
        self._audit = []
        self._lock = RLock()

    def definitions(self) -> list[dict]:
        return copy.deepcopy(TOOL_DEFINITIONS)

    def audit(self) -> list[dict]:
        with self._lock:
            return copy.deepcopy(self._audit[-100:])

    def _record(self, call_id: str, name: str, arguments: str, result: dict) -> dict:
        record = {
            "id": call_id,
            "name": name,
            "status": result.get("status", "failed"),
            "argument_sha256": hashlib.sha256(arguments.encode("utf-8", errors="replace")).hexdigest(),
            "created_at": time.time(),
            "result_bytes": len(json.dumps(result, allow_nan=False, default=str).encode("utf-8")),
        }
        with self._lock:
            self._audit.append(record)
            del self._audit[:-100]
        return result

    def _arguments(self, call: dict) -> tuple[str, str, str, dict | None, str | None]:
        call_id, name, raw = "", "", ""
        try:
            if not isinstance(call, dict):
                raise ValueError("Tool call must be an object.")
            identifier = call.get("id", "")
            if identifier is None:
                identifier = ""
            if not isinstance(identifier, str) or len(identifier) > 128:
                raise ValueError("Tool call id must be a string of at most 128 characters.")
            call_id = identifier
            function = call.get("function")
            if not isinstance(function, dict):
                raise ValueError("Tool call function must be an object.")
            raw_name = function.get("name", "")
            if not isinstance(raw_name, str) or not raw_name or len(raw_name) > 128:
                raise ValueError("Tool name must be a non-empty string of at most 128 characters.")
            name = raw_name
            raw_value = function.get("arguments", "{}")
            raw = raw_value if isinstance(raw_value, str) else json.dumps(
                raw_value, allow_nan=False, separators=(",", ":"),
            )
            if len(raw.encode("utf-8")) > self.max_argument_bytes:
                return call_id, name, raw, None, "Tool arguments exceed the 32 KB limit."
            parsed = json.loads(raw or "{}", object_pairs_hook=_object_without_duplicates,
                                parse_constant=_reject_constant)
            if not isinstance(parsed, dict):
                raise ValueError("Tool arguments must be a JSON object.")
            schema = _TOOL_SCHEMAS.get(name)
            if schema is not None:
                _validate_schema(parsed, schema)
            return call_id, name, raw, parsed, None
        except (ValueError, TypeError, RecursionError, OverflowError) as exc:
            return call_id, name, raw, None, f"Invalid tool arguments: {exc}"

    def _finish(self, call_id: str, name: str, raw: str, status: str, result: dict) -> dict:
        try:
            payload = _safe_json({"status": status, **result})
            payload.update({"tool_call_id": call_id, "name": name})
            encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
            if len(encoded) > self.max_result_bytes:
                raise ValueError("Tool result exceeds the configured byte limit.")
        except Exception:
            payload = {
                "status": "failed",
                "error": "Tool result exceeded the safety limit or could not be encoded; narrow the request and retry.",
                "truncated": True,
                "tool_call_id": call_id,
                "name": name,
            }
            encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > self.max_result_bytes:
            payload = {"status": "failed", "truncated": True}
            encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > self.max_result_bytes:
            raise ValueError("max_result_bytes is too small for a valid failure result.")
        return self._record(call_id, name, raw, payload)

    def execute(self, call: dict) -> dict:
        call_id, name, raw, arguments, error = "", "", "", None, None
        try:
            call_id, name, raw, arguments, error = self._arguments(call)
        except Exception as exc:
            error = f"Invalid tool call: {type(exc).__name__}: {exc}"[:1500]
        if error:
            return self._finish(call_id, name, raw, "failed", {"error": error})
        try:
            if name == "myst_calculate":
                expression = arguments.get("expression")
                if not isinstance(expression, str):
                    raise ValueError("expression must be a string.")
                value = evaluate_expression(expression)
                return self._finish(call_id, name, raw, "passed", {"value": value, "expression": expression})
            if name == "myst_validate_scene":
                scene = arguments.get("scene")
                if not isinstance(scene, dict):
                    raise ValueError("scene must be a JSON object.")
                report = validate_scene(scene)
                result = {
                    "valid": report.get("valid"), "checks": report.get("checks", []),
                    "warnings": report.get("warnings", []), "stats": report.get("stats", {}),
                    "scene": report.get("scene") if report.get("valid") else None,
                }
                status = "passed" if report.get("valid") else "failed"
                return self._finish(call_id, name, raw, status, result)
            if name == "myst_verify_response":
                response = arguments.get("response")
                request = arguments.get("request", "")
                mode = arguments.get("mode", "auto")
                if not isinstance(response, str) or not isinstance(request, str) or mode not in ("auto", "reasoning", "code", "scene"):
                    raise ValueError("response/request must be strings and mode must be supported.")
                engine = VerificationEngine(self.timeout, generated_python_consent=self.generated_python_consent)
                report = engine.verify_response(request, response, mode)
                result = {key: report.get(key) for key in (
                    "status", "scope", "checks", "summary", "warnings", "behavioral_checks_run", "response_sha256"
                )}
                return self._finish(call_id, name, raw, report["status"], result)
            if name == "myst_python_test":
                code, tests = arguments.get("code"), arguments.get("tests")
                if not isinstance(code, str) or not isinstance(tests, str):
                    raise ValueError("code and tests must be strings.")
                if not self.generated_python_consent:
                    return self._finish(call_id, name, raw, "unverified", {
                        "error": "Generated Python behavioral execution is disabled by default. Static checks were not substituted for consent.",
                        "consent_required": True,
                    })
                report = execute_python_tests(code, tests, timeout=self.timeout, prefix="tool_python",
                                              label="Model-requested Python tool", allow_execution=True)
                return self._finish(call_id, name, raw, report["status"], report)
            return self._finish(call_id, name, raw, "failed", {
                "error": f"Unknown or disabled tool: {name or '(missing)'}. Only the fixed Myst registry is available."
            })
        except Exception as exc:
            return self._finish(call_id, name, raw, "failed", {
                "error": f"{type(exc).__name__}: {exc}"[:1500]
            })


__all__ = ["TOOL_DEFINITIONS", "ToolBroker"]
