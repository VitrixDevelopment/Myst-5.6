"""Restricted, observable Python tests for model-generated code.

This is a low-privilege subprocess, not a claim that hostile code is safe to run.
Only pure-Python standard-library imports are allowlisted; file, network, process,
and dynamic-introspection paths are blocked by AST checks, restricted builtins,
and a Python audit hook. POSIX adds OS resource limits. The parent also enforces
wall time, RSS, and output limits on every platform. Structural checks always run
even when a packaged desktop cannot find a separate Python interpreter.
"""

from __future__ import annotations

import ast
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

ALLOWED_IMPORTS = frozenset({
    "array", "bisect", "cmath", "collections", "dataclasses", "decimal",
    "fractions", "functools", "heapq", "itertools", "math", "re",
    "statistics", "string", "typing",
})
ALLOWED_MODULE_NAMES = ALLOWED_IMPORTS | {"collections.abc"}
MAX_SOURCE_CHARS = 50_000
MAX_AST_NODES = 4_000
MAX_OUTPUT_CHARS = 16_000
MAX_WORKER_ENVELOPE_CHARS = 1_000_000
MAX_TESTS = 64
MEMORY_LIMIT_BYTES = 256 * 2**20

_BLOCKED_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "input", "breakpoint",
    "exit", "quit", "globals", "locals", "vars", "dir", "getattr", "setattr",
    "delattr", "memoryview", "help", "license", "credits", "copyright",
    "sys", "os", "subprocess", "socket", "pathlib", "shutil", "importlib",
    "ctypes", "multiprocessing", "asyncio", "bytes", "bytearray",
})
_BLOCKED_ATTRIBUTES = frozenset({
    "format", "format_map", "vformat", "get_field", "get_value", "convert_field",
    "format_field", "Formatter", "system", "popen", "spawn", "spawnl", "spawnv",
    "remove", "unlink", "rmtree", "renames", "replace", "urandom", "exit",
    "currentframe", "stack", "getouterframes", "getinnerframes", "setrlimit", "prlimit",
    "f_back", "f_globals", "f_code", "tb_frame", "tb_next", "gi_frame", "gi_code",
})


class PythonValidationError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _validate_ast(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ALLOWED_MODULE_NAMES:
                    raise PythonValidationError("security", f"Import {alias.name!r} is not allowlisted.")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "") not in ALLOWED_MODULE_NAMES:
                raise PythonValidationError("security", f"Import from {node.module!r} is not allowlisted.")
            if any(alias.name == "*" or alias.name.startswith("_") for alias in node.names):
                raise PythonValidationError("security", "Wildcard and private imports are not allowed in verified Python.")
        elif isinstance(node, ast.Name):
            if node.id in _BLOCKED_NAMES or node.id.startswith("__"):
                raise PythonValidationError("security", f"Name {node.id!r} is not allowed in verified Python.")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _BLOCKED_ATTRIBUTES:
                raise PythonValidationError("security", f"Attribute {node.attr!r} is not allowed in verified Python.")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await)):
            raise PythonValidationError("security", "Async execution is not supported by the test runner.")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > 64:
                    raise PythonValidationError("limits", "Power exponents are limited to absolute value 64.")


def check_python_source(source: str, *, prefix: str, label: str) -> tuple[list[dict], ast.AST | None]:
    """Run syntax, static-security, and size checks without executing source."""

    checks = [
        {"id": f"{prefix}_syntax", "name": f"{label}: Python syntax", "status": "skipped", "kind": "python"},
        {"id": f"{prefix}_security", "name": f"{label}: restricted-API scan", "status": "skipped", "kind": "python"},
        {"id": f"{prefix}_limits", "name": f"{label}: source complexity limits", "status": "skipped", "kind": "python"},
    ]
    by_id = {check["id"]: check for check in checks}
    if not isinstance(source, str) or not source.strip():
        by_id[f"{prefix}_syntax"].update(status="failed", detail=f"{label} is empty.")
        return checks, None
    if len(source) > MAX_SOURCE_CHARS:
        by_id[f"{prefix}_limits"].update(status="failed", detail=f"{label} exceeds {MAX_SOURCE_CHARS} characters.")
        return checks, None
    by_id[f"{prefix}_limits"].update(status="passed", detail=f"{len(source)} characters; limit {MAX_SOURCE_CHARS}.")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        by_id[f"{prefix}_syntax"].update(status="failed", detail=f"Line {exc.lineno}: {exc.msg}.")
        return checks, None
    by_id[f"{prefix}_syntax"].update(status="passed", detail="Python AST parsed successfully.")
    nodes = sum(1 for _ in ast.walk(tree))
    if nodes > MAX_AST_NODES:
        by_id[f"{prefix}_limits"].update(status="failed", detail=f"AST has {nodes} nodes; limit is {MAX_AST_NODES}.")
        return checks, tree
    by_id[f"{prefix}_limits"].update(status="passed", detail=f"{len(source)} characters and {nodes} AST nodes.")
    try:
        _validate_ast(tree)
    except PythonValidationError as exc:
        target = f"{prefix}_limits" if exc.code == "limits" else f"{prefix}_security"
        by_id[target].update(status="failed", detail=str(exc))
        if target == f"{prefix}_limits":
            by_id[f"{prefix}_security"].update(status="passed", detail="No blocked API detected before the complexity failure.")
        return checks, tree
    by_id[f"{prefix}_security"].update(status="passed", detail="Only approved pure-Python imports and operations detected.")
    return checks, tree


def _test_names(tree: ast.AST | None) -> list[str]:
    if tree is None:
        return []
    return [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")]


def _python_executable() -> str | None:
    if getattr(sys, "frozen", False):
        configured = os.environ.get("MYST_PYTHON")
        candidates = [configured] if configured else []
        candidates.extend([
            str(Path(sys.executable).with_name("python.exe")),
            str(Path(sys.executable).with_name("python")),
        ])
        base = getattr(sys, "_base_executable", None)
        if base and Path(base).name.lower() not in ("myst", "myst.exe"):
            candidates.append(base)
        for candidate in candidates:
            if candidate and Path(candidate).is_file():
                return candidate
        return None
    return sys.executable


def _terminate(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError):
            pass
    process.kill()


def _worker_result(executable: str, payload: str, timeout: float) -> dict:
    """Enforce wall time, RSS, and output caps without buffering unbounded pipes."""

    began = time.monotonic()
    deadline = began + timeout
    failure = None
    creationflags = 0
    if os.name == "nt":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    with tempfile.TemporaryDirectory(prefix="myst-verify-") as directory, \
            tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        environment = {"PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        if os.name == "nt" and os.environ.get("SystemRoot"):
            environment["SystemRoot"] = os.environ["SystemRoot"]
        process = subprocess.Popen(  # noqa: S603 - fixed executable and argument list; no shell
            [executable, "-I", "-S", "-c", _WORKER_SOURCE],
            stdin=subprocess.PIPE, stdout=stdout_file, stderr=stderr_file,
            text=True, cwd=directory, env=environment, creationflags=creationflags,
            start_new_session=os.name == "posix",
        )
        monitor = psutil.Process(process.pid)
        pending_input = payload
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    failure = f"Timed out after {timeout:g} seconds."
                    _terminate(process)
                    process.communicate()
                    break
                try:
                    process.communicate(input=pending_input, timeout=min(0.1, remaining))
                    break
                except subprocess.TimeoutExpired:
                    # communicate() retains its buffered input; never send it twice.
                    pending_input = None
                    try:
                        if monitor.memory_info().rss > MEMORY_LIMIT_BYTES:
                            failure = f"Exceeded the {MEMORY_LIMIT_BYTES // 2**20} MiB memory limit."
                        elif os.fstat(stdout_file.fileno()).st_size > MAX_WORKER_ENVELOPE_CHARS:
                            failure = "Verification worker exceeded the stdout envelope limit."
                        elif os.fstat(stderr_file.fileno()).st_size > MAX_OUTPUT_CHARS:
                            failure = "Verification worker exceeded the stderr limit."
                        if failure:
                            _terminate(process)
                            process.communicate()
                            break
                    except psutil.NoSuchProcess:
                        pass
        finally:
            if process.poll() is None:
                _terminate(process)
                process.communicate()
        if failure is None:
            if os.fstat(stdout_file.fileno()).st_size > MAX_WORKER_ENVELOPE_CHARS:
                failure = "Verification worker exceeded the stdout envelope limit."
            elif os.fstat(stderr_file.fileno()).st_size > MAX_OUTPUT_CHARS:
                failure = "Verification worker exceeded the stderr limit."
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read(MAX_WORKER_ENVELOPE_CHARS + 1).decode("utf-8", errors="replace")
        stderr = stderr_file.read(MAX_OUTPUT_CHARS + 1).decode("utf-8", errors="replace")
    return {
        "returncode": process.returncode, "stdout": stdout[:MAX_WORKER_ENVELOPE_CHARS],
        "stderr": stderr[:MAX_OUTPUT_CHARS], "failure": failure,
        "duration_ms": round((time.monotonic() - began) * 1000, 3),
    }


def execute_python_tests(source: str, tests: str, *, timeout: float = 3,
                         prefix: str = "python", label: str = "Python block",
                         allow_execution: bool = False) -> dict:
    """Check one implementation/test pair; execution requires explicit opt-in."""

    began = time.perf_counter()
    if not isinstance(source, str) or not isinstance(tests, str):
        raise TypeError("Python source and tests must be strings.")
    timeout = min(10.0, max(1.0, float(timeout)))
    checks = []
    trees = {"tests": None}
    if source.strip():
        source_checks, trees["source"] = check_python_source(source, prefix=f"{prefix}_implementation", label=label)
        checks.extend(source_checks)
    if tests.strip():
        test_checks, trees["tests"] = check_python_source(tests, prefix=f"{prefix}_tests", label=f"{label} tests")
        checks.extend(test_checks)
    behavior = {"id": f"{prefix}_behavior", "name": f"{label}: behavioral tests",
                "status": "skipped", "kind": "python_execution"}
    checks.append(behavior)
    result = {"status": "failed", "checks": checks, "tests": [], "stdout": "", "duration_ms": 0}
    if any(check["status"] == "failed" for check in checks):
        behavior["detail"] = "Execution refused because a static check failed."
        result["duration_ms"] = round((time.perf_counter() - began) * 1000, 3)
        return result
    names = _test_names(trees["tests"])
    if not tests.strip():
        result["status"] = "unverified"
        behavior.update(status="unverified", detail="No myst-test block was supplied; syntax and static checks only.")
        result["duration_ms"] = round((time.perf_counter() - began) * 1000, 3)
        return result
    if not names:
        result["status"] = "unverified"
        behavior.update(status="unverified", detail="Define at least one test_* function using plain assert statements.")
        result["duration_ms"] = round((time.perf_counter() - began) * 1000, 3)
        return result
    if len(names) > MAX_TESTS:
        result["status"] = "failed"
        behavior.update(status="failed", detail=f"Too many test functions: {len(names)}; limit is {MAX_TESTS}.")
        result["duration_ms"] = round((time.perf_counter() - began) * 1000, 3)
        return result
    if not allow_execution:
        result["status"] = "unverified"
        behavior.update(status="unverified", detail="Static checks passed. Behavioral execution is off; explicit user consent is required.")
        result["duration_ms"] = round((time.perf_counter() - began) * 1000, 3)
        return result
    executable = _python_executable()
    if executable is None:
        result["status"] = "unverified"
        behavior.update(status="unverified", detail="Static checks passed. Behavioral execution needs the bundled or configured Python 3.11 runtime.")
        result["duration_ms"] = round((time.perf_counter() - began) * 1000, 3)
        return result
    payload = json.dumps({
        "source": source, "tests": tests, "timeout": timeout,
        "allowed": sorted(ALLOWED_MODULE_NAMES), "test_names": names,
    }, allow_nan=False)
    if len(payload) > 1_000_000:
        result["status"] = "failed"
        behavior.update(status="failed", detail="Escaped Python payload exceeds the 1 MB subprocess limit.")
        result["duration_ms"] = round((time.perf_counter() - began) * 1000, 3)
        return result
    completed = _worker_result(executable, payload, timeout + 0.5)
    result["duration_ms"] = round((time.perf_counter() - began) * 1000, 3)
    result["stdout"] = completed["stdout"][:MAX_OUTPUT_CHARS]
    worker = None
    if completed["stdout"]:
        try:
            worker = json.loads(completed["stdout"].splitlines()[-1])
        except (ValueError, IndexError):
            worker = None
    if worker is None:
        detail = completed["failure"] or completed["stderr"][-2000:] or f"Python worker exited with code {completed['returncode']}."
        result["status"] = "failed"
        behavior.update(status="failed", detail=detail)
        return result
    result["tests"] = worker.get("tests", [])
    result["stdout"] = worker.get("stdout", "")[:MAX_OUTPUT_CHARS]
    result["status"] = worker.get("status", "failed")
    behavior["status"] = result["status"] if result["status"] in ("passed", "failed", "unverified") else "failed"
    if completed["failure"]:
        result["status"] = behavior["status"] = "failed"
        behavior["detail"] = completed["failure"]
    elif result["status"] == "passed":
        behavior["detail"] = f"{len(result['tests'])} test(s) passed in the restricted Python subprocess."
    else:
        behavior["detail"] = worker.get("error") or "One or more Python tests failed; inspect the individual results."
    return result


# Executed with python -I -S -c. Payload arrives on stdin; no package imports or
# workspace files are needed, which also works from the portable desktop folder.
_WORKER_SOURCE = r'''
import builtins
import importlib
import io
import json
import math
import sys
import time
import traceback
import types

raw_payload = sys.stdin.buffer.read(1000001)
if len(raw_payload) > 1000000:
    raise ValueError("Verification payload exceeds 1 MB")
payload = json.loads(raw_payload)
allowed = frozenset(payload["allowed"])
module_cache = {name: importlib.import_module(name) for name in allowed}
original_import = builtins.__import__
original_stdout = sys.stdout
original_stderr = sys.stderr

class ModuleView:
    """Expose approved values, never unrestricted module objects or private state."""

    __slots__ = ("_module",)

    def __init__(self, module):
        object.__setattr__(self, "_module", module)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError("Private module attributes are not available")
        module_name = self._module.__name__
        if module_name == "string" and name == "Formatter":
            raise ImportError("string.Formatter is not available in verified Python")
        if module_name == "typing" and name in {"io", "re"}:
            raise ImportError("Deprecated typing aliases are not available in verified Python")
        value = getattr(self._module, name)
        if isinstance(value, types.ModuleType):
            if value.__name__ not in allowed:
                raise ImportError("Module-valued attributes are restricted: " + value.__name__)
            return ModuleView(value)
        return value

def safe_type(value):
    result = builtins.type(value)
    # Do not expose the ModuleView implementation class or recover the original
    # metaclass through type(SomeClass). Ordinary value type checks remain available.
    if isinstance(value, ModuleView) or result is builtins.type:
        raise TypeError("Module and metaclass introspection are not available in verified Python")
    return result

class LimitedWriter:
    def __init__(self):
        self.parts = []
        self.length = 0
    def write(self, value):
        value = str(value)
        remaining = max(0, 16000 - self.length)
        if remaining:
            part = value[:remaining]
            self.parts.append(part)
            self.length += len(part)
        return len(value)
    def flush(self):
        pass
    def getvalue(self):
        return "".join(self.parts)

capture_out = LimitedWriter()
capture_err = LimitedWriter()
sys.stdout = capture_out
sys.stderr = capture_err

def restricted_import(name, globals=None, locals=None, fromlist=None, level=0):
    if level or name not in allowed:
        raise ImportError("Import is not allowlisted: " + name)
    target = name if fromlist else name.split(".", 1)[0]
    if target not in allowed:
        raise ImportError("Import is not allowlisted: " + target)
    module = module_cache.get(target)
    if module is None:
        module = importlib.import_module(target)
        module_cache[target] = module
    return ModuleView(module)

def safe_print(*args, **kwargs):
    if set(kwargs) - {"sep", "end"}:
        raise ValueError("Only sep and end are supported by verified print().")
    separator = str(kwargs.get("sep", " "))
    ending = str(kwargs.get("end", "\n"))
    capture_out.write(separator.join(str(value) for value in args) + ending)

in_audit = False

def audit(event, args):
    global in_audit
    if in_audit:
        return
    in_audit = True
    try:
        caller = sys._getframe(1)
        module_name = caller.f_globals.get("__name__")
        filename = caller.f_code.co_filename.replace("\\", "/")
        trusted_dataclass = (
            caller.f_code.co_name == "_create_fn" and module_name == "dataclasses"
            and filename.rsplit("/", 1)[-1] == "dataclasses.py"
        )
        trusted_namedtuple = (
            caller.f_code.co_name == "namedtuple" and module_name == "collections"
            and filename.endswith("/collections/__init__.py")
        )
        trusted_codegen = trusted_dataclass or trusted_namedtuple
        if event in ("open", "io.open_code", "input", "glob"):
            raise PermissionError("Blocked audit event: " + event)
        if event == "compile" and not trusted_codegen:
            raise PermissionError("Blocked audit event: compile")
        if event == "exec" and not trusted_codegen and (not args or id(args[0]) not in approved_code_ids):
            raise PermissionError("Only the approved implementation/test code objects may execute")
        if event.startswith(("socket.", "subprocess.", "os.", "shutil.", "pathlib.", "ctypes.",
                             "multiprocessing.", "resource.", "gc.", "inspect.", "sys.")):
            if not (trusted_namedtuple and event == "sys._getframe"):
                raise PermissionError("Blocked audit event: " + event)
        if event == "import" and args and str(args[0]) not in allowed:
            raise PermissionError("Blocked import: " + str(args[0]))
    finally:
        in_audit = False

if sys.platform != "win32":
    try:
        import resource
        cpu = max(1, int(math.ceil(float(payload["timeout"]) + 1)))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        resource.setrlimit(resource.RLIMIT_AS, (256 * 2**20, 256 * 2**20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (2**20, 2**20))
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
    except (ImportError, ValueError, OSError):
        pass

approved_code_ids = set()

safe_names = (
    "abs all any ascii bin bool callable chr classmethod complex dict divmod enumerate "
    "filter float format frozenset hash hex int isinstance issubclass iter len list map "
    "max min next object oct ord pow property range repr reversed round set slice sorted "
    "staticmethod str sum super tuple type zip Exception ArithmeticError AssertionError "
    "AttributeError IndexError KeyError LookupError NameError NotImplementedError "
    "OverflowError RecursionError RuntimeError StopIteration TypeError ValueError ZeroDivisionError"
).split()
safe_builtins = {name: getattr(builtins, name) for name in safe_names}
safe_builtins.update({"__build_class__": builtins.__build_class__, "__import__": restricted_import,
                      "print": safe_print, "type": safe_type})
namespace = {"__builtins__": safe_builtins, "__name__": "myst_verification"}
result = {"status": "failed", "tests": [], "stdout": "", "error": None}

def error_text(exc):
    try:
        return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__, limit=3))[-2000:]
    except BaseException:
        return type(exc).__name__ + ": " + str(exc)

source_code = test_code = None
setup_error = None
try:
    if payload["source"].strip():
        source_code = compile(payload["source"], "<myst-implementation>", "exec")
        approved_code_ids.add(id(source_code))
    test_code = compile(payload["tests"], "<myst-tests>", "exec")
    approved_code_ids.add(id(test_code))
except BaseException as exc:
    setup_error = exc

sys.addaudithook(audit)
try:
    if setup_error is not None:
        raise setup_error
    if source_code is not None:
        exec(source_code, namespace)
    exec(test_code, namespace)
except BaseException as exc:
    result["error"] = "Implementation/test setup failed: " + error_text(exc)
else:
    tests = []
    for name in payload["test_names"]:
        function = namespace.get(name)
        if not isinstance(function, types.FunctionType):
            tests.append({"name": name, "status": "failed", "duration_ms": 0, "error": "Test is not a plain Python function."})
            continue
        began = time.perf_counter()
        try:
            function()
        except BaseException as exc:
            tests.append({"name": name, "status": "failed", "duration_ms": round((time.perf_counter() - began) * 1000, 3), "error": error_text(exc)})
        else:
            tests.append({"name": name, "status": "passed", "duration_ms": round((time.perf_counter() - began) * 1000, 3), "error": None})
    result["tests"] = tests
    result["status"] = "passed" if tests and all(test["status"] == "passed" for test in tests) else "failed"
    if result["status"] == "failed":
        result["error"] = "One or more test_* functions failed."

result["stdout"] = capture_out.getvalue()
sys.stdout = original_stdout
sys.stderr = original_stderr
original_stdout.write(json.dumps(result, allow_nan=False))
original_stdout.flush()
'''
