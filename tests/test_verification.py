import json

import pytest

from myst.verification import VerificationEngine, classify_request, strip_workbench_blocks
from myst.verification.python_sandbox import MAX_OUTPUT_CHARS, execute_python_tests


def test_request_router_is_explicit_and_transparent():
    assert classify_request("Write Python and visualize a 3D surface") == ["scene", "code"]
    assert classify_request("Solve this equation", "reasoning") == ["reasoning"]
    assert classify_request("Hello there") == ["general"]
    with pytest.raises(ValueError):
        classify_request("hello", "unknown")


def test_python_tests_execute_normal_and_edge_cases():
    result = execute_python_tests(
        "def add(a, b):\n    return a + b\n",
        "def test_add():\n    assert add(2, 3) == 5\n\ndef test_edge():\n    assert add(-2, 2) == 0\n",
        timeout=2, allow_execution=True,
    )
    assert result["status"] == "passed"
    assert [test["status"] for test in result["tests"]] == ["passed", "passed"]
    assert result["checks"][-1]["kind"] == "python_execution"


def test_python_assertion_failure_is_not_reported_as_passed():
    result = execute_python_tests("def add(a, b):\n    return a - b\n",
                                  "def test_add():\n    assert add(2, 3) == 5\n", timeout=2, allow_execution=True)
    assert result["status"] == "failed"
    assert result["tests"][0]["status"] == "failed"
    assert "AssertionError" in result["tests"][0]["error"]


def test_python_without_tests_is_honestly_unverified():
    result = execute_python_tests("def add(a, b):\n    return a + b\n", "")
    assert result["status"] == "unverified"
    assert result["checks"][-1]["status"] == "unverified"


@pytest.mark.parametrize("source", [
    "import os\n",
    "import socket\n",
    "from subprocess import run\n",
    "def f():\n    return open('/etc/passwd')\n",
    "def f():\n    return ().__class__\n",
    "def f():\n    return globals()\n",
])
def test_python_blocked_capabilities_never_execute(source):
    result = execute_python_tests(source, "def test_bad():\n    assert True\n")
    assert result["status"] == "failed"
    assert any(check["id"].endswith("security") and check["status"] == "failed" for check in result["checks"])
    assert result["checks"][-1]["status"] == "skipped"


def test_python_syntax_error_is_reported_before_execution():
    result = execute_python_tests("def broken(:\n", "def test_bad():\n    assert True\n")
    assert result["status"] == "failed"
    assert result["checks"][0]["status"] == "failed"
    assert "Line 1" in result["checks"][0]["detail"]


def test_python_timeout_kills_worker():
    result = execute_python_tests("", "def test_loop():\n    while True:\n        pass\n", timeout=1, allow_execution=True)
    assert result["status"] == "failed"
    assert "Timed out" in result["checks"][-1]["detail"]


def test_python_stdout_is_capped():
    result = execute_python_tests("", "def test_output():\n    print('x' * 20000)\n    assert True\n", timeout=2, allow_execution=True)
    assert result["status"] == "passed"
    assert len(result["stdout"]) <= MAX_OUTPUT_CHARS


def test_engine_runs_code_and_separates_artifacts_from_answer():
    engine = VerificationEngine(timeout=2, generated_python_consent=True)
    response = """Implementation:
```python
def add(a, b):
    return a + b
```
```myst-test
def test_add():
    assert add(2, 3) == 5
```
"""
    report = engine.verify_response("Write Python for add", response, "code")
    assert report["status"] == "passed"
    assert report["behavioral_checks_run"] is True
    assert report["tests"][0]["tests"][0]["status"] == "passed"
    cleaned = strip_workbench_blocks(response)
    assert "def add" in cleaned
    assert "myst-test" not in cleaned


def test_engine_checks_arithmetic_against_final_answer():
    engine = VerificationEngine()
    response = "```myst-plan\n1. Multiply\n2. Divide\n```\n```myst-check\n6*9/(6+9)\n```\nAnswer: 3.6"
    report = engine.verify_response("Solve the tank problem", response, "reasoning")
    assert report["status"] == "passed"
    assert report["plan"] == ["Multiply", "Divide"]
    wrong = engine.verify_response("Solve", "```myst-check\n2+2\n```\nAnswer: 5", "reasoning")
    assert wrong["status"] == "failed"
    assert any(check["id"] == "math_answer_1" and check["status"] == "failed" for check in wrong["checks"])


def test_invalid_complex_arithmetic_becomes_a_failed_check_not_a_stream_error():
    response = "```myst-check\n(-1)**0.5\n```\nAnswer: 1"
    report = VerificationEngine().verify_response("Solve", response, "reasoning")
    assert report["status"] == "failed"
    assert any(check["id"] == "math_expression_1" and check["status"] == "failed" for check in report["checks"])


def test_general_response_scope_does_not_claim_semantic_proof():
    report = VerificationEngine().verify_response("Hello", "Hello! How can I help?")
    assert report["status"] == "passed"
    assert report["behavioral_checks_run"] is False
    assert "Structural" in report["scope"]


def test_special_token_leak_fails_response_contract():
    report = VerificationEngine().verify_response("Hello", "hello <|end|>")
    assert report["status"] == "failed"
    assert any(check["id"] == "special_token_leak" and check["status"] == "failed" for check in report["checks"])


def test_scene_artifact_is_validated_and_attached():
    scene = {"schema": "myst.scene.v1", "title": "Ball", "objects": [
        {"id": "ball", "type": "sphere", "radius": 1, "color": "#9db4ff"},
    ]}
    response = "A ball:\n```myst-scene\n" + json.dumps(scene) + "\n```"
    report = VerificationEngine().verify_response("Visualize a ball in 3D", response, "scene")
    assert report["status"] == "passed"
    assert report["scene"]["title"] == "Ball"
    assert report["scene_stats"]["objects"] == 1
    assert "myst-scene" not in strip_workbench_blocks(response)


def test_generated_python_execution_requires_explicit_consent(monkeypatch):
    import myst.verification.python_sandbox as sandbox

    def unexpected_worker(*args, **kwargs):
        raise AssertionError("A subprocess started without consent")

    monkeypatch.setattr(sandbox, "_worker_result", unexpected_worker)
    source = "def add(a, b):\n    return a + b\n"
    tests = "def test_add():\n    assert add(2, 3) == 5\n"
    result = execute_python_tests(source, tests)
    assert result["status"] == "unverified"
    assert "consent" in result["checks"][-1]["detail"]
    report = VerificationEngine().verify_response(
        "Write Python", f"```python\n{source}```\n```myst-test\n{tests}```", "code",
    )
    assert report["status"] == "unverified"
    assert report["behavioral_checks_run"] is False


@pytest.mark.parametrize("tests", [
    "import typing\ndef test_escape():\n    print(typing.sys.modules)",
    "import typing\ndef test_escape():\n    module_type = type(typing)\n    runner = module_type.__init__.__globals__['builtins'].exec\n    runner(\"print('TYPE_CANARY')\")",
    "import typing\ndef test_escape():\n    builtins = typing.sys.modules['builtins']\n    runner = builtins.getattr(builtins, 'exec')\n    runner(\"print('EXEC_CANARY')\")",
    "import typing\ndef test_escape():\n    inspect = typing.sys.modules['inspect']\n    frame = inspect.currentframe()\n    print(frame.f_back.f_globals)",
    "import typing\ndef test_escape():\n    operating_system = typing.sys.modules['os']\n    operating_system.write(1, 'OS_WRITE_CANARY'.encode())",
    "import string\ndef test_escape():\n    print(string.Formatter().vformat('{0.__class__}', (42,), {}))",
    "from typing import io\ndef test_escape():\n    print(io)",
])
def test_module_introspection_escape_probes_are_refused(tests):
    result = execute_python_tests("", tests, timeout=2, allow_execution=True)
    assert result["status"] == "failed"
    assert "EXEC_CANARY" not in result["stdout"]
    assert "OS_WRITE_CANARY" not in result["stdout"]
    assert "TYPE_CANARY" not in result["stdout"]


def test_module_wrapper_and_metaclass_type_introspection_are_refused():
    ordinary = execute_python_tests("", '''def test_normal_type_checks():
    assert type(1) is int
    assert type("value") is str
    assert type([]) is list
''', timeout=2, allow_execution=True)
    assert ordinary["status"] == "passed"

    for expression in ("type(typing)", "type(int)", "type(type(1))"):
        result = execute_python_tests("", f'''import typing
def test_restricted_type_introspection():
    {expression}
''', timeout=2, allow_execution=True)
        assert result["status"] == "failed"
        assert "Module and metaclass introspection" in result["tests"][0]["error"]


def test_dynamic_type_hint_evaluation_is_refused():
    tests = '''import typing
def test_escape():
    def annotated(value: "__import__('os')"):
        return value
    typing.get_type_hints(annotated)
'''
    result = execute_python_tests("", tests, timeout=2, allow_execution=True)
    assert result["status"] == "failed"
    assert "Blocked audit event" in result["tests"][0]["error"]


def test_allowlisted_standard_library_constructors_remain_usable():
    tests = '''import collections
import dataclasses
import decimal
import typing

@dataclasses.dataclass
class Pair:
    left: int
    right: int

def test_constructors():
    Point = collections.namedtuple("Point", ["x", "y"])
    assert Point(1, 2).x == 1
    assert dataclasses.asdict(Pair(1, 2)) == {"left": 1, "right": 2}
    assert decimal.Decimal("0.1") + decimal.Decimal("0.2") == decimal.Decimal("0.3")
    class NamedPair(typing.NamedTuple):
        x: int
        y: int
    assert NamedPair(1, 2).y == 2
    class TypedPair(typing.TypedDict):
        x: int
        y: int
    assert TypedPair(x=1, y=2)["y"] == 2
'''
    result = execute_python_tests("", tests, timeout=2, allow_execution=True)
    assert result["status"] == "passed"


def test_parent_enforces_raw_worker_envelope_cap(monkeypatch):
    import sys

    import myst.verification.python_sandbox as sandbox

    monkeypatch.setattr(sandbox, "_WORKER_SOURCE",
                        "import sys\nsys.stdin.buffer.read()\nsys.stdout.write('x' * 1000001)\n")
    result = sandbox._worker_result(sys.executable, "{}", 2)
    assert result["failure"] == "Verification worker exceeded the stdout envelope limit."
    assert len(result["stdout"]) <= sandbox.MAX_WORKER_ENVELOPE_CHARS
