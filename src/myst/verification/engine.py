"""Per-request reasoning contracts and honest, reproducible verification reports."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import time
import uuid
from decimal import Decimal, InvalidOperation

from .python_sandbox import execute_python_tests
from .scene import evaluate_expression, validate_scene

MODES = ("auto", "reasoning", "code", "scene")
WORKBENCH_LANGUAGES = {"myst-plan", "myst-test", "myst-check", "myst-scene"}
_DISPLAY_WORKBENCH_LANGUAGES = WORKBENCH_LANGUAGES | {"myst-tool"}
RESERVED_TOKENS = ("<pad>", "<bos>", "<eos>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|tool|>")
_FENCE = re.compile(r"```([A-Za-z0-9_+-]+)[ \t]*\r?\n(.*?)```", re.DOTALL)
_NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
_SCENE_PROMPT = """For a 3D request, append exactly one ```myst-scene fence containing JSON, not JavaScript.
Use schema "myst.scene.v1", a short title, and 1–64 objects. Supported object types:
sphere(radius), box(size), cylinder(radius_top,radius_bottom,height), torus(radius,tube),
line(points), points(points,size), arrow(direction), graph(nodes,edges), mesh(positions,indices),
and surface(expression,x,y,resolution). Colors use #rrggbb; positions/rotations are [x,y,z].
For surfaces use z=f(x,y) with x/y variables and safe math functions, for example:
{"schema":"myst.scene.v1","title":"Wave","objects":[{"id":"wave","type":"surface","expression":"sin(sqrt(x*x+y*y))","x":[-5,5],"y":[-5,5],"resolution":32,"color":"#9db4ff"}]}
Prefer primitives, graphs, and surfaces over large explicit meshes. Python validates the scene before rendering."""


def classify_request(content: str, mode: str = "auto") -> list[str]:
    """Route a request to explicit verification capabilities using transparent rules."""

    if mode not in MODES:
        raise ValueError(f"Unknown workbench mode: {mode}")
    if mode != "auto":
        return [mode]
    text = content.lower()
    intents = []
    if re.search(r"\b(3d|visuali[sz]e|visuali[sz]ation|scene|mesh|surface|sphere|cube|orbit|vector|diagram|plot)\b", text):
        intents.append("scene")
    if re.search(r"\b(code|coding|python|function|debug|implement|algorithm|typescript|javascript|pytest|unittest|sql|regex|api)\b", text):
        intents.append("code")
    if re.search(r"\b(reason|reasoning|prove|proof|math|calculate|solve|logic|puzzle|equation|why|compare|analy[sz]e|tank|hours?)\b", text):
        intents.append("reasoning")
    return intents or ["general"]


def build_verification_prompt(base_prompt: str, intents: list[str], *, compact: bool = False,
                              generated_python_consent: bool = False) -> str:
    """Add output contracts without asking the model to claim unrun tests passed."""

    general = ("Local Python checks run after generation. Never claim unrun checks passed."
               if compact else
               "Myst Verified Workbench runs local Python checks after generation. Never claim that a test, calculation, or scene passed unless the verification report says so. Give a concise explanation rather than private internal chain-of-thought.")
    sections = [base_prompt.strip(), general]
    if "reasoning" in intents:
        sections.append("Add myst-plan steps; numeric answers need a myst-check expression and 'Answer: <number>'." if compact else
                        "Include a ```myst-plan fence with 2–6 short, checkable steps. For a numeric problem, also include a ```myst-check fence containing only an independent arithmetic expression, and end with 'Answer: <number>'.")
    if "code" in intents:
        consent = " Behavioral execution is enabled by explicit user consent." if generated_python_consent else " Behavioral execution is off unless the user explicitly opts in; never claim those tests ran."
        sections.append(("Python answers need a python fence and myst-test test_* functions with plain asserts." if compact else
                        "For Python, provide the implementation in a ```python fence followed by a ```myst-test fence. Define test_* functions with plain assert statements and no pytest import. Cover normal, edge, and failure cases. One implementation block pairs with all test blocks; multiple implementations require one equally positioned test block each.") + consent)
    if "scene" in intents:
        sections.append("3D answers need one myst-scene JSON fence using schema myst.scene.v1; Python validates it before rendering." if compact else _SCENE_PROMPT)
    return "\n\n".join(section for section in sections if section)


def _blocks(response: str) -> list[dict]:
    return [
        {"language": match.group(1).lower(), "content": match.group(2).strip(),
         "start": match.start(), "end": match.end()}
        for match in _FENCE.finditer(response)
    ]


def strip_workbench_blocks(response: str) -> str:
    """Hide machine-readable artifacts while leaving the answer and Python code visible."""

    def replace(match: re.Match) -> str:
        return "\n" if match.group(1).lower() in _DISPLAY_WORKBENCH_LANGUAGES else match.group(0)

    cleaned = _FENCE.sub(replace, response)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _plan(blocks: list[dict]) -> list[str]:
    if not blocks:
        return []
    lines = []
    for block in blocks:
        for line in block["content"].splitlines():
            line = line.strip()
            if not line:
                continue
            match = re.match(r"^(?:\d+[.)]|[-*])\s+(.*)$", line)
            lines.append((match.group(1) if match else line).strip()[:500])
    return lines[:8]


def _final_number(text: str) -> Decimal | None:
    marked = re.findall(rf"####\s*({_NUMBER})", text)
    answered = re.findall(rf"(?i)(?:final\s+answer|answer)\s*(?:is\s*|:)?\s*\**\s*({_NUMBER})", text)
    candidates = marked or answered
    if not candidates:
        return None
    try:
        return Decimal(candidates[-1].replace(",", ""))
    except InvalidOperation:
        return None


def _json_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str):
    raise ValueError(f"Non-finite JSON number: {value}")


def _check(identifier: str, name: str, status: str, detail: str, kind: str = "python", **extra) -> dict:
    return {"id": identifier, "name": name, "status": status, "detail": detail, "kind": kind, **extra}


class VerificationEngine:
    def __init__(self, timeout: float = 3, *, generated_python_consent: bool = False):
        self.timeout = min(10.0, max(1.0, float(timeout)))
        self.generated_python_consent = generated_python_consent is True

    def preflight(self, content: str, mode: str = "auto", *, prompt_tokens: int | None = None,
                  context: int | None = None, max_new_tokens: int | None = None,
                  dropped_messages: int = 0, preparation_error: str | None = None) -> dict:
        began = time.perf_counter()
        try:
            intents = classify_request(content, mode)
            routing_error = None
        except ValueError as exc:
            intents, routing_error = ["general"], str(exc)
        valid_request = isinstance(content, str) and bool(content.strip()) and len(content) <= 32768 and routing_error is None
        checks = [_check(
            "request_contract", "Request schema and content limits",
            "passed" if valid_request else "failed",
            routing_error or (f"Validated {len(content)} characters and mode {mode}." if valid_request else "Content must contain 1–32768 characters and use a supported mode."),
        )]
        if preparation_error:
            context_status, context_detail = "failed", preparation_error
        elif prompt_tokens is not None and context is not None and max_new_tokens is not None:
            fits = prompt_tokens > 0 and prompt_tokens + max_new_tokens <= context
            context_status = "passed" if fits else "failed"
            context_detail = f"Prompt {prompt_tokens} + output reserve {max_new_tokens} ≤ context {context}; {dropped_messages} old message(s) trimmed."
        else:
            context_status, context_detail = "skipped", "Runtime context measurement was unavailable."
        checks.append(_check("context_budget", "Tokenizer and context-budget preflight", context_status, context_detail))
        checks.append(_check(
            "verification_plan", "Python verification plan", "passed",
            "Selected capabilities: " + ", ".join(intents) + ". Every response receives structural checks; artifacts receive capability-specific tests. "
            + ("Generated Python behavioral execution is explicitly enabled." if self.generated_python_consent else "Generated Python behavioral execution is off without explicit user consent."),
        ))
        return {
            "id": str(uuid.uuid4()), "mode": mode, "intents": intents, "checks": checks,
            "created_at": time.time(),
            "duration_ms": round((time.perf_counter() - began) * 1000, 3),
            "status": "failed" if any(check["status"] == "failed" for check in checks) else "passed",
        }

    def verify_response(self, request_content: str, response: str, mode: str = "auto",
                        preflight: dict | None = None) -> dict:
        began = time.perf_counter()
        preflight = preflight or self.preflight(request_content, mode)
        intents = list(preflight.get("intents") or classify_request(request_content, mode))
        blocks = _blocks(response)
        languages = {block["language"] for block in blocks}
        if languages & {"python", "py", "python3", "myst-test"} and "code" not in intents:
            intents.append("code")
        if "myst-scene" in languages and "scene" not in intents:
            intents.append("scene")
        if "myst-check" in languages and "reasoning" not in intents:
            intents.append("reasoning")
        checks = copy.deepcopy(preflight.get("checks", []))
        tests, warnings = [], []
        scene = None
        scene_stats = {}

        response_ok = isinstance(response, str) and bool(response.strip()) and len(response) <= 200_000
        checks.append(_check("response_contract", "Response content and size", "passed" if response_ok else "failed",
                             f"Received {len(response)} characters." if response_ok else "Response is empty or exceeds 200,000 characters."))
        leaked = [token for token in RESERVED_TOKENS if token in response]
        checks.append(_check("special_token_leak", "Chat-special-token containment", "failed" if leaked else "passed",
                             f"Reserved tokens found: {leaked}" if leaked else "No chat-control tokens leaked into the response."))
        unknown = sorted({block["language"] for block in blocks if block["language"].startswith("myst-")} - WORKBENCH_LANGUAGES)
        balanced = response.count("```") % 2 == 0
        artifact_ok = balanced and not unknown
        checks.append(_check("workbench_artifacts", "Workbench fence structure", "passed" if artifact_ok else "failed",
                             "Fences are balanced and use recognized artifact types." if artifact_ok else f"Unbalanced fences: {not balanced}; unknown artifacts: {unknown}."))

        plan_blocks = [block for block in blocks if block["language"] == "myst-plan"]
        plan = _plan(plan_blocks)
        if plan:
            checks.append(_check("reasoning_plan", "Concise model-provided plan", "passed",
                                 f"Extracted {len(plan)} step(s). This is a summary, not proof of correctness.", kind="model_output", steps=plan))
        elif "reasoning" in intents:
            checks.append(_check("reasoning_plan", "Concise model-provided plan", "unverified",
                                 "No myst-plan artifact was supplied; the answer's reasoning cannot be audited from a plan."))

        python_blocks = [block for block in blocks if block["language"] in ("python", "py", "python3")]
        test_blocks = [block for block in blocks if block["language"] == "myst-test"]
        if python_blocks or test_blocks or "code" in intents:
            if not python_blocks and not test_blocks:
                checks.append(_check("python_implementation", "Python implementation artifact", "unverified",
                                     "No Python implementation or myst-test artifact was supplied."))
            elif not python_blocks:
                result = execute_python_tests("", "\n\n".join(block["content"] for block in test_blocks),
                                              timeout=self.timeout, prefix="reasoning_python", label="Reasoning checks",
                                              allow_execution=self.generated_python_consent)
                checks.extend(result["checks"])
                tests.append({"block": 0, "tests": result["tests"], "stdout": result["stdout"]})
            else:
                pairing_ok = len(python_blocks) == 1 or len(test_blocks) in (0, len(python_blocks))
                if not pairing_ok:
                    checks.append(_check("python_test_pairing", "Implementation/test pairing", "failed",
                                         "Multiple Python blocks need either no tests or exactly one equally positioned myst-test block per implementation."))
                for index, block in enumerate(python_blocks):
                    if len(python_blocks) == 1:
                        test_source = "\n\n".join(item["content"] for item in test_blocks)
                    elif pairing_ok and index < len(test_blocks):
                        test_source = test_blocks[index]["content"]
                    else:
                        test_source = ""
                    result = execute_python_tests(block["content"], test_source, timeout=self.timeout,
                                                  prefix=f"python_{index + 1}", label=f"Python block {index + 1}",
                                                  allow_execution=self.generated_python_consent)
                    checks.extend(result["checks"])
                    tests.append({"block": index + 1, "tests": result["tests"], "stdout": result["stdout"]})
        non_python = sorted({block["language"] for block in blocks if block["language"] in ("javascript", "js", "typescript", "ts", "java", "cpp", "rust", "go")})
        if non_python:
            checks.append(_check("non_python_behavior", "Non-Python behavioral coverage", "unverified",
                                 f"No executor is configured for {non_python}; markdown structure only. Python artifacts were still checked."))

        check_blocks = [block for block in blocks if block["language"] == "myst-check"]
        for index, block in enumerate(check_blocks, 1):
            expression_id = f"math_expression_{index}"
            try:
                calculated = evaluate_expression(block["content"])
            except ValueError as exc:
                checks.append(_check(expression_id, f"Independent arithmetic expression {index}", "failed", str(exc)))
                continue
            checks.append(_check(expression_id, f"Independent arithmetic expression {index}", "passed",
                                 f"Python evaluated the expression to {calculated:.12g}.", kind="python_execution", value=calculated))
            expected = _final_number(response)
            if expected is None:
                checks.append(_check(f"math_answer_{index}", f"Final numeric answer {index}", "unverified",
                                     "End the response with 'Answer: <number>' so the expression can be compared."))
                continue
            actual = Decimal(str(calculated))
            tolerance = max(Decimal("1e-9"), abs(expected) * Decimal("1e-9"))
            matches = abs(actual - expected) <= tolerance
            checks.append(_check(f"math_answer_{index}", f"Expression/final-answer agreement {index}",
                                 "passed" if matches else "failed",
                                 f"Expression={actual}; final answer={expected}; tolerance={tolerance}.",
                                 kind="python_execution"))
        if "reasoning" in intents and not check_blocks and not tests:
            checks.append(_check("independent_reasoning_check", "Independent reasoning check", "unverified",
                                 "No myst-check expression or executable myst-test artifact was supplied; structural checks do not prove the conclusion."))

        scene_blocks = [block for block in blocks if block["language"] == "myst-scene"]
        if scene_blocks or "scene" in intents:
            if not scene_blocks:
                checks.append(_check("scene_artifact", "3D scene artifact", "unverified",
                                     "No myst-scene JSON artifact was supplied."))
            if len(scene_blocks) > 1:
                checks.append(_check("scene_cardinality", "Single renderable scene", "failed",
                                     "A chat response may contain at most one myst-scene block."))
            for index, block in enumerate(scene_blocks, 1):
                try:
                    payload = json.loads(block["content"], object_pairs_hook=_json_object,
                                         parse_constant=_reject_json_constant)
                except (ValueError, TypeError) as exc:
                    checks.append(_check(f"scene_json_{index}", f"3D scene JSON {index}", "failed", str(exc)))
                    continue
                report = validate_scene(payload)
                for check in report["checks"]:
                    item = copy.deepcopy(check)
                    item["id"] = f"scene_{index}_{item['id']}"
                    item["name"] = f"3D scene {index}: {item['name']}"
                    checks.append(item)
                warnings.extend(report["warnings"])
                scene_stats = report["stats"]
                if report["valid"] and scene is None:
                    scene = report["scene"]

        statuses = [check["status"] for check in checks]
        if "failed" in statuses:
            status = "failed"
        elif "unverified" in statuses:
            status = "unverified"
        else:
            status = "passed"
        summary = {name: statuses.count(name) for name in ("passed", "failed", "unverified", "skipped")}
        behavioral = any(check["kind"] == "python_execution" and check["status"] in ("passed", "failed") for check in checks) or scene is not None
        if status == "failed":
            scope = "Verification found failures. Do not treat the response as validated; inspect the failed checks."
        elif status == "unverified":
            scope = "Some behavior remains unverified. Structural checks are not proof of semantic correctness."
        elif behavioral:
            scope = "Executed Python/artifact checks passed. This does not prove problem interpretation or real-world correctness."
        else:
            scope = "Structural Python checks passed only; semantic correctness was not established."
        return {
            "id": preflight.get("id", str(uuid.uuid4())), "mode": mode, "intents": intents,
            "status": status, "scope": scope, "checks": checks, "summary": summary,
            "plan": plan, "tests": tests, "scene": scene, "scene_stats": scene_stats,
            "warnings": warnings, "behavioral_checks_run": behavioral,
            "response_sha256": hashlib.sha256(response.encode()).hexdigest(),
            "created_at": preflight.get("created_at", time.time()),
            "duration_ms": round(preflight.get("duration_ms", 0) + (time.perf_counter() - began) * 1000, 3),
        }
