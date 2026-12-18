"""Validated, data-only 3D scenes and safe mathematical surface evaluation.

Scene JSON never contains JavaScript. The browser receives normalized numbers and
primitive descriptions after Python has checked schema, geometry, and references.
Coordinates use a right-handed, Y-up convention. Surface expressions describe
z = f(x, y), and are mapped to browser coordinates as (x, z, y).
"""

from __future__ import annotations

import ast
import copy
import json
import math
import time
from pathlib import Path

SCENE_SCHEMA = "myst.scene.v1"
MAX_OBJECTS = 64
MAX_VERTICES = 5_000
MAX_INDICES = 30_000
MAX_SURFACE_RESOLUTION = 48


class SceneValidationError(ValueError):
    """A scene error with a stable verification-check identifier."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _fail(code: str, message: str):
    raise SceneValidationError(code, message)


def _number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail("scene_schema", f"{label} must be a number.")
    result = float(value)
    if not math.isfinite(result):
        _fail("finite_geometry", f"{label} must be finite.")
    return result


def _vector(value, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        _fail("scene_schema", f"{label} must contain exactly three numbers.")
    return [_number(component, f"{label}[{index}]") for index, component in enumerate(value)]


def _color(value, label: str = "color") -> str:
    if not isinstance(value, str) or not _is_color(value):
        _fail("scene_schema", f"{label} must be a six-digit hex color such as #9db4ff.")
    return value.lower()


def _is_color(value: str) -> bool:
    return len(value) == 7 and value.startswith("#") and all(c in "0123456789abcdefABCDEF" for c in value[1:])


def _text(value, label: str, maximum: int, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or len(value) > maximum or (not allow_empty and not value.strip()):
        _fail("scene_schema", f"{label} must be text between 1 and {maximum} characters.")
    return value.strip()


def _metadata(value, label: str) -> dict:
    if not isinstance(value, dict):
        _fail("scene_schema", f"{label} must be an object.")
    try:
        encoded = json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise SceneValidationError("scene_schema", f"{label} must contain finite JSON values.") from exc
    if len(encoded) > 4000:
        _fail("scene_limits", f"{label} exceeds the 4000-byte metadata limit.")
    return copy.deepcopy(value)


def _identifier(value, label: str) -> str:
    value = _text(value, label, 64)
    if not all(c.isalnum() or c in "_-" for c in value):
        _fail("scene_schema", f"{label} may contain only letters, numbers, underscores, and hyphens.")
    return value


def _common(raw: dict, index: int, allowed: set[str]) -> dict:
    if not isinstance(raw, dict):
        _fail("scene_schema", f"objects[{index}] must be an object.")
    unknown = set(raw) - allowed
    if unknown:
        _fail("scene_schema", f"objects[{index}] has unknown fields: {sorted(unknown)}.")
    identifier = _identifier(raw.get("id", f"object-{index}"), f"objects[{index}].id")
    label = raw.get("label", "")
    if label:
        label = _text(label, f"objects[{index}].label", 120)
    opacity = _number(raw.get("opacity", 1), f"objects[{index}].opacity")
    if not 0 < opacity <= 1:
        _fail("scene_schema", f"objects[{index}].opacity must be in (0, 1].")
    wireframe = raw.get("wireframe", False)
    if not isinstance(wireframe, bool):
        _fail("scene_schema", f"objects[{index}].wireframe must be boolean.")
    return {
        "id": identifier,
        "label": label,
        "color": _color(raw.get("color", "#9db4ff"), f"objects[{index}].color"),
        "opacity": opacity,
        "wireframe": wireframe,
        "position": _vector(raw.get("position", [0, 0, 0]), f"objects[{index}].position"),
        "rotation": _vector(raw.get("rotation", [0, 0, 0]), f"objects[{index}].rotation"),
        "metadata": _metadata(raw.get("metadata", {}), f"objects[{index}].metadata"),
    }


def _positive(value, label: str, *, maximum: float = 10_000) -> float:
    result = _number(value, label)
    if not 0 < result <= maximum:
        _fail("scene_schema", f"{label} must be in (0, {maximum}].")
    return result


def _segments(value, label: str, *, maximum: int = 128) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 3 <= value <= maximum:
        _fail("scene_schema", f"{label} must be an integer between 3 and {maximum}.")
    return value


def _points(value, label: str, *, minimum: int) -> list[list[float]]:
    if not isinstance(value, list) or not minimum <= len(value) <= MAX_VERTICES:
        _fail("scene_limits", f"{label} needs between {minimum} and {MAX_VERTICES} points.")
    return [_vector(point, f"{label}[{index}]") for index, point in enumerate(value)]


def _mesh(raw: dict, common: dict, label: str) -> dict:
    positions = _points(raw.get("positions"), f"{label}.positions", minimum=3)
    indices = raw.get("indices")
    if not isinstance(indices, list) or not indices or len(indices) > MAX_INDICES:
        _fail("scene_limits", f"{label}.indices needs between 1 and {MAX_INDICES} entries.")
    if indices and isinstance(indices[0], (list, tuple)):
        if any(not isinstance(triangle, (list, tuple)) or len(triangle) != 3 for triangle in indices):
            _fail("mesh_indices", f"{label}.indices triangles must each contain three indices.")
        indices = [index for triangle in indices for index in triangle]
    if len(indices) % 3:
        _fail("mesh_indices", f"{label}.indices length must be divisible by three.")
    normalized_indices = []
    for index, value in enumerate(indices):
        if isinstance(value, bool) or not isinstance(value, int):
            _fail("mesh_indices", f"{label}.indices[{index}] must be an integer.")
        if not 0 <= value < len(positions):
            _fail("mesh_indices", f"{label}.indices[{index}]={value} is outside the vertex array.")
        normalized_indices.append(value)
    return {**common, "type": "mesh", "positions": positions, "indices": normalized_indices}


_FUNCTIONS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sqrt": math.sqrt, "exp": math.exp, "floor": math.floor,
    "ceil": math.ceil, "abs": abs,
}
_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_BINARY = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}
_UNARY = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}


def evaluate_expression(expression: str, variables: dict[str, float] | None = None) -> float:
    """Evaluate a small arithmetic AST without using eval or executing names."""

    if not isinstance(expression, str) or not expression.strip() or len(expression) > 256:
        raise ValueError("Expression must contain between 1 and 256 characters.")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression: {exc.msg}.") from exc
    if sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError("Expression is too complex.")
    try:
        values = {**_CONSTANTS, **{k: float(v) for k, v in (variables or {}).items()}}
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Expression variables must be real numbers.") from exc
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Expression variables must be finite.")

    def visit(node) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("Only numeric constants are allowed.")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise ValueError(f"Unknown name {node.id!r}; available names are x, y, z, pi, e, and tau.")
            return values[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 64:
                raise ValueError("Power exponents are limited to absolute value 64.")
            try:
                return float(_BINARY[type(node.op)](left, right))
            except (ArithmeticError, OverflowError, TypeError, ValueError) as exc:
                raise ValueError(f"Expression arithmetic failed: {exc}.") from exc
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return float(_UNARY[type(node.op)](visit(node.operand)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            args = [visit(argument) for argument in node.args]
            try:
                if name in _FUNCTIONS:
                    if len(args) != 1:
                        raise ValueError(f"{name} expects one argument.")
                    return float(_FUNCTIONS[name](args[0]))
                if name == "atan2":
                    if len(args) != 2:
                        raise ValueError("atan2 expects two arguments.")
                    return float(math.atan2(*args))
                if name in ("log", "log10"):
                    if name == "log10" and len(args) != 1:
                        raise ValueError("log10 expects one argument.")
                    if name == "log" and len(args) not in (1, 2):
                        raise ValueError("log expects one argument or a value and base.")
                    return float(math.log(*args) if name == "log" else math.log10(*args))
                if name in ("min", "max"):
                    if not 1 <= len(args) <= 16:
                        raise ValueError(f"{name} expects between 1 and 16 arguments.")
                    return float((min if name == "min" else max)(args))
            except (ArithmeticError, OverflowError, TypeError, ValueError) as exc:
                raise ValueError(f"{name} failed: {exc}.") from exc
            raise ValueError(f"Function {name!r} is not allowed.")
        raise ValueError(f"Unsupported expression element: {type(node).__name__}.")

    result = float(visit(tree))
    if not math.isfinite(result):
        raise ValueError("Expression produced a non-finite result.")
    return result


def _surface(raw: dict, common: dict, label: str) -> dict:
    expression = _text(raw.get("expression"), f"{label}.expression", 256)
    domains = {}
    for axis in ("x", "y"):
        bounds = raw.get(axis)
        if not isinstance(bounds, list) or len(bounds) != 2:
            _fail("scene_schema", f"{label}.{axis} must be [minimum, maximum].")
        low = _number(bounds[0], f"{label}.{axis}[0]")
        high = _number(bounds[1], f"{label}.{axis}[1]")
        if not low < high or high - low > 1000:
            _fail("scene_schema", f"{label}.{axis} needs an increasing range with span at most 1000.")
        domains[axis] = (low, high)
    resolution = raw.get("resolution", 32)
    if isinstance(resolution, bool) or not isinstance(resolution, int) or not 2 <= resolution <= MAX_SURFACE_RESOLUTION:
        _fail("scene_limits", f"{label}.resolution must be an integer between 2 and {MAX_SURFACE_RESOLUTION}.")
    positions = []
    try:
        for row in range(resolution + 1):
            y = domains["y"][0] + (domains["y"][1] - domains["y"][0]) * row / resolution
            for column in range(resolution + 1):
                x = domains["x"][0] + (domains["x"][1] - domains["x"][0]) * column / resolution
                z = evaluate_expression(expression, {"x": x, "y": y})
                positions.append([x, z, y])
    except ValueError as exc:
        raise SceneValidationError("surface_evaluation", f"{label}: {exc}") from exc
    indices = []
    stride = resolution + 1
    for row in range(resolution):
        for column in range(resolution):
            a = row * stride + column
            b = a + 1
            c = a + stride
            d = c + 1
            indices.extend((a, c, b, b, c, d))
    common["wireframe"] = raw.get("wireframe", True)
    common["metadata"] = {
        **common["metadata"],
        "kind": "surface",
        "expression": expression,
        "x": list(domains["x"]),
        "y": list(domains["y"]),
        "resolution": resolution,
    }
    return {**common, "type": "mesh", "positions": positions, "indices": indices}


def _graph(raw: dict, common: dict, label: str) -> dict:
    nodes = raw.get("nodes")
    edges = raw.get("edges", [])
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 256:
        _fail("scene_limits", f"{label}.nodes needs between 1 and 256 entries.")
    if not isinstance(edges, list) or len(edges) > 2048:
        _fail("scene_limits", f"{label}.edges must contain at most 2048 entries.")
    normalized_nodes, identifiers = [], set()
    for index, node in enumerate(nodes):
        if not isinstance(node, dict) or set(node) - {"id", "label", "position", "color", "radius"}:
            _fail("scene_schema", f"{label}.nodes[{index}] has an invalid schema.")
        identifier = _identifier(node.get("id"), f"{label}.nodes[{index}].id")
        if identifier in identifiers:
            _fail("graph_references", f"{label} contains duplicate node id {identifier!r}.")
        identifiers.add(identifier)
        normalized_nodes.append({
            "id": identifier,
            "label": _text(node.get("label", identifier), f"{label}.nodes[{index}].label", 80),
            "position": _vector(node.get("position", [0, 0, 0]), f"{label}.nodes[{index}].position"),
            "color": _color(node.get("color", common["color"])),
            "radius": _positive(node.get("radius", 0.18), f"{label}.nodes[{index}].radius", maximum=20),
        })
    normalized_edges = []
    for index, edge in enumerate(edges):
        if not isinstance(edge, dict) or set(edge) - {"source", "target", "color", "label"}:
            _fail("scene_schema", f"{label}.edges[{index}] has an invalid schema.")
        source = _identifier(edge.get("source"), f"{label}.edges[{index}].source")
        target = _identifier(edge.get("target"), f"{label}.edges[{index}].target")
        if source not in identifiers or target not in identifiers:
            _fail("graph_references", f"{label}.edges[{index}] references an unknown node.")
        item = {"source": source, "target": target, "color": _color(edge.get("color", "#65718a"))}
        if edge.get("label"):
            item["label"] = _text(edge["label"], f"{label}.edges[{index}].label", 80)
        normalized_edges.append(item)
    return {**common, "type": "graph", "nodes": normalized_nodes, "edges": normalized_edges}


_COMMON_FIELDS = {"id", "type", "label", "color", "opacity", "wireframe", "position", "rotation", "metadata"}
_TYPE_FIELDS = {
    "mesh": {"positions", "indices"},
    "surface": {"expression", "x", "y", "resolution"},
    "sphere": {"radius", "segments"},
    "box": {"size"},
    "cylinder": {"radius_top", "radius_bottom", "height", "segments"},
    "torus": {"radius", "tube", "segments", "tube_segments"},
    "line": {"points"},
    "points": {"points", "size"},
    "arrow": {"direction", "head_length", "head_width"},
    "graph": {"nodes", "edges"},
}


def _normalize_object(raw: dict, index: int) -> tuple[dict, str]:
    if not isinstance(raw, dict):
        _fail("scene_schema", f"objects[{index}] must be an object.")
    kind = raw.get("type")
    if kind not in _TYPE_FIELDS:
        _fail("scene_schema", f"objects[{index}].type must be one of {sorted(_TYPE_FIELDS)}.")
    label = f"objects[{index}]"
    common = _common(raw, index, _COMMON_FIELDS | _TYPE_FIELDS[kind])
    if kind == "mesh":
        return _mesh(raw, common, label), kind
    if kind == "surface":
        return _surface(raw, common, label), kind
    if kind == "graph":
        return _graph(raw, common, label), kind
    if kind in ("line", "points"):
        points = _points(raw.get("points"), f"{label}.points", minimum=2 if kind == "line" else 1)
        result = {**common, "type": kind, "points": points}
        if kind == "points":
            result["size"] = _positive(raw.get("size", 0.08), f"{label}.size", maximum=10)
        return result, kind
    if kind == "arrow":
        direction = _vector(raw.get("direction"), f"{label}.direction")
        if math.sqrt(sum(component * component for component in direction)) < 1e-12:
            _fail("finite_geometry", f"{label}.direction must be nonzero.")
        return {
            **common, "type": kind, "direction": direction,
            "head_length": _positive(raw.get("head_length", 0.25), f"{label}.head_length", maximum=100),
            "head_width": _positive(raw.get("head_width", 0.12), f"{label}.head_width", maximum=100),
        }, kind
    if kind == "sphere":
        return {
            **common, "type": kind,
            "radius": _positive(raw.get("radius", 1), f"{label}.radius"),
            "segments": _segments(raw.get("segments", 32), f"{label}.segments"),
        }, kind
    if kind == "box":
        return {**common, "type": kind, "size": _vector(raw.get("size", [1, 1, 1]), f"{label}.size")}, kind
    if kind == "cylinder":
        return {
            **common, "type": kind,
            "radius_top": _positive(raw.get("radius_top", 1), f"{label}.radius_top"),
            "radius_bottom": _positive(raw.get("radius_bottom", 1), f"{label}.radius_bottom"),
            "height": _positive(raw.get("height", 2), f"{label}.height"),
            "segments": _segments(raw.get("segments", 32), f"{label}.segments"),
        }, kind
    if kind == "torus":
        tube_segments = raw.get("tube_segments", 16)
        if isinstance(tube_segments, bool) or not isinstance(tube_segments, int) or not 3 <= tube_segments <= 128:
            _fail("scene_schema", f"{label}.tube_segments must be an integer between 3 and 128.")
        return {
            **common, "type": kind,
            "radius": _positive(raw.get("radius", 1), f"{label}.radius"),
            "tube": _positive(raw.get("tube", 0.25), f"{label}.tube"),
            "segments": _segments(raw.get("segments", 48), f"{label}.segments"),
            "tube_segments": tube_segments,
        }, kind
    raise AssertionError("unreachable scene type")


def _camera(raw) -> dict:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict) or set(raw) - {"position", "target", "fov", "near", "far"}:
        _fail("scene_schema", "camera has an invalid schema.")
    fov = _number(raw.get("fov", 45), "camera.fov")
    near = _positive(raw.get("near", 0.05), "camera.near")
    far = _positive(raw.get("far", 500), "camera.far")
    if not 10 <= fov <= 120 or near >= far:
        _fail("scene_schema", "camera needs fov in [10, 120] and near < far.")
    return {
        "position": _vector(raw.get("position", [6, 5, 8]), "camera.position"),
        "target": _vector(raw.get("target", [0, 0, 0]), "camera.target"),
        "fov": fov, "near": near, "far": far,
    }


def _stats(objects: list[dict], kinds: list[str]) -> tuple[dict, list[str]]:
    vertices = sum(len(obj.get("positions", obj.get("points", []))) for obj in objects)
    triangles = sum(len(obj.get("indices", [])) // 3 for obj in objects)
    degenerate = 0
    coordinates = []
    for obj in objects:
        coordinates.extend(obj.get("positions", obj.get("points", [])))
        coordinates.extend(node["position"] for node in obj.get("nodes", []))
        positions = obj.get("positions", [])
        indices = obj.get("indices", [])
        for offset in range(0, len(indices), 3):
            a, b, c = (positions[index] for index in indices[offset:offset + 3])
            ab = [b[i] - a[i] for i in range(3)]
            ac = [c[i] - a[i] for i in range(3)]
            cross = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]]
            if sum(component * component for component in cross) <= 1e-24:
                degenerate += 1
    bounds = None
    if coordinates:
        bounds = {
            "min": [min(point[axis] for point in coordinates) for axis in range(3)],
            "max": [max(point[axis] for point in coordinates) for axis in range(3)],
        }
    stats = {
        "objects": len(objects), "vertices": vertices, "triangles": triangles,
        "graph_nodes": sum(len(obj.get("nodes", [])) for obj in objects),
        "graph_edges": sum(len(obj.get("edges", [])) for obj in objects),
        "degenerate_triangles": degenerate, "local_bounds": bounds,
        "surfaces": kinds.count("surface"),
    }
    warnings = [f"{degenerate} zero-area triangles were found; they render no visible pixels."] if degenerate else []
    return stats, warnings


def validate_scene(payload: dict) -> dict:
    """Return a normalized scene and an explicit Python verification report."""

    began = time.perf_counter()
    definitions = [
        ("scene_schema", "Scene JSON schema and object types"),
        ("scene_limits", "Scene resource and array-size limits"),
        ("finite_geometry", "Finite coordinates and nonzero vectors"),
        ("mesh_indices", "Triangle shape and vertex-index bounds"),
        ("graph_references", "Unique graph nodes and valid edge references"),
        ("surface_evaluation", "Safe Python arithmetic for mathematical surfaces"),
    ]
    checks = [{"id": identifier, "name": name, "status": "skipped", "kind": "python"} for identifier, name in definitions]
    by_id = {check["id"]: check for check in checks}
    if not isinstance(payload, dict):
        by_id["scene_schema"].update(status="failed", detail="Scene root must be a JSON object.")
        return _scene_report(False, None, checks, {}, [], began)
    try:
        unknown = set(payload) - {"schema", "title", "description", "background", "camera", "objects", "metadata"}
        if unknown:
            _fail("scene_schema", f"Scene has unknown root fields: {sorted(unknown)}.")
        if payload.get("schema") != SCENE_SCHEMA:
            _fail("scene_schema", f"Scene schema must be {SCENE_SCHEMA!r}.")
        raw_objects = payload.get("objects")
        if not isinstance(raw_objects, list) or not 1 <= len(raw_objects) <= MAX_OBJECTS:
            _fail("scene_limits", f"Scene needs between 1 and {MAX_OBJECTS} objects.")
        objects, kinds, identifiers = [], [], set()
        for index, raw in enumerate(raw_objects):
            obj, kind = _normalize_object(raw, index)
            if obj["id"] in identifiers:
                _fail("scene_schema", f"Duplicate object id {obj['id']!r}.")
            identifiers.add(obj["id"])
            objects.append(obj)
            kinds.append(kind)
        if sum(len(obj.get("positions", obj.get("points", []))) for obj in objects) > 50_000:
            _fail("scene_limits", "Scene exceeds the combined 50,000-vertex limit.")
        normalized = {
            "schema": SCENE_SCHEMA,
            "title": _text(payload.get("title", "Untitled scene"), "title", 160),
            "description": _text(payload.get("description", ""), "description", 1000, allow_empty=True),
            "background": _color(payload.get("background", "#0b0d10"), "background"),
            "camera": _camera(payload.get("camera")),
            "objects": objects,
            "metadata": _metadata(payload.get("metadata", {}), "metadata"),
        }
        stats, warnings = _stats(objects, kinds)
    except SceneValidationError as exc:
        by_id["scene_schema"].update(status="passed" if exc.code not in ("scene_schema", "scene_limits") else "failed",
                                      detail="Root JSON parsed; object normalization stopped at the error below.")
        by_id[exc.code].update(status="failed", detail=str(exc))
        return _scene_report(False, None, checks, {}, [], began)
    except (TypeError, ValueError, OverflowError) as exc:
        by_id["scene_schema"].update(status="failed", detail=f"Invalid scene: {exc}")
        return _scene_report(False, None, checks, {}, [], began)
    for check in checks:
        identifier = check["id"]
        applicable = (
            identifier in ("scene_schema", "scene_limits", "finite_geometry")
            or identifier == "mesh_indices" and any(kind in ("mesh", "surface") for kind in kinds)
            or identifier == "graph_references" and "graph" in kinds
            or identifier == "surface_evaluation" and "surface" in kinds
        )
        check["status"] = "passed" if applicable else "skipped"
        if applicable:
            check["detail"] = "Python validation passed."
    by_id["mesh_indices"]["detail"] = f"{stats['triangles']} triangles checked; {stats['degenerate_triangles']} zero-area."
    return _scene_report(True, normalized, checks, stats, warnings, began)


def _scene_report(valid: bool, scene: dict | None, checks: list[dict], stats: dict,
                  warnings: list[str], began: float) -> dict:
    return {
        "valid": valid, "scene": scene, "checks": checks, "stats": stats,
        "warnings": warnings, "duration_ms": round((time.perf_counter() - began) * 1000, 3),
    }


_PRESETS = {
    "wave": {
        "title": "Damped wave surface", "description": "A radial wave evaluated and meshed by Python.",
        "factory": lambda: {
            "schema": SCENE_SCHEMA, "title": "Damped wave surface",
            "description": "z = sin(r) exp(-0.08r²), evaluated on a 42 × 42 grid by Python.",
            "camera": {"position": [7, 6, 8], "target": [0, 0, 0]},
            "objects": [{
                "id": "wave", "type": "surface", "label": "z = sin(r) e^(-0.08r²)",
                "expression": "sin(sqrt(x*x+y*y))*exp(-0.08*(x*x+y*y))",
                "x": [-6, 6], "y": [-6, 6], "resolution": 42,
                "color": "#8fa8ff", "wireframe": True, "opacity": 0.92,
            }],
        },
    },
    "saddle": {
        "title": "Hyperbolic saddle", "description": "A saddle surface for exploring multivariable reasoning.",
        "factory": lambda: {
            "schema": SCENE_SCHEMA, "title": "Hyperbolic saddle",
            "description": "z = (x² − y²) / 8. Drag to inspect the opposing curvatures.",
            "camera": {"position": [7, 5, 7], "target": [0, 0, 0]},
            "objects": [{
                "id": "saddle", "type": "surface", "label": "z = (x² − y²) / 8",
                "expression": "(x*x-y*y)/8", "x": [-5, 5], "y": [-5, 5],
                "resolution": 36, "color": "#80d8c3", "wireframe": False,
            }],
        },
    },
    "reasoning": {
        "title": "Verified reasoning graph", "description": "A spatial map from observation to tested conclusion.",
        "factory": lambda: {
            "schema": SCENE_SCHEMA, "title": "Verified reasoning graph",
            "description": "A model-readable plan becomes useful only when its claims are tested.",
            "camera": {"position": [5, 4, 7], "target": [0, 0, 0]},
            "objects": [{
                "id": "reasoning", "type": "graph", "label": "Reasoning pipeline",
                "nodes": [
                    {"id": "observe", "label": "Observe", "position": [-2.8, -0.8, 0], "color": "#9db4ff"},
                    {"id": "hypothesis", "label": "Hypothesis", "position": [-0.9, 1.1, 0.5], "color": "#c0a7ff"},
                    {"id": "test", "label": "Python test", "position": [1.1, 1.1, -0.5], "color": "#e7b872"},
                    {"id": "verify", "label": "Verify", "position": [2.8, -0.8, 0], "color": "#7fd6a4"},
                    {"id": "revise", "label": "Revise", "position": [0, -1.8, 0.8], "color": "#ef8f8f"},
                ],
                "edges": [
                    {"source": "observe", "target": "hypothesis"},
                    {"source": "hypothesis", "target": "test"},
                    {"source": "test", "target": "verify", "label": "pass"},
                    {"source": "test", "target": "revise", "label": "fail", "color": "#ef8f8f"},
                    {"source": "revise", "target": "hypothesis"},
                ],
            }],
        },
    },
    "transformer": {
        "title": "Transformer compute graph", "description": "An interactive 3D map of the local model's reasoning path.",
        "factory": lambda: {
            "schema": SCENE_SCHEMA, "title": "Transformer compute graph",
            "description": "Tokens move through embeddings, grouped-query attention, SwiGLU, and the output head.",
            "camera": {"position": [6, 4, 8], "target": [0, 0, 0]},
            "objects": [{
                "id": "transformer", "type": "graph", "label": "Myst transformer",
                "nodes": [
                    {"id": "tokens", "label": "Tokens", "position": [-4, 0, 0], "color": "#9db4ff"},
                    {"id": "embed", "label": "Embed + RoPE", "position": [-2.4, 0, 0], "color": "#9db4ff"},
                    {"id": "attention", "label": "GQA", "position": [-0.7, 1.1, 0.4], "color": "#c0a7ff"},
                    {"id": "swiglu", "label": "SwiGLU", "position": [-0.7, -1.1, -0.4], "color": "#80d8c3"},
                    {"id": "norm", "label": "RMSNorm", "position": [1.2, 0, 0], "color": "#e7b872"},
                    {"id": "output", "label": "Next token", "position": [3.5, 0, 0], "color": "#7fd6a4"},
                ],
                "edges": [
                    {"source": "tokens", "target": "embed"}, {"source": "embed", "target": "attention"},
                    {"source": "embed", "target": "swiglu"}, {"source": "attention", "target": "norm"},
                    {"source": "swiglu", "target": "norm"}, {"source": "norm", "target": "output"},
                ],
            }],
        },
    },
    "orbit": {
        "title": "Orbital vector lab", "description": "Solids, a sampled orbit, and a velocity vector in one scene.",
        "factory": lambda: {
            "schema": SCENE_SCHEMA, "title": "Orbital vector lab",
            "description": "A local primitives scene with 128 Python-sampled orbit points.",
            "camera": {"position": [6, 5, 8], "target": [0, 0, 0]},
            "objects": [
                {"id": "star", "type": "sphere", "label": "Central mass", "radius": 0.65, "color": "#e7b872"},
                {"id": "orbit", "type": "line", "label": "Orbit", "points": [
                    [4 * math.cos(index * math.tau / 128), 0, 4 * math.sin(index * math.tau / 128)]
                    for index in range(129)
                ], "color": "#65718a"},
                {"id": "planet", "type": "sphere", "label": "Body", "position": [4, 0, 0], "radius": 0.28, "color": "#9db4ff"},
                {"id": "velocity", "type": "arrow", "label": "Velocity", "position": [4, 0, 0],
                 "direction": [0, 1.4, -0.4], "color": "#7fd6a4"},
            ],
        },
    },
}


def list_scene_presets() -> list[dict]:
    return [
        {"id": identifier, "title": preset["title"], "description": preset["description"]}
        for identifier, preset in _PRESETS.items()
    ]


def get_scene_preset(identifier: str) -> dict:
    if identifier not in _PRESETS:
        raise KeyError(f"Unknown scene preset: {identifier}")
    report = validate_scene(_PRESETS[identifier]["factory"]())
    if not report["valid"]:
        raise RuntimeError(f"Bundled scene {identifier!r} failed validation: {report['checks']}")
    return report


def scene_from_file(path: str | Path) -> dict:
    """Load and validate a local scene JSON file for CLI and desktop workflows."""

    return validate_scene(json.loads(Path(path).read_text(encoding="utf-8")))
