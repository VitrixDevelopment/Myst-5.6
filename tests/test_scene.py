import copy
import json

import pytest

from myst.verification.scene import (
    SCENE_SCHEMA,
    evaluate_expression,
    get_scene_preset,
    list_scene_presets,
    validate_scene,
)


def minimal_scene():
    return {
        "schema": SCENE_SCHEMA,
        "title": "Test scene",
        "objects": [{"id": "mesh", "type": "mesh", "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0]], "indices": [0, 1, 2]}],
    }


def test_all_bundled_presets_pass_python_validation():
    presets = list_scene_presets()
    assert len(presets) >= 5
    for preset in presets:
        report = get_scene_preset(preset["id"])
        assert report["valid"], report["checks"]
        assert report["scene"]["schema"] == SCENE_SCHEMA
        assert any(check["status"] == "passed" for check in report["checks"])


def test_wave_surface_is_evaluated_into_bounded_mesh():
    report = get_scene_preset("wave")
    mesh = report["scene"]["objects"][0]
    assert mesh["type"] == "mesh"
    assert mesh["metadata"]["kind"] == "surface"
    assert len(mesh["positions"]) == 43**2
    assert len(mesh["indices"]) == 42 * 42 * 6
    assert report["stats"]["triangles"] == 3528
    assert report["stats"]["degenerate_triangles"] == 0


def test_safe_expression_supports_math_but_not_python_execution():
    assert evaluate_expression("sin(x)+sqrt(y)", {"x": 0, "y": 4}) == 2
    assert evaluate_expression("max(2, 3, 4)") == 4
    for expression in ("__import__('os')", "x.__class__", "open('x')", "2**65", "unknown(x)", "(-1)**0.5"):
        with pytest.raises(ValueError):
            evaluate_expression(expression, {"x": 1})
    with pytest.raises(ValueError, match="real numbers"):
        evaluate_expression("x", {"x": object()})
    with pytest.raises(ValueError, match="finite"):
        evaluate_expression("x", {"x": float("nan")})


def test_mesh_index_out_of_range_is_rejected():
    scene = minimal_scene()
    scene["objects"][0]["indices"] = [0, 1, 9]
    report = validate_scene(scene)
    assert not report["valid"]
    assert any(check["id"] == "mesh_indices" and check["status"] == "failed" for check in report["checks"])


def test_nonfinite_geometry_is_rejected():
    scene = minimal_scene()
    scene["objects"][0]["positions"][0][0] = float("nan")
    report = validate_scene(scene)
    assert not report["valid"]
    assert any(check["id"] == "finite_geometry" and check["status"] == "failed" for check in report["checks"])


def test_graph_references_and_duplicate_nodes_are_checked():
    scene = get_scene_preset("reasoning")["scene"]
    raw = copy.deepcopy(scene)
    raw["objects"][0]["edges"][0]["target"] = "missing"
    report = validate_scene(raw)
    assert not report["valid"]
    assert any(check["id"] == "graph_references" and check["status"] == "failed" for check in report["checks"])


def test_surface_error_identifies_safe_evaluation_failure():
    scene = minimal_scene()
    scene["objects"] = [{"id": "bad", "type": "surface", "expression": "sqrt(x-y)", "x": [0, 1], "y": [2, 3]}]
    report = validate_scene(scene)
    assert not report["valid"]
    assert any(check["id"] == "surface_evaluation" and check["status"] == "failed" for check in report["checks"])


def test_validation_does_not_mutate_caller_and_rejects_unknown_fields():
    scene = minimal_scene()
    original = copy.deepcopy(scene)
    assert validate_scene(scene)["valid"]
    assert scene == original
    scene["objects"][0]["javascript"] = "alert(1)"
    assert not validate_scene(scene)["valid"]


def test_scene_json_is_serializable_without_nan():
    report = get_scene_preset("orbit")
    encoded = json.dumps(report, allow_nan=False)
    assert json.loads(encoded)["valid"] is True
