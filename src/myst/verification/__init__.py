"""Local reasoning, Python verification, and validated 3D scene tools."""

from .engine import (
    VerificationEngine,
    build_verification_prompt,
    classify_request,
    strip_workbench_blocks,
)
from .scene import get_scene_preset, list_scene_presets, validate_scene

__all__ = [
    "VerificationEngine",
    "build_verification_prompt",
    "classify_request",
    "get_scene_preset",
    "list_scene_presets",
    "strip_workbench_blocks",
    "validate_scene",
]
