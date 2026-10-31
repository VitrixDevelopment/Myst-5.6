"""Safe tensor checkpoints and atomic provenance manifests."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from myst.tokenizer import MystTokenizer

from .config import MystConfig
from .transformer import MystForCausalLM


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_manifest(directory: str | Path) -> dict:
    path = Path(directory) / "myst.json"
    if not path.exists():
        return {"status": "unknown", "note": "External compatible checkpoint; training history unavailable."}
    return json.loads(path.read_text(encoding="utf-8"))


def save_checkpoint(directory: str | Path, model: MystForCausalLM, tokenizer: MystTokenizer,
                    metadata: dict | None = None) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("Tokenizer and model vocabulary sizes differ.")
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    fd, temporary = tempfile.mkstemp(dir=directory, suffix=".safetensors.tmp")
    os.close(fd)
    try:
        save_file(state, temporary, metadata={"format": "pt", "model": "myst"})
        os.replace(temporary, directory / "model.safetensors")
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    model.config.save(directory)
    tokenizer.save(directory)
    (directory / "generation_config.json").write_text(json.dumps({
        "bos_token_id": BOS_ID, "eos_token_id": [2, 6], "pad_token_id": 0,
        "do_sample": True, "temperature": 0.6, "top_p": 0.9,
    }, indent=2), encoding="utf-8")
    previous = read_manifest(directory)
    manifest = {"schema": 1, "model": "Myst", "status": "untrained",
                "parameter_count": model.parameter_count(), "updated_at": time.time(),
                "weight_file": "model.safetensors", "remote_code": False}
    if previous.get("status") != "unknown":
        manifest.update(previous)
    manifest.update(metadata or {})
    manifest["updated_at"] = time.time()
    write_json_atomic(directory / "myst.json", manifest)


BOS_ID = 1


def load_checkpoint(directory: str | Path, attn_backend: str = "sdpa",
                    dtype: torch.dtype = torch.float32, device: str = "cpu"):
    directory = Path(directory)
    config = MystConfig.load(directory)
    tokenizer = MystTokenizer.load(directory)
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match config.")
    weights = directory / "model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(f"No model.safetensors in {directory}. Initialize or train a checkpoint first.")
    model = MystForCausalLM(config, attn_backend)
    state = load_file(str(weights), device="cpu")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or set(result.missing_keys) - {"lm_head.weight"}:
        raise ValueError(f"Incompatible weights: {result}")
    model.to(device=device, dtype=dtype).eval()
    return model, tokenizer, read_manifest(directory)


def initialize_checkpoint(directory: str | Path, config: MystConfig, tokenizer: MystTokenizer,
                          seed: int = 3407) -> None:
    if (Path(directory) / "model.safetensors").exists():
        raise FileExistsError("Refusing to overwrite existing weights.")
    torch.manual_seed(seed)
    model = MystForCausalLM(config)
    save_checkpoint(directory, model, tokenizer, {
        "status": "untrained", "seed": seed, "trained_tokens": 0,
        "note": "Original random initialization. This is not a pretrained or instruction-tuned model.",
    })
