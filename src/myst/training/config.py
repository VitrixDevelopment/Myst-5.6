from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

DEFAULT_STREAM_REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
_STREAM_DEFAULTS = {
    "provider": "fineweb-edu",
    "subset": "sample-10BT",
    "revision": DEFAULT_STREAM_REVISION,
    "eval_fraction": 0.05,
    "max_document_tokens": 8192,
    # Fail closed by default: an omitted limit must not turn a small experiment
    # into an effectively unbounded web-corpus read.
    "max_records": 20_000,
    "tokenizer_records": 2000,
    "vocab_size": 32768,
}


def normalize_stream_config(value: dict) -> dict:
    """Validate and normalize the explicit, bounded FineWeb-Edu stream recipe."""

    if not isinstance(value, dict):
        raise ValueError("stream must be an object.")
    unknown = set(value) - set(_STREAM_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown stream fields: {', '.join(sorted(unknown))}.")
    config = {**_STREAM_DEFAULTS, **value}
    if config["provider"] != "fineweb-edu":
        raise ValueError("Only the fineweb-edu streaming provider is supported.")
    if not isinstance(config["subset"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", config["subset"]):
        raise ValueError("stream.subset must be a valid FineWeb-Edu configuration name.")
    if not isinstance(config["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", config["revision"]):
        raise ValueError("stream.revision must be a full lowercase 40-character commit SHA.")

    fraction = config["eval_fraction"]
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise ValueError("stream.eval_fraction must be numeric.")
    try:
        fraction = float(fraction)
    except OverflowError as exc:
        raise ValueError("stream.eval_fraction must be finite.") from exc
    if not math.isfinite(fraction) or not 0.001 <= fraction < 0.5:
        raise ValueError("stream.eval_fraction must be in [0.001, 0.5).")
    config["eval_fraction"] = fraction

    integer_limits = {
        "max_document_tokens": (16, 65536),
        "tokenizer_records": (1, 1_000_000),
        "vocab_size": (8, 1_000_000),
    }
    for name, (minimum, maximum) in integer_limits.items():
        number = config[name]
        if isinstance(number, bool) or not isinstance(number, int) or not minimum <= number <= maximum:
            raise ValueError(f"stream.{name} must be an integer in [{minimum}, {maximum}].")
    max_records = config["max_records"]
    if isinstance(max_records, bool) or not isinstance(max_records, int) or not 1 <= max_records <= 100_000_000:
        raise ValueError("stream.max_records must be a positive integer up to 100000000.")
    if config["tokenizer_records"] > max_records:
        raise ValueError("stream.tokenizer_records cannot exceed stream.max_records.")
    return config


@dataclass
class TrainConfig:
    train_files: list[str]
    eval_files: list[str]
    output_dir: str = "runs/myst"
    mode: Literal["pretrain", "sft"] = "pretrain"
    backend: Literal["native", "lora", "qlora", "unsloth"] = "native"
    base_checkpoint: str | None = None
    tokenizer_dir: str | None = None
    preset: Literal["1b", "tiny"] = "1b"
    sequence_length: int = 2048
    max_steps: int = 1000
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    learning_rate: float = 3e-4
    min_learning_rate_ratio: float = 0.1
    warmup_steps: int = 100
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    seed: int = 3407
    save_every: int = 100
    eval_every: int = 100
    log_every: int = 10
    max_eval_batches: int = 8
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    attn_backend: Literal["sdpa", "flash_attention_2"] = "sdpa"
    gradient_checkpointing: bool = True
    compile: bool = False
    device: str = "auto"
    precision: Literal["auto", "bf16", "fp32"] = "auto"
    resume: bool = False
    mixture_weights: list[float] | None = None
    stream: dict | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.stream = normalize_stream_config(self.stream) if self.stream is not None else None
        if self.stream is not None and (self.mode != "pretrain" or self.backend != "native"):
            raise ValueError("Streaming FineWeb-Edu currently supports native pretraining only.")
        if self.stream is not None and self.mixture_weights is not None:
            raise ValueError("mixture_weights cannot be combined with a streaming dataset.")
        if self.mode not in ("pretrain", "sft"):
            raise ValueError("mode must be pretrain or sft.")
        if self.backend not in ("native", "lora", "qlora", "unsloth"):
            raise ValueError("Unknown training backend.")
        if self.preset not in ("1b", "tiny") or self.precision not in ("auto", "bf16", "fp32"):
            raise ValueError("Unknown model preset or precision.")
        if self.attn_backend not in ("sdpa", "flash_attention_2"):
            raise ValueError("Unknown attention backend.")
        if self.mode == "pretrain" and self.backend != "native":
            raise ValueError("From-scratch pretraining uses the native backend; adapters require a base checkpoint.")
        if self.backend in ("lora", "qlora", "unsloth") and not self.base_checkpoint:
            raise ValueError("Adapter training requires base_checkpoint.")
        if self.backend in ("native", "lora") and not (self.base_checkpoint or self.tokenizer_dir or self.stream):
            raise ValueError("Native training requires a tokenizer directory, base checkpoint, or stream tokenizer setup.")

        integer_fields = (
            "sequence_length", "max_steps", "micro_batch_size", "gradient_accumulation_steps",
            "warmup_steps", "seed", "save_every", "eval_every", "log_every",
            "max_eval_batches", "lora_rank", "lora_alpha",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer, not a boolean or float.")
        for name in integer_fields:
            if name not in ("warmup_steps", "seed") and getattr(self, name) <= 0:
                raise ValueError("Step, batch, sequence, interval and LoRA sizes must be positive.")
        if self.sequence_length < 2 or self.warmup_steps < 0 or not 0 <= self.seed <= 2**63 - 1:
            raise ValueError("Invalid sequence length, warmup, or seed.")

        def finite(name, value):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, not a boolean.")
            try:
                valid = math.isfinite(value)
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError(f"{name} must be finite.")

        for name in ("learning_rate", "min_learning_rate_ratio", "weight_decay", "max_grad_norm", "lora_dropout"):
            finite(name, getattr(self, name))
        if self.learning_rate <= 0 or self.max_grad_norm <= 0 or self.weight_decay < 0:
            raise ValueError("Learning rate and gradient norm must be positive; weight decay must be nonnegative.")
        if not 0 <= self.min_learning_rate_ratio <= 1 or not 0 <= self.lora_dropout < 1:
            raise ValueError("Invalid learning-rate ratio or LoRA dropout.")
        for name in ("gradient_checkpointing", "compile", "resume"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be boolean.")
        if not isinstance(self.device, str) or not self.device:
            raise ValueError("Device must be auto, cpu or cuda[:index].")
        if self.device not in ("auto", "cpu") and not self.device.startswith("cuda"):
            raise ValueError("Device must be auto, cpu or cuda[:index].")
        if self.device.startswith("cuda"):
            suffix = self.device[4:]
            if suffix and (not suffix.startswith(":") or not suffix[1:].isdigit()):
                raise ValueError("Device must be auto, cpu or cuda[:index].")
        if not isinstance(self.extra, dict):
            raise ValueError("extra must be an object.")

        if not isinstance(self.train_files, list) or not isinstance(self.eval_files, list):
            raise ValueError("train_files and eval_files must be lists.")
        if self.stream is None and (not self.train_files or not self.eval_files):
            raise ValueError("Explicit training and heldout evaluation files are required without a stream.")
        if self.stream is not None and (self.train_files or self.eval_files):
            raise ValueError("Streaming recipes must leave train_files and eval_files empty.")
        if any(not isinstance(path, (str, Path)) or not str(path).strip() for path in [*self.train_files, *self.eval_files]):
            raise ValueError("Dataset paths must be nonempty strings.")
        if not isinstance(self.output_dir, (str, Path)) or not str(self.output_dir).strip():
            raise ValueError("output_dir must be nonempty.")
        for path in [*self.train_files, *self.eval_files]:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        for path in [self.base_checkpoint, self.tokenizer_dir]:
            if path and not Path(path).is_dir():
                raise FileNotFoundError(path)
        if self.base_checkpoint and Path(self.output_dir).resolve() == Path(self.base_checkpoint).resolve():
            raise ValueError("Training output must not overwrite the base checkpoint.")
        if self.mixture_weights is not None:
            if not isinstance(self.mixture_weights, list) or len(self.mixture_weights) != len(self.train_files):
                raise ValueError("One mixture weight is required per training file.")
            for index, weight in enumerate(self.mixture_weights):
                finite(f"mixture_weights[{index}]", weight)
            if any(weight < 0 for weight in self.mixture_weights):
                raise ValueError("Mixture weights must be finite and nonnegative.")
            total = sum(self.mixture_weights)
            finite("mixture_weights sum", total)
            if total <= 0:
                raise ValueError("Mixture weights must have a positive sum.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path) -> TrainConfig:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
