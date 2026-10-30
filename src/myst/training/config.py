from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal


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
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in ("pretrain", "sft"):
            raise ValueError("mode must be pretrain or sft.")
        if self.backend not in ("native", "lora", "qlora", "unsloth"):
            raise ValueError("Unknown training backend.")
        if self.mode == "pretrain" and self.backend != "native":
            raise ValueError("From-scratch pretraining uses the native backend; adapters require a base checkpoint.")
        if self.backend in ("lora", "qlora", "unsloth") and not self.base_checkpoint:
            raise ValueError("Adapter training requires base_checkpoint.")
        if min(self.sequence_length, self.max_steps, self.micro_batch_size,
               self.gradient_accumulation_steps, self.save_every, self.eval_every,
               self.log_every, self.max_eval_batches, self.lora_rank, self.lora_alpha) <= 0:
            raise ValueError("Step, batch, sequence, interval and LoRA sizes must be positive.")
        if self.sequence_length < 2 or self.learning_rate <= 0 or self.warmup_steps < 0:
            raise ValueError("Invalid sequence length, learning rate or warmup.")
        if not 0 <= self.min_learning_rate_ratio <= 1 or not 0 <= self.lora_dropout < 1:
            raise ValueError("Invalid learning-rate ratio or LoRA dropout.")
        if not self.train_files or not self.eval_files:
            raise ValueError("Explicit training and heldout evaluation files are required.")
        for path in [*self.train_files, *self.eval_files]:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        for path in [self.base_checkpoint, self.tokenizer_dir]:
            if path and not Path(path).is_dir():
                raise FileNotFoundError(path)
        if self.base_checkpoint and Path(self.output_dir).resolve() == Path(self.base_checkpoint).resolve():
            raise ValueError("Training output must not overwrite the base checkpoint.")
        if self.mixture_weights is not None and len(self.mixture_weights) != len(self.train_files):
            raise ValueError("One mixture weight is required per training file.")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path) -> TrainConfig:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
