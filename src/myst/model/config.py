"""Architecture configuration. No pretrained weights are downloaded."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class MystConfig:
    vocab_size: int = 32768
    hidden_size: int = 2048
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    intermediate_size: int = 4608
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    end_token_id: int = 6

    def __post_init__(self) -> None:
        if not self.tie_word_embeddings:
            raise ValueError("This release requires tied input/output embeddings.")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads.")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Query heads must be divisible by KV heads.")
        if min(self.num_hidden_layers, self.num_key_value_heads, self.intermediate_size) <= 0:
            raise ValueError("Layer, head and intermediate counts must be positive.")
        if self.intermediate_size % 128:
            raise ValueError("intermediate_size must be a multiple of 128.")
        if not 0 <= min(self.pad_token_id, self.bos_token_id, self.eos_token_id, self.end_token_id) < self.vocab_size:
            raise ValueError("Special token IDs must be inside the vocabulary.")
        if self.max_position_embeddings < 2:
            raise ValueError("Context length must be at least two.")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        # The weight layout is Llama-compatible; the implementation below is original.
        # This permits standard PEFT/bitsandbytes/Unsloth loaders without remote code.
        payload = {
            **self.to_dict(), "model_type": "llama",
            "architectures": ["LlamaForCausalLM"], "torch_dtype": "bfloat16",
            "attention_bias": False, "mlp_bias": False, "hidden_act": "silu",
            "rope_scaling": None, "myst_version": "0.1.0",
        }
        (directory / "config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> MystConfig:
        raw = json.loads((Path(directory) / "config.json").read_text(encoding="utf-8"))
        if raw.get("model_type") not in (None, "llama", "myst"):
            raise ValueError("Not a Myst/Llama-compatible checkpoint.")
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})

    @classmethod
    def tiny(cls) -> MystConfig:
        """A real but intentionally tiny integration-test model, not a product model."""
        return cls(vocab_size=512, hidden_size=64, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2,
                   intermediate_size=128, max_position_embeddings=256)
