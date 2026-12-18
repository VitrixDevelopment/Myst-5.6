"""Original decoder-only transformer with a Llama-compatible tensor layout.

GQA reduces KV traffic; SwiGLU, pre-RMSNorm and RoPE are implemented explicitly.
The default SDPA path lets PyTorch select a fused kernel. Explicit FlashAttention-2
is opt-in and fails loudly if its platform requirements are not met.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .config import MystConfig


@dataclass
class CausalLMOutput:
    loss: torch.Tensor | None
    logits: torch.Tensor
    past_key_values: StaticKVCache | None = None


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)).to(dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor):
        angles = positions[:, :, None].float() * self.inv_freq[None, None, :]
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos().to(x.dtype), angles.sin().to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def apply_rope(q, k, cos, sin):
    cos, sin = cos[:, None], sin[:, None]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class StaticKVCache:
    """Preallocated, single-sequence-batch cache; no quadratic concatenation."""

    def __init__(self, layers: int, capacity: int):
        self.layers = layers
        self.capacity = capacity
        self.length = 0
        self.keys: list[torch.Tensor | None] = [None] * layers
        self.values: list[torch.Tensor | None] = [None] * layers

    def update(self, layer: int, key: torch.Tensor, value: torch.Tensor):
        count = key.shape[2]
        if self.length + count > self.capacity:
            raise ValueError("Generation exceeded the model context window.")
        if self.keys[layer] is None:
            shape = (key.shape[0], key.shape[1], self.capacity, key.shape[3])
            self.keys[layer] = torch.empty(shape, dtype=key.dtype, device=key.device)
            self.values[layer] = torch.empty(shape, dtype=value.dtype, device=value.device)
        self.keys[layer][:, :, self.length:self.length + count].copy_(key)
        self.values[layer][:, :, self.length:self.length + count].copy_(value)
        end = self.length + count
        if layer == self.layers - 1:
            self.length = end
        return self.keys[layer][:, :, :end], self.values[layer][:, :, :end]


class Attention(nn.Module):
    def __init__(self, config: MystConfig, layer: int, backend: str):
        super().__init__()
        self.layer = layer
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.dim = config.head_dim
        self.backend = backend
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.kv_heads * self.dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.kv_heads * self.dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.dim, config.hidden_size, bias=False)
        if backend == "flash_attention_2":
            if not torch.cuda.is_available() or self.dim > 256:
                raise RuntimeError("FlashAttention-2 requires a supported CUDA GPU and head_dim <= 256.")
            try:
                from flash_attn import flash_attn_func  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("Install the optional flash extra; not silently falling back.") from exc

    def forward(self, x, cos, sin, mask, cache: StaticKVCache | None):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.dim)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.dim)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.dim).transpose(1, 2)
        q, k = apply_rope(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
        past = cache.length if cache is not None else 0
        if past and t > 1:
            raise ValueError("Cached prefill must be followed by one-token decode steps.")
        if cache is not None:
            k, v = cache.update(self.layer, k, v)
        if self.backend == "flash_attention_2":
            if q.dtype not in (torch.float16, torch.bfloat16):
                raise RuntimeError("FlashAttention-2 requires float16 or bfloat16.")
            if mask is not None:
                if cache is not None:
                    raise ValueError("Padded FlashAttention-2 cached batches are not supported.")
                from flash_attn import flash_attn_varlen_func
                from flash_attn.bert_padding import pad_input, unpad_input
                lengths = mask.sum(dim=1).to(torch.int32)
                cu = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
                maximum = int(lengths.max().item())
                qf, indices, *_ = unpad_input(q.transpose(1, 2), mask)
                kf, *_ = unpad_input(k.transpose(1, 2), mask)
                vf, *_ = unpad_input(v.transpose(1, 2), mask)
                out = flash_attn_varlen_func(qf, kf, vf, cu, cu, maximum, maximum, causal=True)
                out = pad_input(out, indices, b, t)
            else:
                from flash_attn import flash_attn_func
                out = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True)
            out = out.reshape(b, t, -1)
        else:
            causal = t > 1
            sdpa_mask = None
            if mask is not None:
                allowed = mask[:, None, None, :].bool()
                if t > 1:
                    positions = torch.arange(t, device=x.device)[:, None]
                    keys = torch.arange(k.shape[2], device=x.device)[None, :]
                    allowed = allowed & (keys <= positions + past)
                sdpa_mask = allowed
                causal = False
            # Native GQA is fastest on CUDA. Explicit masks can select the CPU/math
            # backend, which needs repeated KV heads for full backend parity.
            native_gqa = self.heads != self.kv_heads and x.is_cuda and sdpa_mask is None
            if self.heads != self.kv_heads and not native_gqa:
                repeats = self.heads // self.kv_heads
                k = k.repeat_interleave(repeats, dim=1)
                v = v.repeat_interleave(repeats, dim=1)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=sdpa_mask, is_causal=causal,
                enable_gqa=native_gqa,
            ).transpose(1, 2).reshape(b, t, -1)
        return self.o_proj(out)


class MLP(nn.Module):
    def __init__(self, config: MystConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, config: MystConfig, layer: int, backend: str):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = Attention(config, layer, backend)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config)

    def forward(self, x, cos, sin, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class MystModel(nn.Module):
    def __init__(self, config: MystConfig, backend: str):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(Block(config, i, backend) for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config.head_dim, config.rope_theta)
        self.gradient_checkpointing = False

    def forward(self, input_ids, attention_mask=None, position_ids=None, cache=None):
        x = self.embed_tokens(input_ids)
        past = cache.length if cache is not None else 0
        width = input_ids.shape[1]
        if cache is not None and attention_mask is not None:
            # Accept either a current-token mask or a full past+current mask. Cached
            # batches are deliberately unpadded; once validated, positions come only
            # from the cache offset (adding past to a full cumsum would double it).
            if attention_mask.shape[1] == width and past:
                attention_mask = torch.cat((attention_mask.new_ones((attention_mask.shape[0], past)), attention_mask), dim=1)
            if attention_mask.shape[1] != past + width:
                raise ValueError("Cached attention mask must cover current tokens or past plus current tokens.")
            if not bool(attention_mask.all().item()):
                raise ValueError("Cached inference supports unpadded batches; use attention_mask=None for single-sequence chat.")
            attention_mask = None
        if position_ids is None:
            if attention_mask is not None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
            else:
                position_ids = torch.arange(past, past + width, device=x.device)
                position_ids = position_ids.unsqueeze(0).expand(input_ids.shape[0], -1)
        if int(position_ids.max().item()) >= self.config.max_position_embeddings:
            raise ValueError("Position exceeds configured RoPE context.")
        cos, sin = self.rotary_emb(x, position_ids)
        for block in self.layers:
            if self.gradient_checkpointing and self.training and cache is None:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, cos, sin, attention_mask, None, use_reentrant=False,
                )
            else:
                x = block(x, cos, sin, attention_mask, cache)
        return self.norm(x)


class MystForCausalLM(nn.Module):
    def __init__(self, config: MystConfig, attn_backend: str = "sdpa"):
        super().__init__()
        if attn_backend not in ("sdpa", "flash_attention_2"):
            raise ValueError("Attention backend must be sdpa or flash_attention_2.")
        self.config = config
        self.model = MystModel(config, attn_backend)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight
        self.gradient_checkpointing = False
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True
        self.model.gradient_checkpointing = True

    def forward(self, input_ids, attention_mask=None, labels=None, position_ids=None,
                past_key_values=None, use_cache=False):
        if use_cache and self.gradient_checkpointing:
            raise ValueError("Disable gradient checkpointing during cached inference.")
        if use_cache and past_key_values is None:
            past_key_values = StaticKVCache(self.config.num_hidden_layers, self.config.max_position_embeddings)
        cache = past_key_values if use_cache else None
        x = self.model(input_ids, attention_mask, position_ids, cache)
        loss = None
        # During training only the fused/standard CE loss is needed. Avoid materializing
        # logits during incremental decoding beyond the last position.
        logits = self.lm_head(x if labels is not None or not use_cache else x[:, -1:])
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].float().flatten(0, 1),
                                   labels[:, 1:].flatten(), ignore_index=-100)
        return CausalLMOutput(loss=loss, logits=logits, past_key_values=cache)

    def parameter_count(self) -> int:
        # Tied tensors occur twice in named_parameters only once in this iterator.
        return sum(p.numel() for p in self.parameters())
