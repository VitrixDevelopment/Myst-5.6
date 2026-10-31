# Acceleration and low-end devices

## Backend matrix

| Path | Hardware | Purpose | Status in this sandbox |
|---|---|---|---|
| Native SDPA | CPU or CUDA | Pretraining and inference | CPU tested |
| Dynamic int8 | CPU | Lower-memory inference | Tested on tiny model |
| FlashAttention-2 | Supported NVIDIA GPU | Faster attention | Implemented, not GPU-tested here |
| QLoRA NF4 + PEFT | NVIDIA GPU | Memory-efficient SFT | Implemented, not GPU-tested here |
| Unsloth | NVIDIA GPU | Optimized LoRA/QLoRA SFT | Implemented, not GPU-tested here |
| bitsandbytes NF4 inference | NVIDIA GPU | Lower-memory 1B inference | Implemented, not GPU-tested here |

## FlashAttention-2

Install a CUDA-enabled PyTorch build first, then install `flash-attn` in a compatible environment. Select `attn_backend: "flash_attention_2"` in a recipe or the model loader. Myst fails loudly if CUDA/package requirements are missing; it does not pretend FlashAttention is active.

FlashAttention-2 generally expects float16/bfloat16 and supported NVIDIA architectures. The native path supports padded variable-length training batches through `flash_attn_varlen_func`.

## QLoRA

Install the `gpu` extra. The QLoRA backend loads the local base checkpoint in NF4 with double quantization, freezes it, and trains LoRA adapters on attention and MLP projections. It is not from-scratch pretraining; it adapts an already initialized/pretrained Myst base.

## Unsloth

Use a separate environment because Unsloth pins its own ML stack. Install Unsloth, then use `config/sft_unsloth.example.json`. Myst exports a Llama-compatible local checkpoint so Unsloth can load it without remote code. Do not enable `compile` together with Unsloth; Unsloth manages its own optimizations.

## Low-end guidance

- A 1B model is not tiny. Quantization reduces weight memory, not all activation/KV memory.
- Prefer int8 CPU or NF4 CUDA inference on constrained devices.
- Reduce context and max new tokens before reducing model quality.
- Full 1B pretraining is a workstation/server job; low-end devices should consume trained checkpoints.
- Measure tokens/s, time-to-first-token and peak memory on the actual device. The UI reports measured generation metrics; it does not invent them.
