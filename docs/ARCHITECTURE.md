# Myst architecture

Myst is an original decoder-only transformer implementation. It does not download or rename pretrained weights. The tensor layout is intentionally compatible with `LlamaForCausalLM` so standard PEFT, bitsandbytes and Unsloth loaders can operate on local Myst checkpoints without `trust_remote_code`.

## Default configuration

| Component | Value |
|---|---:|
| Parameters, tied embeddings counted once | 998,344,704 |
| Layers | 24 |
| Hidden size | 2048 |
| Query heads | 16 |
| KV heads | 4 |
| Head dimension | 128 |
| SwiGLU intermediate size | 4608 |
| Vocabulary | 32,768 byte-level BPE |
| Context | 4096 tokens |
| RoPE theta | 500,000 |
| Normalization | Pre-RMSNorm, epsilon 1e-5 |
| Biases | None in attention/MLP projections |

Parameter count is verified with a meta-device model in `tests/test_model.py`.

## Efficiency choices

- Grouped-query attention reduces KV projection and cache size relative to MHA.
- Tied input/output embeddings avoid a second vocabulary matrix.
- Preallocated KV cache avoids repeated concatenation during decoding.
- PyTorch SDPA selects fused kernels when available; explicit FlashAttention-2 is opt-in.
- Gradient checkpointing, mixed precision, gradient accumulation and memory-mapped token packs support constrained training.
- CPU inference can use dynamic int8 linear layers; CUDA inference can use bitsandbytes NF4.

These are engineering choices, not measured speed or quality claims. Benchmark on the target device.

## Compatibility boundary

The native model is original code with a standard tensor layout. QLoRA and Unsloth paths load the exported local checkpoint through Hugging Face/PEFT/Unsloth. They are optional and hardware-dependent. A Llama-compatible layout does not make Myst a derivative of any particular pretrained Llama model; weights are initialized and trained from scratch.
