"""Native, PEFT, bitsandbytes QLoRA and optional Unsloth loaders.

Only native CPU execution can be exercised in the development sandbox. CUDA
backends have explicit dependency checks and are covered by GPU-marked tests.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch

from myst.hardware import choose_device
from myst.model import MystConfig, MystForCausalLM
from myst.model.checkpoint import load_checkpoint
from myst.tokenizer import MystTokenizer

from .config import TrainConfig

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def require_package(name: str, extra: str):
    try:
        return __import__(name)
    except ImportError as exc:
        raise RuntimeError(f"{name} is required for this backend. Install the '{extra}' extra in a compatible environment.") from exc


def training_dtype(config: TrainConfig, device: str):
    if config.precision == "fp32":
        return torch.float32
    if device.startswith("cuda"):
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if config.precision == "bf16":
            raise RuntimeError("This GPU does not support bfloat16; use precision='auto' for float16.")
        return torch.float16
    if config.precision == "bf16":
        raise RuntimeError("Use fp32 or auto for CPU training.")
    return torch.float32


def _native(config: TrainConfig, device: str, dtype: torch.dtype):
    if config.stream and not config.base_checkpoint and not config.tokenizer_dir:
        from myst.data.streaming import ensure_stream_tokenizer
        source = ensure_stream_tokenizer(
            config.stream, Path(config.output_dir) / "tokenizer", resume=config.resume,
        )
    else:
        source = config.base_checkpoint or config.tokenizer_dir
    if not source:
        raise ValueError("Provide a tokenizer directory, base checkpoint, or stream tokenizer setup.")
    tokenizer = MystTokenizer.load(source)
    resume_weights = Path(config.output_dir) / "model.safetensors"
    weight_source = config.output_dir if config.resume and resume_weights.exists() else config.base_checkpoint
    if weight_source:
        model, _, _ = load_checkpoint(weight_source, config.attn_backend, torch.float32, "cpu")
        if model.config.vocab_size != tokenizer.vocab_size:
            raise ValueError("Base checkpoint and tokenizer vocabularies differ.")
    else:
        architecture = MystConfig.tiny() if config.preset == "tiny" else MystConfig()
        architecture = replace(architecture, vocab_size=tokenizer.vocab_size)
        torch.manual_seed(config.seed)
        model = MystForCausalLM(architecture, config.attn_backend)
    if config.backend == "lora":
        peft = require_package("peft", "gpu")
        model.to(device=device, dtype=dtype)
        adapter = Path(config.output_dir) / "adapter_config.json"
        if config.resume and adapter.exists():
            model = peft.PeftModel.from_pretrained(model, config.output_dir, is_trainable=True)
        else:
            settings = peft.LoraConfig(task_type="CAUSAL_LM", r=config.lora_rank,
                                       lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
                                       target_modules=TARGET_MODULES, bias="none")
            model = peft.get_peft_model(model, settings)
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()
    else:
        model.to(device)
    if config.gradient_checkpointing:
        if config.backend == "lora":
            model.enable_input_require_grads()
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        base.enable_gradient_checkpointing()
    return model, tokenizer


def _qlora(config: TrainConfig, device: str, dtype: torch.dtype):
    transformers = require_package("transformers", "gpu")
    peft = require_package("peft", "gpu")
    require_package("bitsandbytes", "gpu")
    quantization = transformers.BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        config.base_checkpoint, quantization_config=quantization, torch_dtype=dtype,
        device_map={"": torch.device(device).index or 0}, trust_remote_code=False,
        local_files_only=True, attn_implementation=config.attn_backend,
    )
    tokenizer = MystTokenizer.load(config.base_checkpoint)
    adapter = Path(config.output_dir) / "adapter_config.json"
    if config.resume and adapter.exists():
        model = peft.PeftModel.from_pretrained(model, config.output_dir, is_trainable=True)
        if config.gradient_checkpointing:
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model = peft.prepare_model_for_kbit_training(model, use_gradient_checkpointing=config.gradient_checkpointing)
        settings = peft.LoraConfig(task_type="CAUSAL_LM", r=config.lora_rank,
                                   lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
                                   target_modules=TARGET_MODULES, bias="none")
        model = peft.get_peft_model(model, settings)
    model.config.use_cache = False
    return model, tokenizer


def _unsloth(config: TrainConfig, device: str, dtype: torch.dtype):
    module = require_package("unsloth", "unsloth")
    loader = module.FastLanguageModel
    tokenizer = MystTokenizer.load(config.base_checkpoint)
    adapter = Path(config.output_dir) / "adapter_config.json"
    if config.resume and adapter.exists():
        model, _ = loader.from_pretrained(
            model_name=config.output_dir, max_seq_length=config.sequence_length,
            dtype=dtype, load_in_4bit=True, trust_remote_code=False, fix_tokenizer=False,
        )
        loader.for_training(model, use_gradient_checkpointing="unsloth" if config.gradient_checkpointing else False)
    else:
        model, _ = loader.from_pretrained(
            model_name=config.base_checkpoint, max_seq_length=config.sequence_length,
            dtype=dtype, load_in_4bit=True, trust_remote_code=False, fix_tokenizer=False,
        )
        model = loader.get_peft_model(
            model, r=config.lora_rank, lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout, target_modules=TARGET_MODULES, bias="none",
            use_gradient_checkpointing="unsloth" if config.gradient_checkpointing else False,
            random_state=config.seed, use_rslora=False,
        )
    model.config.use_cache = False
    return model, tokenizer


def load_training_model(config: TrainConfig):
    device = choose_device(config.device)
    if config.backend in ("qlora", "unsloth") and not device.startswith("cuda"):
        raise RuntimeError(f"{config.backend} requires NVIDIA CUDA; CPU fallback is not QLoRA.")
    dtype = training_dtype(config, device)
    if config.backend in ("native", "lora"):
        model, tokenizer = _native(config, device, dtype)
    elif config.backend == "qlora":
        model, tokenizer = _qlora(config, device, dtype)
    else:
        model, tokenizer = _unsloth(config, device, dtype)
    if config.compile:
        if config.backend == "unsloth":
            raise ValueError("Unsloth manages compilation; do not also set compile=True.")
        model = torch.compile(model)
    return model, tokenizer, device, dtype
