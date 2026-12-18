"""Local, streaming inference with a preallocated KV cache and no code execution."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import torch

from myst.hardware import choose_device
from myst.model.checkpoint import load_checkpoint, read_manifest
from myst.tokenizer import MystTokenizer, render_chat


def _finite(value) -> bool:
    try:
        return math.isfinite(value)
    except TypeError:
        return False


def sample_next(logits: torch.Tensor, history: list[int], temperature: float, top_p: float,
                top_k: int, repetition_penalty: float,
                generator: torch.Generator | None = None) -> int:
    logits = logits.float().clone()
    if repetition_penalty != 1.0:
        previous = torch.tensor(sorted(set(history)), device=logits.device, dtype=torch.long)
        values = logits[previous]
        logits[previous] = torch.where(values < 0, values * repetition_penalty, values / repetition_penalty)
    if temperature <= 0:
        return int(logits.argmax().item())
    logits /= temperature
    if top_k > 0:
        k = min(top_k, logits.numel())
        threshold = torch.topk(logits, k).values[-1]
        logits[logits < threshold] = -torch.inf
    if 0 < top_p < 1:
        ordered, indices = torch.sort(logits, descending=True)
        probabilities = ordered.softmax(-1)
        cumulative = probabilities.cumsum(-1)
        remove = cumulative - probabilities > top_p
        ordered[remove] = -torch.inf
        logits = torch.empty_like(logits).scatter_(0, indices, ordered)
    probabilities = logits.softmax(-1)
    return int(torch.multinomial(probabilities, 1, generator=generator).item())


@dataclass(frozen=True)
class PreparedGeneration:
    messages: list[dict]
    prompt_ids: list[int]
    prompt_tokens: int
    dropped_messages: int


class ModelRuntime:
    def __init__(self):
        self.model = None
        self.unload()

    def unload(self):
        self.model = None
        self.tokenizer = None
        self.metadata = {}
        self.path = None
        self.device = "cpu"
        self.quantization = "none"
        self.attn_backend = "sdpa"
        self.parameters = 0
        self.adapter = None
        self.context = 0
        self.external = False
        self.compute_dtype = torch.float32
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load(self, path: str, device: str = "auto", quantization: str = "auto",
             attn_backend: str = "sdpa"):
        """Load into clean state; a failed load never exposes a partial model."""

        self.unload()
        try:
            return self._load(path, device, quantization, attn_backend)
        except Exception:
            self.unload()
            raise

    def _load(self, path: str, device: str = "auto", quantization: str = "auto",
              attn_backend: str = "sdpa"):
        directory = Path(path).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {directory}")
        self.device = choose_device(device)
        if quantization not in ("auto", "none", "int8", "4bit"):
            raise ValueError("Quantization must be auto, none, int8 or 4bit.")
        if quantization == "auto":
            quantization = "4bit" if self.device.startswith("cuda") else "int8"
        if quantization == "int8" and not self.device == "cpu":
            raise ValueError("Dynamic int8 inference is the CPU path; use 4bit on CUDA.")
        if quantization == "4bit" and not self.device.startswith("cuda"):
            raise ValueError("4-bit inference requires CUDA and bitsandbytes.")
        if attn_backend == "flash_attention_2" and quantization in ("int8",):
            raise ValueError("FlashAttention-2 cannot run with dynamic int8 linear layers.")
        dtype = torch.float32 if self.device == "cpu" else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        self.compute_dtype = dtype
        adapter_config = directory / "adapter_config.json"
        base = directory
        adapter = None
        if adapter_config.exists():
            adapter = json.loads(adapter_config.read_text())
            base = Path(adapter["base_model_name_or_path"])
            if not base.is_absolute():
                base = directory / base
            base = base.resolve()
        if quantization == "4bit":
            try:
                from transformers import AutoModelForCausalLM, BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError("Install the gpu extra for 4-bit inference.") from exc
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
            model = AutoModelForCausalLM.from_pretrained(
                str(base), quantization_config=quant, torch_dtype=dtype,
                device_map={"": torch.device(self.device).index or 0}, local_files_only=True,
                trust_remote_code=False, attn_implementation=attn_backend,
            )
            self.parameters = sum(p.numel() for p in model.parameters())
            self.tokenizer = MystTokenizer.load(base)
            self.metadata = read_manifest(base)
            self.context = model.config.max_position_embeddings
            self.external = True
        else:
            model, tokenizer, metadata = load_checkpoint(base, attn_backend, dtype, "cpu")
            self.parameters = model.parameter_count()
            self.tokenizer, self.metadata, self.context = tokenizer, metadata, model.config.max_position_embeddings
            self.external = False
        if adapter:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError("Install PEFT to load a LoRA adapter.") from exc
            model = PeftModel.from_pretrained(model, str(directory), is_trainable=False)
            if quantization != "4bit":
                model = model.merge_and_unload()
        if quantization == "int8":
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        if not self.external or quantization != "4bit":
            model.to(self.device)
        model.eval()
        self.model = model
        self.path = str(directory)
        self.adapter = str(directory) if adapter else None
        self.quantization = quantization
        self.attn_backend = attn_backend
        return self.info()

    def info(self) -> dict:
        loaded = self.model is not None
        status = self.metadata.get("status", "unknown") if loaded else "unloaded"
        warning = None
        if loaded and status == "untrained":
            warning = "Untrained weights: outputs are not meaningful assistant responses."
        elif loaded and status == "unknown":
            warning = "External checkpoint: no Myst training provenance."
        elif loaded and status == "candidate":
            warning = "Candidate checkpoint: review measured evaluation before deployment."
        return {"loaded": loaded, "path": self.path, "name": "Myst",
                "status": status, "parameters": self.parameters, "context": self.context,
                "device": self.device, "quantization": self.quantization,
                "attention": self.attn_backend, "adapter": self.adapter,
                "evaluation": self.metadata.get("evaluation"), "warning": warning}

    def checkpoint_state(self) -> dict | None:
        """Return the arguments needed to restore this runtime after a job."""

        if self.model is None or self.path is None:
            return None
        return {"path": self.path, "device": self.device, "quantization": self.quantization,
                "attn_backend": self.attn_backend}

    def prepare_messages(self, messages: list[dict], max_new_tokens: int = 512,
                         temperature: float = 0.6, top_p: float = 0.9, top_k: int = 50,
                         repetition_penalty: float = 1.1) -> PreparedGeneration:
        """Validate options and trim oldest history using measured token counts."""

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Load a Myst checkpoint before chatting.")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 1 <= max_new_tokens <= self.context:
            raise ValueError("Invalid token limit.")
        if not _finite(temperature) or not 0 <= temperature <= 2:
            raise ValueError("Temperature must be finite and between 0 and 2.")
        if not _finite(top_p) or not 0 < top_p <= 1:
            raise ValueError("top_p must be finite and in (0, 1].")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
            raise ValueError("top_k must be a nonnegative integer.")
        if not _finite(repetition_penalty) or not 1 <= repetition_penalty <= 2:
            raise ValueError("repetition_penalty must be finite and between 1 and 2.")
        fitted = [dict(message) for message in messages]
        dropped = 0
        while True:
            prompt = self.tokenizer.encode(render_chat(fitted))
            if len(prompt) + max_new_tokens <= self.context:
                return PreparedGeneration(fitted, prompt, len(prompt), dropped)
            has_system = bool(fitted) and fitted[0].get("role") == "system"
            delete_index = 1 if has_system else 0
            latest_user = max((index for index, message in enumerate(fitted)
                               if message.get("role") == "user"), default=-1)
            # Old conversation turns are disposable. The current user request
            # and its assistant/tool chain are not: deleting only part of that
            # chain would send an unlinked tool result to the next model step.
            if delete_index >= latest_user:
                raise ValueError(
                    f"Prompt ({len(prompt)} tokens) + output ({max_new_tokens}) exceeds context "
                    f"({self.context}). Shorten the latest message or lower the output limit."
                )
            del fitted[delete_index]
            dropped += 1

    @torch.inference_mode()
    def generate(self, messages: list[dict], max_new_tokens: int = 512, temperature: float = 0.6,
                 top_p: float = 0.9, top_k: int = 50, repetition_penalty: float = 1.1,
                 seed: int | None = None, cancel_event: Event | None = None):
        prepared = self.prepare_messages(messages, max_new_tokens, temperature, top_p, top_k, repetition_penalty)
        prompt = prepared.prompt_ids
        cancel_event = cancel_event or Event()
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device)
            generator.manual_seed(seed)
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        generated, previous_text = [], ""
        first_token_time = None

        def done(stopped: str) -> dict:
            if self.device.startswith("cuda"):
                torch.cuda.synchronize()
            elapsed = max(1e-9, time.perf_counter() - began)
            return {"event": "done", "text": previous_text, "finish_reason": stopped,
                    "prompt_tokens": prepared.prompt_tokens, "completion_tokens": len(generated),
                    "dropped_messages": prepared.dropped_messages,
                    "tokens_per_second": len(generated) / elapsed,
                    "time_to_first_token_ms": (first_token_time - began) * 1000 if first_token_time else None,
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if self.device.startswith("cuda") else 0}

        if cancel_event.is_set():
            yield done("cancelled")
            return
        ids = torch.tensor([prompt], dtype=torch.long, device=self.device)
        with torch.autocast(device_type="cuda", dtype=self.compute_dtype,
                            enabled=self.device.startswith("cuda") and quantized_cuda(self.model)):
            output = self.model(input_ids=ids, use_cache=True)
        cache = output.past_key_values
        history = prompt.copy()
        stopped = "length"
        for index in range(max_new_tokens):
            if cancel_event.is_set():
                stopped = "cancelled"
                break
            token = sample_next(output.logits[0, -1], history, temperature, top_p, top_k,
                                repetition_penalty, generator)
            if first_token_time is None:
                first_token_time = time.perf_counter()
            if token in (0, 2, 6):
                stopped = "stop_token"
                break
            generated.append(token)
            history.append(token)
            text = self.tokenizer.decode(generated)
            if text.startswith(previous_text):
                delta, replace = text[len(previous_text):], False
            else:
                delta, replace = text, True
            previous_text = text
            if delta:
                yield {"event": "token", "text": delta, "replace": replace}
            if index == max_new_tokens - 1:
                break
            ids = torch.tensor([[token]], dtype=torch.long, device=self.device)
            with torch.autocast(device_type="cuda", dtype=self.compute_dtype,
                                enabled=self.device.startswith("cuda") and quantized_cuda(self.model)):
                output = self.model(input_ids=ids, past_key_values=cache, use_cache=True)
        yield done(stopped)


def quantized_cuda(model) -> bool:
    return bool(getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False))
