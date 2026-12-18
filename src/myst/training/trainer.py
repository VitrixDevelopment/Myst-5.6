"""Resumable, bounded training loop with heldout evaluation and manual promotion."""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from threading import Event

import torch

from myst.data.corpus import sha256_bytes
from myst.data.dataset import PackedDataset, SFTDataset
from myst.model.checkpoint import save_checkpoint, write_json_atomic

from .backends import load_training_model
from .config import TrainConfig


def _optimizer(model, config: TrainConfig, device: str):
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise RuntimeError("No trainable parameters.")
    if config.backend in ("qlora", "unsloth"):
        try:
            from bitsandbytes.optim import AdamW8bit
            return AdamW8bit(parameters, lr=config.learning_rate, betas=(0.9, 0.95), weight_decay=config.weight_decay)
        except ImportError:
            pass
    return torch.optim.AdamW(parameters, lr=config.learning_rate, betas=(0.9, 0.95),
                             weight_decay=config.weight_decay, fused=device.startswith("cuda"))


def _lr_lambda(step: int, config: TrainConfig) -> float:
    if step < config.warmup_steps:
        return (step + 1) / max(1, config.warmup_steps)
    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return config.min_learning_rate_ratio + (1 - config.min_learning_rate_ratio) * cosine


def _save(directory: Path, model, tokenizer, config: TrainConfig, state: dict | None, metadata: dict):
    if config.backend == "native":
        unwrap = getattr(model, "_orig_mod", model)
        save_checkpoint(directory, unwrap, tokenizer, metadata)
    else:
        directory.mkdir(parents=True, exist_ok=True)
        unwrap = getattr(model, "_orig_mod", model)
        unwrap.save_pretrained(str(directory), safe_serialization=True)
        tokenizer.save(directory)
        write_json_atomic(directory / "myst.json", {
            "schema": 1, "model": "Myst", "remote_code": False,
            "base_checkpoint": str(Path(config.base_checkpoint).resolve()),
            "backend": config.backend, **metadata,
        })
    if state is not None:
        temporary = directory / "training_state.pt.tmp"
        torch.save(state, temporary)
        os.replace(temporary, directory / "training_state.pt")


@torch.inference_mode()
def evaluate_loss(model, dataset, config: TrainConfig, device: str, dtype: torch.dtype) -> dict:
    was_training = model.training
    model.eval()
    total, tokens = 0.0, 0
    for index in range(config.max_eval_batches):
        batch = {k: v.to(device) for k, v in dataset.batch(index, config.micro_batch_size).items()}
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=device.startswith("cuda")):
            output = model(**batch)
        count = int(batch["labels"].ne(-100).sum().item())
        if not math.isfinite(output.loss.item()):
            raise RuntimeError("Evaluation diverged; refusing to promote this checkpoint.")
        total += output.loss.item() * count
        tokens += count
    if was_training:
        model.train()
    loss = total / max(tokens, 1)
    return {"loss": loss, "perplexity": math.exp(min(loss, 20)), "supervised_tokens": tokens,
            "batches": config.max_eval_batches, "micro_batch_size": config.micro_batch_size}


def train(config: TrainConfig, cancel_event: Event | None = None,
          pause_event: Event | None = None, callback=None) -> dict:
    cancel_event = cancel_event or Event()
    pause_event = pause_event or Event()
    emit = callback or (lambda event: print(event, flush=True))
    output = Path(config.output_dir)
    state_path = output / "training_state.pt"
    if config.resume:
        if not state_path.is_file():
            if (output / "model.safetensors").exists():
                raise ValueError("Resume found weights without optimizer state; refusing an incomplete resume.")
            raise ValueError(f"Resume requires an existing checkpoint at {state_path}; refusing to start over.")
        weight_name = "model.safetensors" if config.backend == "native" else "adapter_model.safetensors"
        weight_path = output / weight_name
        if not weight_path.is_file():
            raise ValueError(f"Resume checkpoint is incomplete: missing {weight_path}; refusing to start over.")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
        torch.set_float32_matmul_precision("high")
    model, tokenizer, device, dtype = load_training_model(config)
    stream_data = None
    if config.mode == "pretrain":
        if config.stream:
            from myst.data.streaming import FineWebEduStream
            stream_data = FineWebEduStream(tokenizer, config.sequence_length, config.stream, config.seed)
            dataset = stream_data.train
            evaluator = stream_data.evaluation(config.max_eval_batches)
        else:
            dataset = PackedDataset(config.train_files, config.sequence_length, config.seed, config.mixture_weights)
            evaluator = PackedDataset(config.eval_files, config.sequence_length, config.seed + 100000)
    else:
        dataset = SFTDataset(config.train_files, tokenizer, config.sequence_length, config.seed)
        evaluator = SFTDataset(config.eval_files, tokenizer, config.sequence_length, config.seed + 100000)
    model.train()
    optimizer = _optimizer(model, config, device)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: _lr_lambda(step, config))
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda") and dtype == torch.float16)
    start_step, tokens_processed = 0, 0
    # max_steps determines the cosine schedule and therefore must remain fixed.
    fingerprint = {k: v for k, v in config.to_dict().items() if k not in ("resume", "output_dir", "extra")}
    if config.resume:
        state = torch.load(state_path, map_location=device, weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Resume configuration differs from the saved run. Use the original data and hyperparameters.")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_step, tokens_processed = state["step"], state["tokens_processed"]
        if stream_data is not None:
            stream_state = state.get("stream_state")
            if not isinstance(stream_state, dict):
                raise ValueError("This checkpoint has no streaming dataset cursor; start a new streaming run.")
            dataset.load_state_dict(stream_state.get("train"))
            evaluator.load_state_dict(stream_state.get("eval"))
            expected_cursor = start_step * config.gradient_accumulation_steps * config.micro_batch_size
            if dataset.windows_yielded != expected_cursor:
                raise ValueError("Streaming checkpoint cursor does not match the saved global step.")
        torch.set_rng_state(state["rng"].cpu())
        if "python_rng" in state:
            random.setstate(state["python_rng"])
        if torch.cuda.is_available() and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    ready = {"event": "ready", "backend": config.backend, "device": device, "dtype": str(dtype),
             "parameters": sum(p.numel() for p in model.parameters()),
             "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
             "step": start_step, "max_steps": config.max_steps}
    if stream_data is not None:
        ready["stream"] = config.stream
    emit(ready)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    began = time.monotonic()
    best_loss = float("inf")
    best_path = output / "best_selection.json"
    if config.resume and best_path.exists():
        import json
        best_loss = json.loads(best_path.read_text()).get("loss", float("inf"))
    metrics = {}
    status = "completed"
    completed_steps = start_step
    dataset_hashes = {str(Path(p)): sha256_bytes(Path(p).read_bytes()) for p in config.eval_files}

    def streaming_metadata():
        if stream_data is None:
            return None
        metadata = stream_data.metadata()
        metadata["eval"] = evaluator.stats()
        return metadata

    for step in range(start_step, config.max_steps):
        optimizer.zero_grad(set_to_none=True)
        running_loss, batch_tokens = 0.0, 0
        for _ in range(config.gradient_accumulation_steps):
            if cancel_event.is_set():
                status = "cancelled"
                break
            while pause_event.is_set() and not cancel_event.is_set():
                emit({"event": "paused", "step": step})
                cancel_event.wait(0.5)
            if cancel_event.is_set():
                status = "cancelled"
                break
            microstep = step * config.gradient_accumulation_steps + _
            batch = {k: v.to(device, non_blocking=True) for k, v in dataset.batch(microstep, config.micro_batch_size).items()}
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=device.startswith("cuda")):
                output_model = model(**batch)
                loss = output_model.loss / config.gradient_accumulation_steps
            if not torch.isfinite(loss):
                raise RuntimeError("Training diverged (non-finite loss). Lower the learning rate and inspect the data.")
            scaler.scale(loss).backward()
            running_loss += loss.item()
            count = int(batch["labels"].ne(-100).sum().item())
            batch_tokens += count
            tokens_processed += int(batch["input_ids"].numel())
        if status == "cancelled":
            break
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], config.max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        completed = step + 1
        completed_steps = completed
        if completed % config.log_every == 0 or completed == config.max_steps:
            elapsed = max(1e-6, time.monotonic() - began)
            emit({"event": "progress", "step": completed, "max_steps": config.max_steps,
                  "loss": running_loss, "learning_rate": scheduler.get_last_lr()[0],
                  "tokens_processed": tokens_processed,
                  "supervised_tokens_per_second": batch_tokens * config.log_every / elapsed,
                  "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.startswith("cuda") else 0})
        should_save = completed % config.save_every == 0 or completed == config.max_steps
        should_eval = completed % config.eval_every == 0 or completed == config.max_steps
        if should_eval:
            metrics = evaluate_loss(model, evaluator, config, device, dtype)
            metrics.update({"step": completed, "dataset_sha256": dataset_hashes})
            if stream_data is not None:
                metrics.update({
                    "stream_subset": config.stream["subset"],
                    "stream_revision": config.stream["revision"],
                    "stream_eval_windows": evaluator.stats()["cached_batches"] * config.micro_batch_size,
                })
            emit({"event": "evaluation", **metrics})
        if should_save or should_eval:
            metadata = {"status": "candidate", "trained_tokens": tokens_processed,
                        "step": completed, "mode": config.mode, "backend": config.backend,
                        "evaluation": metrics, "evaluation_step": metrics.get("step"),
                        "note": "Heldout evaluation recorded; manual review required before promotion."}
            if stream_data is not None:
                metadata["stream"] = streaming_metadata()
        if should_save:
            state = {"step": completed, "tokens_processed": tokens_processed, "fingerprint": fingerprint,
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "scaler": scaler.state_dict(), "rng": torch.get_rng_state(),
                     "python_rng": random.getstate(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
            if stream_data is not None:
                state["stream_state"] = {"train": dataset.state_dict(), "eval": evaluator.state_dict()}
            _save(output, model, tokenizer, config, state, metadata)
            emit({"event": "checkpoint", "path": str(output), "step": completed})
        if should_eval and metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            _save(output / "best", model, tokenizer, config, None, metadata)
            write_json_atomic(output / "best_selection.json", {"step": completed, **metrics})
    if status == "cancelled":
        emit({"event": "cancelled", "step": completed_steps, "last_checkpoint": str(output if state_path.exists() else None)})
    result = {"status": status, "steps": completed_steps,
              "tokens_processed": tokens_processed, "evaluation": metrics,
              "checkpoint": str(output), "best_checkpoint": str(output / "best") if (output / "best").exists() else None}
    if stream_data is not None:
        result["stream"] = streaming_metadata()
    write_json_atomic(output / "result.json", result)
    emit({"event": "done", **result})
    del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
