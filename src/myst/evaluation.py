"""Measured evaluation only. No leaderboard numbers are bundled or invented."""

from __future__ import annotations

import re
import time
from pathlib import Path

import torch

from myst.data.corpus import read_jsonl, record_text, sha256_bytes
from myst.inference import ModelRuntime
from myst.model.checkpoint import write_json_atomic


def extract_number(text: str) -> str | None:
    marked = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if marked:
        return marked[-1].replace(",", "")
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return numbers[-1].replace(",", "") if numbers else None


@torch.inference_mode()
def evaluate(runtime: ModelRuntime, dataset: str | Path, task: str = "gsm8k",
             limit: int = 100, max_new_tokens: int = 512) -> dict:
    if runtime.model is None:
        raise RuntimeError("Load a checkpoint first.")
    if task not in ("gsm8k", "exact", "loss"):
        raise ValueError("Supported tasks: gsm8k, exact, loss.")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("Evaluation limit must be a positive integer.")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer.")
    rows = list(read_jsonl(dataset))[:limit]
    if not rows:
        raise ValueError("Evaluation dataset is empty.")
    correct, scored, losses, predictions = 0, 0, [], []
    began = time.monotonic()
    for index, row in enumerate(rows):
        if task == "loss":
            ids = runtime.tokenizer.encode(record_text(row))[:runtime.context]
            if len(ids) < 2:
                continue
            tokens = torch.tensor([ids], device=runtime.device)
            output = runtime.model(input_ids=tokens, labels=tokens)
            losses.append(output.loss.item())
            scored += 1
            continue
        prompt = row.get("prompt") or row.get("question")
        answer = str(row.get("answer", ""))
        if not prompt:
            raise ValueError("Evaluation rows need prompt and answer fields.")
        messages = [{"role": "user", "content": prompt}]
        text = ""
        for event in runtime.generate(messages, max_new_tokens=max_new_tokens, temperature=0.0):
            if event["event"] == "done":
                text = event["text"]
        if task == "gsm8k":
            expected = extract_number(answer)
            got = extract_number(text)
            hit = expected is not None and got is not None and float(expected) == float(got)
        else:
            hit = text.strip() == answer.strip()
        correct += int(hit)
        scored += 1
        predictions.append({"index": index, "correct": hit, "prediction": text})
    result = {
        "task": task, "checkpoint": runtime.path, "model_status": runtime.metadata.get("status"),
        "dataset": str(Path(dataset).resolve()), "dataset_sha256": sha256_bytes(Path(dataset).read_bytes()),
        "scored": scored, "correct": correct if task != "loss" else None,
        "accuracy": correct / scored if task != "loss" and scored else None,
        "loss": sum(losses) / len(losses) if losses else None,
        "elapsed_seconds": time.monotonic() - began, "max_new_tokens": max_new_tokens,
        "temperature": 0.0, "generated_at": time.time(), "predictions": predictions,
        "note": "Local measurement, not a comparable leaderboard submission. Audit contamination and task protocol.",
    }
    return result


def evaluate_to_file(runtime: ModelRuntime, dataset: str | Path, output: str | Path, **kwargs) -> dict:
    result = evaluate(runtime, dataset, **kwargs)
    output = Path(output)
    write_json_atomic(output, result)
    return result
