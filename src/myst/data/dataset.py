"""Memory-mapped pretraining packs and assistant-only SFT supervision."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from myst.data.corpus import read_jsonl, record_text
from myst.model.checkpoint import write_json_atomic
from myst.tokenizer import MystTokenizer, render_chat


def tokenize_pack(source: str | Path, destination: str | Path, tokenizer: MystTokenizer,
                  sequence_length: int = 2048) -> dict:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as handle:
        for record in read_jsonl(source):
            ids = tokenizer.encode(record_text(record)) + [2]
            if max(ids, default=0) >= tokenizer.vocab_size:
                raise ValueError("Token outside tokenizer vocabulary.")
            np.asarray(ids, dtype="<u4").tofile(handle)
            count += len(ids)
    if count <= sequence_length:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Pack needs more than {sequence_length} tokens.")
    temporary.replace(destination)
    import hashlib
    manifest = {"file": destination.name, "tokens": count, "dtype": "uint32-le",
                "sequence_length": sequence_length,
                "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest(),
                "tokenizer_sha256": tokenizer.sha256()}
    write_json_atomic(destination.with_suffix(".json"), manifest)
    return manifest


class PackedDataset:
    """Deterministic random windows, including across document boundaries.

    Documents are EOS-separated. This is pretraining packing, not document-isolated
    attention. The index is derived from the global microbatch, enabling exact resume.
    """

    def __init__(self, paths: list[str | Path], sequence_length: int, seed: int = 3407,
                 weights: list[float] | None = None):
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length <= 0:
            raise ValueError("sequence_length must be a positive integer.")
        self.sequence_length = sequence_length
        self.seed = seed
        self.arrays = [np.memmap(p, dtype="<u4", mode="r") for p in paths]
        if not self.arrays or any(len(a) <= sequence_length for a in self.arrays):
            raise ValueError("Every token pack must contain more than sequence_length tokens.")
        if weights is None:
            weights = [len(a) / sum(map(len, self.arrays)) for a in self.arrays]
        if len(weights) != len(paths):
            raise ValueError("Mixture weights must match the input files.")
        try:
            normalized = np.asarray(weights, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Mixture weights must be numeric.") from exc
        total = float(normalized.sum())
        if not np.isfinite(normalized).all() or not np.isfinite(total) or (normalized < 0).any() or total <= 0:
            raise ValueError("Mixture weights must be finite, nonnegative, and have a positive sum.")
        self.weights = normalized / total

    def batch(self, microstep: int, batch_size: int) -> dict[str, torch.Tensor]:
        rows = []
        for row in range(batch_size):
            index = microstep * batch_size + row
            rng = np.random.default_rng(self.seed + index)
            source = int(rng.choice(len(self.arrays), p=self.weights))
            array = self.arrays[source]
            start = int(rng.integers(0, len(array) - self.sequence_length))
            rows.append(np.array(array[start:start + self.sequence_length + 1], dtype=np.int64))
        tokens = torch.from_numpy(np.stack(rows))
        # The model performs the causal shift internally; labels align with inputs.
        return {"input_ids": tokens[:, :-1], "labels": tokens[:, :-1].clone()}


class SFTDataset:
    """Supervise the final assistant turn; earlier turns are context only."""

    def __init__(self, paths: list[str | Path], tokenizer: MystTokenizer, sequence_length: int,
                 seed: int = 3407):
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.seed = seed
        self.examples: list[tuple[list[int], list[int]]] = []
        for path in paths:
            for record in read_jsonl(path):
                messages = record.get("messages")
                if not messages and record.get("prompt") and record.get("answer") is not None:
                    messages = [{"role": "user", "content": str(record["prompt"])},
                                {"role": "assistant", "content": str(record["answer"])}]
                if not messages or messages[-1].get("role") != "assistant":
                    continue
                prompt = tokenizer.encode(render_chat(messages[:-1], add_generation_prompt=True))
                full = tokenizer.encode(render_chat(messages, add_generation_prompt=False))
                if len(prompt) >= sequence_length or len(full) <= len(prompt):
                    continue
                full = full[:sequence_length]
                labels = [-100] * len(prompt) + full[len(prompt):]
                self.examples.append((full, labels))
        if not self.examples:
            raise ValueError("No usable assistant-labelled examples fit the context window.")

    def batch(self, microstep: int, batch_size: int) -> dict[str, torch.Tensor]:
        rows = []
        for row in range(batch_size):
            index = microstep * batch_size + row
            rng = np.random.default_rng(self.seed + index)
            rows.append(self.examples[int(rng.integers(len(self.examples)))])
        width = max(len(x[0]) for x in rows)
        tokens = torch.zeros((batch_size, width), dtype=torch.long)
        labels = torch.full((batch_size, width), -100, dtype=torch.long)
        mask = torch.zeros((batch_size, width), dtype=torch.long)
        for i, (ids, targets) in enumerate(rows):
            tokens[i, :len(ids)] = torch.tensor(ids)
            labels[i, :len(ids)] = torch.tensor(targets)
            mask[i, :len(ids)] = 1
        return {"input_ids": tokens, "labels": labels, "attention_mask": mask}


def save_debug_corpus(path: str | Path) -> None:
    """Small synthetic fixture for plumbing tests, explicitly not intelligence data."""
    path = Path(path)
    texts = [
        "def add(a, b):\n    return a + b\n\nassert add(2, 3) == 5\n",
        "Reason carefully: two boxes contain three items each. Together they contain six items.",
        "A local model keeps inference on the device. Training is an explicit background job.",
        "def multiply(a, b):\n    return a * b\n",
        "If all cats are mammals and some mammals swim, it does not follow that all cats swim.",
        "Use tests to check edge cases before shipping code.",
        "A queue processes jobs in order. A stack processes the most recent item first.",
        "The sum of an even and an odd integer is odd.",
        "Cache repeated computation when it saves time without changing results.",
        "Read the error message, reproduce the failure, then change one thing at a time.",
        "Binary search requires a sorted collection and halves the search space each step.",
        "Version control records changes so collaborators can review and revert them.",
    ]
    records = [{"text": text, "license": "synthetic", "source": "myst-test-fixture"} for text in texts]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
