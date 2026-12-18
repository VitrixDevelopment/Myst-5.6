"""Bounded, on-demand FineWeb-Edu token streams for native pretraining.

The Hugging Face datasets client is imported lazily and always used with
``streaming=True``. Records are tokenized as batches are requested; no corpus
JSONL or token-pack file is created. A pinned revision and deterministic record
hash routing make the train/validation split reproducible.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from myst.model.checkpoint import write_json_atomic
from myst.tokenizer import MystTokenizer

DATASET_NAME = "HuggingFaceFW/fineweb-edu"
DATASET_URL = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu"
LICENSE_NAME = "ODC-BY-1.0"
LICENSE_URL = "https://opendatacommons.org/licenses/by/1-0/"
EOS_TOKEN_ID = 2
MAX_DOCUMENT_CHARS = 2_000_000
RecordFactory = Callable[[str, str], Iterable[dict]]


def _load_records(subset: str, revision: str) -> Iterable[dict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "FineWeb-Edu streaming requires the 'datasets' package. "
            "Install Myst with the 'stream' extra (pip install -e '.[stream]')."
        ) from exc
    # This is deliberately the only corpus entry point. Do not replace it with
    # a non-streaming load_dataset call or a full-file download.
    return load_dataset(
        DATASET_NAME, name=subset, split="train", streaming=True, revision=revision,
    )


def _identity(record: dict) -> str:
    # FineWeb-Edu supplies string IDs. Prefer stable source identifiers, but
    # never let malformed auxiliary fields prevent a bad record being skipped.
    for key in ("id", "url", "text"):
        value = record.get(key)
        if isinstance(value, str) and value:
            return value
    try:
        return json.dumps(
            record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str,
        )
    except (TypeError, ValueError, RecursionError):
        return repr(record)


def _record_split(record: dict, revision: str, eval_fraction: float) -> str:
    digest = hashlib.sha256(
        f"myst-fineweb-edu-v1\0{revision}\0{_identity(record)}".encode("utf-8", "surrogatepass")
    ).digest()
    bucket = int.from_bytes(digest[:8], "big")
    return "eval" if bucket < int(eval_fraction * 2**64) else "train"


def _factory(config: dict, record_factory: RecordFactory | None) -> RecordFactory:
    return record_factory or _load_records


def _text(record: dict) -> str | None:
    if not isinstance(record, dict):
        return None
    value = record.get("text")
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_DOCUMENT_CHARS:
        return None
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return value


def _nonnegative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid streaming state field: {name}.")
    return value


class StreamingTokenDataset:
    """Sequential token windows backed by one filtered record stream.

    ``records_seen`` counts raw records, including records routed to the other
    split. On resume a fresh pinned stream skips that many raw records and the
    saved token buffer is restored, so the next window is deterministic without
    materializing the corpus. Resume can therefore re-read stream prefixes, but
    never needs a downloaded dataset file.
    """

    def __init__(
        self,
        tokenizer: MystTokenizer,
        sequence_length: int,
        config: dict,
        split: str,
        seed: int = 3407,
        record_factory: RecordFactory | None = None,
    ):
        from myst.training.config import normalize_stream_config

        self.config = normalize_stream_config(config)
        self.tokenizer = tokenizer
        # Clone the backend before enabling truncation so training never mutates
        # the tokenizer used by inference or by the other data split.
        self._encoder = Tokenizer.from_str(tokenizer.backend.to_str())
        # Encode one extra token so callers can distinguish an exact-boundary
        # document from one that really required truncation. Input characters
        # are capped below as tokenizers otherwise allocates the full encoding
        # before applying its truncation setting.
        self._encoder.enable_truncation(
            max_length=self.config["max_document_tokens"] + 1,
            stride=0, strategy="longest_first", direction="right",
        )
        self._encoder.no_padding()
        self.sequence_length = sequence_length
        self.split = split
        self.seed = seed
        self.record_factory = _factory(self.config, record_factory)
        if split not in ("train", "eval"):
            raise ValueError("Streaming split must be train or eval.")
        if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 2:
            raise ValueError("Streaming sequence_length must be an integer of at least two.")
        self.records_seen = 0
        self.records_used = 0
        self.skipped_records = 0
        self.truncated_documents = 0
        self.tokens_seen = 0
        self.windows_yielded = 0
        self._buffer: list[int] = []
        self._source: Iterator[dict] | None = None

    def _ensure_source(self) -> None:
        if self._source is None:
            source = iter(self.record_factory(self.config["subset"], self.config["revision"]))
            # records_seen is restored before the first read after a resume.
            self._source = itertools.islice(source, self.records_seen, None) if self.records_seen else source

    def _next_record(self) -> dict:
        maximum = self.config["max_records"]
        if self.records_seen >= maximum:
            raise EOFError(f"Streaming {self.split} reached max_records={maximum}.")
        self._ensure_source()
        try:
            record = next(self._source)
        except StopIteration:
            raise EOFError(f"Streaming {self.split} ended before a complete window was available.") from None
        self.records_seen += 1
        return record

    def _append_record(self, record: dict) -> None:
        if not isinstance(record, dict):
            self.skipped_records += 1
            return
        text = _text(record)
        if text is None:
            self.skipped_records += 1
            return
        if _record_split(record, self.config["revision"], self.config["eval_fraction"]) != self.split:
            return
        # Bound encoder input as well as output. Four characters per token is a
        # fixed derived cap, not a promise about BPE's final token count; the
        # backend's extra-token truncation and this slice enforce that count.
        character_limit = self.config["max_document_tokens"] * 4
        character_truncated = len(text) > character_limit
        ids = self._encoder.encode(
            text[:character_limit], add_special_tokens=False,
        ).ids
        if not ids:
            self.skipped_records += 1
            return
        token_truncated = len(ids) > self.config["max_document_tokens"]
        ids = ids[:self.config["max_document_tokens"]]
        if min(ids) < 0 or max(ids) >= self.tokenizer.vocab_size:
            raise ValueError("Streaming tokenizer produced a token outside its vocabulary.")
        if EOS_TOKEN_ID >= self.tokenizer.vocab_size:
            raise ValueError("Streaming tokenizer has no valid EOS token.")
        if character_truncated or token_truncated:
            self.truncated_documents += 1
        ids.append(EOS_TOKEN_ID)
        self._buffer.extend(ids)
        self.records_used += 1
        self.tokens_seen += len(ids)

    def _next_window(self) -> list[int]:
        required = self.sequence_length + 1
        while len(self._buffer) < required:
            try:
                self._append_record(self._next_record())
            except EOFError as exc:
                raise ValueError(
                    f"Streaming {self.split} could not fill a {self.sequence_length}-token window. "
                    "Increase max_records/tokenizer_records, lower sequence_length, or use a larger subset."
                ) from exc
        window = self._buffer[:required]
        del self._buffer[:required]
        self.windows_yielded += 1
        return window

    def batch(self, microstep: int, batch_size: int) -> dict[str, torch.Tensor]:
        if isinstance(microstep, bool) or not isinstance(microstep, int) or microstep < 0:
            raise ValueError("microstep must be a nonnegative integer.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        expected = microstep * batch_size
        if self.windows_yielded != expected:
            raise RuntimeError(
                f"Streaming {self.split} batches must be sequential: expected cursor {expected}, "
                f"found {self.windows_yielded}."
            )
        rows = [self._next_window() for _ in range(batch_size)]
        tokens = torch.from_numpy(np.asarray(rows, dtype=np.int64))
        inputs = tokens[:, :-1].contiguous()
        # Keep the same aligned-label convention as PackedDataset; the model
        # performs the causal shift internally.
        return {"input_ids": inputs, "labels": inputs.clone()}

    def stats(self) -> dict:
        return {
            "split": self.split,
            "records_seen": self.records_seen,
            "records_used": self.records_used,
            "skipped_records": self.skipped_records,
            "truncated_documents": self.truncated_documents,
            "tokens_seen": self.tokens_seen,
            "windows_yielded": self.windows_yielded,
            "buffered_tokens": len(self._buffer),
        }

    def state_dict(self) -> dict:
        return {
            "records_seen": self.records_seen,
            "records_used": self.records_used,
            "skipped_records": self.skipped_records,
            "truncated_documents": self.truncated_documents,
            "tokens_seen": self.tokens_seen,
            "windows_yielded": self.windows_yielded,
            "buffer": list(self._buffer),
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("Invalid streaming dataset state.")
        counts = {
            name: _nonnegative_int(state.get(name), name)
            for name in (
                "records_seen", "records_used", "skipped_records", "truncated_documents",
                "tokens_seen", "windows_yielded",
            )
        }
        if counts["records_seen"] > self.config["max_records"]:
            raise ValueError("Streaming record cursor exceeds max_records.")
        if counts["records_used"] + counts["skipped_records"] > counts["records_seen"]:
            raise ValueError("Streaming record counters are inconsistent.")
        if counts["truncated_documents"] > counts["records_used"]:
            raise ValueError("Streaming truncation counter exceeds records_used.")
        buffer = state.get("buffer")
        if not isinstance(buffer, (list, tuple)):
            raise ValueError("Streaming buffer state must be a list.")
        # At most max_document_tokens remain after a completed window. Transient
        # appends can be larger, but checkpoints are only written between steps.
        if len(buffer) > self.config["max_document_tokens"]:
            raise ValueError("Streaming buffer state exceeds its configured bound.")
        consumed = counts["windows_yielded"] * (self.sequence_length + 1)
        if counts["tokens_seen"] != consumed + len(buffer):
            raise ValueError("Streaming token counter, cursor, and buffer disagree.")
        restored = []
        for token in buffer:
            if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < self.tokenizer.vocab_size:
                raise ValueError("Streaming buffer contains an invalid token.")
            restored.append(token)
        self.records_seen = counts["records_seen"]
        self.records_used = counts["records_used"]
        self.skipped_records = counts["skipped_records"]
        self.truncated_documents = counts["truncated_documents"]
        self.tokens_seen = counts["tokens_seen"]
        self.windows_yielded = counts["windows_yielded"]
        self._buffer = restored
        self._source = None


class CachedEvaluationDataset:
    """Reuse a bounded set of streamed validation windows at every evaluation."""

    def __init__(self, stream: StreamingTokenDataset, max_batches: int):
        if isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches <= 0:
            raise ValueError("max_batches must be a positive integer.")
        self.stream = stream
        self.max_batches = max_batches
        self._cache: dict[int, dict[str, torch.Tensor]] = {}
        self._batch_size: int | None = None

    def batch(self, index: int, batch_size: int) -> dict[str, torch.Tensor]:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < self.max_batches:
            raise ValueError("Evaluation batch index is outside the configured cache.")
        if self._batch_size is not None and self._batch_size != batch_size:
            raise ValueError("Evaluation batch size changed within a streaming run.")
        self._batch_size = batch_size
        while len(self._cache) <= index:
            next_index = len(self._cache)
            self._cache[next_index] = self.stream.batch(next_index, batch_size)
        return self._cache[index]

    def stats(self) -> dict:
        return {"cached_batches": len(self._cache), "stream": self.stream.stats()}

    def state_dict(self) -> dict:
        return {
            "batch_size": self._batch_size,
            "stream": self.stream.state_dict(),
            "batches": {
                str(index): {name: value.detach().cpu() for name, value in batch.items()}
                for index, batch in sorted(self._cache.items())
            },
        }

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError("Invalid streaming evaluation state.")
        batch_size = state.get("batch_size")
        if batch_size is not None and (
            isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0
        ):
            raise ValueError("Invalid streaming evaluation batch size.")
        raw_batches = state.get("batches", {})
        if not isinstance(raw_batches, dict):
            raise ValueError("Invalid streaming evaluation cache.")
        restored: dict[int, dict[str, torch.Tensor]] = {}
        for key, batch in raw_batches.items():
            try:
                index = int(key)
            except (TypeError, ValueError) as exc:
                raise ValueError("Invalid streaming evaluation cache index.") from exc
            if str(index) != str(key) or not 0 <= index < self.max_batches or not isinstance(batch, dict):
                raise ValueError("Invalid streaming evaluation cache index.")
            if set(batch) != {"input_ids", "labels"} or not all(isinstance(value, torch.Tensor) for value in batch.values()):
                raise ValueError("Invalid streaming evaluation cache tensors.")
            restored[index] = {name: value.detach().cpu() for name, value in batch.items()}
        if sorted(restored) != list(range(len(restored))):
            raise ValueError("Streaming evaluation cache must be contiguous from batch zero.")
        self.stream.load_state_dict(state.get("stream"))
        if restored and batch_size is None:
            raise ValueError("Streaming evaluation cache is missing its batch size.")
        if restored and self.stream.windows_yielded != len(restored) * batch_size:
            raise ValueError("Streaming evaluation cursor and cache disagree.")
        self._batch_size = batch_size
        self._cache = restored


class FineWebEduStream:
    """Own independent deterministic train and validation record streams."""

    def __init__(
        self,
        tokenizer: MystTokenizer,
        sequence_length: int,
        config: dict,
        seed: int = 3407,
        record_factory: RecordFactory | None = None,
    ):
        from myst.training.config import normalize_stream_config

        self.config = normalize_stream_config(config)
        self.tokenizer = tokenizer
        self.train = StreamingTokenDataset(
            tokenizer, sequence_length, self.config, "train", seed, record_factory,
        )
        self.eval = StreamingTokenDataset(
            tokenizer, sequence_length, self.config, "eval", seed + 100000, record_factory,
        )

    def evaluation(self, max_batches: int) -> CachedEvaluationDataset:
        return CachedEvaluationDataset(self.eval, max_batches)

    def metadata(self) -> dict:
        return {
            "provider": self.config["provider"],
            "dataset": DATASET_NAME,
            "source": DATASET_URL,
            "subset": self.config["subset"],
            "revision": self.config["revision"],
            "license": LICENSE_NAME,
            "license_url": LICENSE_URL,
            "eval_fraction": self.config["eval_fraction"],
            "split": "SHA-256 of pinned revision and record id; train/eval are disjoint",
            "max_document_tokens": self.config["max_document_tokens"],
            "max_records": self.config["max_records"],
            "tokenizer_sha256": self.tokenizer.sha256(),
            "transport": "datasets.load_dataset(streaming=True); records tokenized on demand",
            "train": self.train.stats(),
            "eval": self.eval.stats(),
        }


def ensure_stream_tokenizer(
    config: dict,
    directory: str | Path,
    *,
    resume: bool = False,
    record_factory: RecordFactory | None = None,
) -> Path:
    """Create a tokenizer from a bounded streamed training prefix, if needed."""

    from myst.training.config import normalize_stream_config

    normalized = normalize_stream_config(config)
    destination = Path(directory)
    manifest_path = destination / "stream-tokenizer.json"
    expected = {
        key: normalized[key]
        for key in (
            "provider", "subset", "revision", "eval_fraction", "max_document_tokens",
            "tokenizer_records", "vocab_size",
        )
    }
    if (destination / "tokenizer.json").is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError("The automatic stream tokenizer is missing its provenance manifest.") from exc
        if manifest.get("stream") != expected:
            raise ValueError("The output tokenizer belongs to a different stream recipe; use a new output_dir.")
        return destination
    if destination.exists():
        raise ValueError(f"Incomplete automatic tokenizer directory: {destination}")
    if resume:
        raise ValueError("Streaming resume requires the automatic tokenizer saved in the output directory.")

    factory = _factory(normalized, record_factory)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix="myst-stream-tokenizer-", dir=destination.parent))
    count = 0
    try:
        def texts():
            nonlocal count
            source = iter(factory(normalized["subset"], normalized["revision"]))
            for record in itertools.islice(source, normalized["tokenizer_records"]):
                if not isinstance(record, dict):
                    continue
                text = _text(record)
                if text is None or _record_split(
                    record, normalized["revision"], normalized["eval_fraction"]
                ) != "train":
                    continue
                count += 1
                # Bound characters as well as record count before tokenizer training.
                yield text[:normalized["max_document_tokens"] * 4]

        tokenizer = MystTokenizer.train(
            texts(), vocab_size=normalized["vocab_size"], show_progress=False,
        )
        if count == 0:
            raise ValueError("The streamed tokenizer prefix contained no usable training documents.")
        tokenizer.save(temporary)
        write_json_atomic(temporary / "stream-tokenizer.json", {
            "stream": expected,
            "dataset": DATASET_NAME,
            "source": DATASET_URL,
            "license": LICENSE_NAME,
            "license_url": LICENSE_URL,
            "records_used": count,
            "raw_record_limit": normalized["tokenizer_records"],
            "document_char_limit": normalized["max_document_tokens"] * 4,
            "tokenizer_sha256": tokenizer.sha256(),
            "note": "Bounded streamed prefix only; no corpus JSONL or token pack was created.",
        })
        os.replace(temporary, destination)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return destination
