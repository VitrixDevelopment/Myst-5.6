import copy
import json
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

from myst.data import streaming
from myst.data.streaming import (
    CachedEvaluationDataset,
    FineWebEduStream,
    StreamingTokenDataset,
    ensure_stream_tokenizer,
)
from myst.tokenizer import MystTokenizer
from myst.training.config import TrainConfig, normalize_stream_config
from myst.training.trainer import train

REVISION = "a" * 40


def stream_config(**changes):
    config = {
        "revision": REVISION,
        "eval_fraction": 0.25,
        "max_records": 50,
        "max_document_tokens": 64,
        "tokenizer_records": 24,
        "vocab_size": 512,
    }
    config.update(changes)
    return config


@pytest.fixture()
def records(monkeypatch):
    rows = [
        {"id": f"doc-{index}", "text": f"document {index}\n" + "def add(a, b): return a + b\n" * 8}
        for index in range(48)
    ]
    rows.extend([None, {"id": "empty", "text": ""}])
    monkeypatch.setattr(streaming, "_load_records", lambda subset, revision: iter(rows))
    return rows


def factory(rows):
    return lambda subset, revision: iter(rows)


def routed_record(split, text, prefix="record"):
    for index in range(1000):
        row = {"id": f"{prefix}-{index}", "text": text}
        if streaming._record_split(row, REVISION, 0.25) == split:
            return row
    raise AssertionError("Could not construct a deterministically routed record")


def tiny_tokenizer():
    return MystTokenizer.train(
        ["def add(a, b): return a + b\n" * 20, "document text " * 100],
        vocab_size=512, show_progress=False,
    )


def tiny_config(output, *, resume=False):
    return TrainConfig(
        train_files=[], eval_files=[], output_dir=str(output), stream=stream_config(),
        preset="tiny", sequence_length=8, max_steps=2, micro_batch_size=1,
        gradient_accumulation_steps=1, learning_rate=1e-3, warmup_steps=0,
        save_every=1, eval_every=1, log_every=1, max_eval_batches=2,
        device="cpu", precision="fp32", gradient_checkpointing=False, resume=resume,
    )


def test_stream_config_is_pinned_and_does_not_mix_file_inputs(tmp_path):
    with pytest.raises(ValueError, match="revision"):
        TrainConfig(train_files=[], eval_files=[], stream={"revision": "main"})
    with pytest.raises(ValueError, match="leave train_files and eval_files empty"):
        TrainConfig(train_files=["train.bin"], eval_files=[], stream=stream_config())
    with pytest.raises(ValueError, match="native pretraining"):
        TrainConfig(train_files=[], eval_files=[], mode="sft", stream=stream_config())


def test_stream_record_limits_are_explicit_and_bounded():
    assert normalize_stream_config({})["max_records"] == 20_000
    for value in (None, 0, -1, True, 1.5, 100_000_001):
        with pytest.raises(ValueError, match="max_records"):
            normalize_stream_config({"max_records": value})
    with pytest.raises(ValueError, match="tokenizer_records cannot exceed"):
        normalize_stream_config({"max_records": 10, "tokenizer_records": 11})
    assert normalize_stream_config({"max_records": 1, "tokenizer_records": 1})["max_records"] == 1


def test_real_datasets_iterable_with_mocked_loader_transport(monkeypatch):
    datasets = pytest.importorskip("datasets")
    rows = [{"id": "real-client", "text": "bounded record"}]
    calls = []

    def fake_load_dataset(*args, **kwargs):
        calls.append((args, kwargs))
        def generate():
            yield from rows
        return datasets.IterableDataset.from_generator(generate)

    monkeypatch.setattr(datasets, "load_dataset", fake_load_dataset)
    loaded = streaming._load_records("sample-10BT", REVISION)
    assert isinstance(loaded, datasets.IterableDataset)
    assert list(loaded) == rows
    assert calls == [((streaming.DATASET_NAME,), {
        "name": "sample-10BT", "split": "train", "streaming": True, "revision": REVISION,
    })]


def test_streaming_windows_resume_and_validation_cache_are_deterministic(records):
    tokenizer = MystTokenizer.train(
        ["def add(a, b): return a + b\n" * 20, "document text " * 100],
        vocab_size=512, show_progress=False,
    )
    config = stream_config()
    stream = FineWebEduStream(tokenizer, 8, config, record_factory=factory(records))
    first = stream.train.batch(0, 2)
    state = stream.train.state_dict()
    expected = stream.train.batch(1, 2)

    restored = FineWebEduStream(tokenizer, 8, config, record_factory=factory(records))
    restored.train.load_state_dict(state)
    actual = restored.train.batch(1, 2)
    assert torch.equal(first["input_ids"], first["labels"])
    assert torch.equal(expected["input_ids"], actual["input_ids"])
    assert restored.train.stats()["buffered_tokens"] == stream.train.stats()["buffered_tokens"]

    evaluation = stream.evaluation(2)
    eval_first = evaluation.batch(0, 1)
    assert torch.equal(eval_first["input_ids"], evaluation.batch(0, 1)["input_ids"])
    evaluation.batch(1, 1)
    eval_state = evaluation.state_dict()
    restored_evaluation = CachedEvaluationDataset(restored.eval, 2)
    restored_evaluation.load_state_dict(eval_state)
    assert torch.equal(eval_first["input_ids"], restored_evaluation.batch(0, 1)["input_ids"])
    assert restored_evaluation.stats()["cached_batches"] == 2

    with pytest.raises(RuntimeError, match="sequential"):
        restored.train.batch(0, 2)


def test_split_routing_is_deterministic_and_disjoint(records):
    routes = [streaming._record_split(row, REVISION, 0.25) for row in records[:48]]
    assert routes == [streaming._record_split(row, REVISION, 0.25) for row in records[:48]]
    assert routes.count("train") == 36
    assert routes.count("eval") == 12
    assert not (set(routes) - {"train", "eval"})


def test_malformed_records_are_skipped_without_poisoning_valid_documents():
    tokenizer = tiny_tokenizer()
    dataset = StreamingTokenDataset(
        tokenizer, 8, stream_config(), "train", record_factory=factory([]),
    )
    cyclic = {}
    cyclic["self"] = cyclic
    invalid = [
        None, {}, {"text": None}, {"text": " "}, {"text": "\ud800"}, cyclic,
        {"id": "too-large", "text": "x" * (streaming.MAX_DOCUMENT_CHARS + 1)},
    ]
    for row in invalid:
        dataset._append_record(row)
    assert dataset.skipped_records == len(invalid)
    assert dataset.records_used == 0

    for index in range(1000):
        row = {"id": ["malformed"], "text": f"valid document {index}"}
        if streaming._record_split(row, REVISION, 0.25) == "train":
            break
    dataset._append_record(row)
    assert dataset.records_used == 1
    assert dataset._buffer[-1] == streaming.EOS_TOKEN_ID


def test_stream_state_rejects_cursor_buffer_and_counter_corruption(records):
    tokenizer = tiny_tokenizer()
    stream = FineWebEduStream(tokenizer, 8, stream_config(), record_factory=factory(records))
    stream.train.batch(0, 1)
    state = stream.train.state_dict()
    restored = FineWebEduStream(tokenizer, 8, stream_config(), record_factory=factory(records))

    corrupted = copy.deepcopy(state)
    corrupted["records_seen"] = stream_config()["max_records"] + 1
    with pytest.raises(ValueError, match="cursor exceeds"):
        restored.train.load_state_dict(corrupted)

    corrupted = copy.deepcopy(state)
    corrupted["buffer"] = [0] * (stream_config()["max_document_tokens"] + 1)
    with pytest.raises(ValueError, match="buffer state exceeds"):
        restored.train.load_state_dict(corrupted)

    corrupted = copy.deepcopy(state)
    corrupted["tokens_seen"] += 1
    with pytest.raises(ValueError, match="token counter"):
        restored.train.load_state_dict(corrupted)

    corrupted = copy.deepcopy(state)
    corrupted["skipped_records"] = corrupted["records_seen"] + 1
    with pytest.raises(ValueError, match="counters are inconsistent"):
        restored.train.load_state_dict(corrupted)

    corrupted = copy.deepcopy(state)
    corrupted["buffer"] = [True]
    corrupted["tokens_seen"] = corrupted["windows_yielded"] * 9 + 1
    with pytest.raises(ValueError, match="invalid token"):
        restored.train.load_state_dict(corrupted)


def test_encoder_input_truncation_counters_and_eos_are_bounded():
    tokenizer = tiny_tokenizer()
    original = tokenizer.backend.to_str()
    dataset = StreamingTokenDataset(
        tokenizer, 8, stream_config(max_document_tokens=16), "train",
        record_factory=factory([]),
    )
    assert dataset._encoder.truncation["max_length"] == 17
    assert dataset._encoder.truncation["stride"] == 0
    assert dataset._encoder.truncation["direction"] == "right"

    class ControlledEncoder:
        def __init__(self):
            self.seen = []

        def encode(self, text, add_special_tokens):
            assert add_special_tokens is False
            self.seen.append(text)
            count = 17 if text.startswith("token") else 16
            return SimpleNamespace(ids=[3] * count)

    encoder = ControlledEncoder()
    dataset._encoder = encoder
    rows = [
        routed_record("train", "x" * 100, "characters"),
        routed_record("train", "exact", "exact"),
        routed_record("train", "token", "tokens"),
    ]
    for row in rows:
        dataset._append_record(row)

    assert encoder.seen == ["x" * 64, "exact", "token"]
    assert dataset.records_used == 3
    assert dataset.truncated_documents == 2  # Character-clipped and token-clipped; exact boundary is not.
    assert len(dataset._buffer) == 3 * 17
    assert dataset._buffer[16::17] == [streaming.EOS_TOKEN_ID] * 3
    assert all(0 <= token < tokenizer.vocab_size for token in dataset._buffer)
    assert dataset.tokens_seen == len(dataset._buffer)
    assert tokenizer.backend.to_str() == original


def test_real_encoder_truncates_and_rejects_out_of_vocabulary_ids(monkeypatch):
    tokenizer = tiny_tokenizer()
    original = tokenizer.backend.to_str()
    dataset = StreamingTokenDataset(
        tokenizer, 8, stream_config(max_document_tokens=16), "train",
        record_factory=factory([]),
    )
    dataset._append_record(routed_record("train", "def add(a, b): return a + b\n" * 100, "real"))
    assert 0 < len(dataset._buffer) <= 17
    assert dataset._buffer[-1] == streaming.EOS_TOKEN_ID
    assert dataset.truncated_documents == 1
    assert tokenizer.backend.to_str() == original

    dataset._encoder = SimpleNamespace(
        encode=lambda text, add_special_tokens: SimpleNamespace(
            ids=[tokenizer.vocab_size] + [3] * 16,
        ),
    )
    before = dataset.stats()
    with pytest.raises(ValueError, match="outside its vocabulary"):
        dataset._append_record(routed_record("train", "x" * 100, "invalid"))
    assert dataset.stats() == before


def test_automatic_tokenizer_provenance_is_enforced(tmp_path, records):
    destination = tmp_path / "tokenizer"
    reads = 0
    def counting_factory(subset, revision):
        def generate():
            nonlocal reads
            for row in records:
                reads += 1
                yield row
        return generate()

    ensure_stream_tokenizer(stream_config(), destination, record_factory=counting_factory)
    assert reads == stream_config()["tokenizer_records"]
    manifest = json.loads((destination / "stream-tokenizer.json").read_text())
    assert manifest["dataset"] == streaming.DATASET_NAME
    assert manifest["license"] == "ODC-BY-1.0"
    assert manifest["records_used"] > 0
    assert not list(tmp_path.rglob("*.jsonl"))
    assert not list(tmp_path.rglob("*.bin"))
    with pytest.raises(ValueError, match="different stream recipe"):
        ensure_stream_tokenizer(
            stream_config(vocab_size=256), destination, record_factory=factory(records),
        )


def test_streaming_training_and_same_recipe_resume_match_uninterrupted(tmp_path, records):
    full_output = tmp_path / "full"
    resumed_output = tmp_path / "resumed"
    full = train(tiny_config(full_output), callback=lambda event: None)

    cancel = Event()
    def cancel_after_first_checkpoint(event):
        if event["event"] == "checkpoint" and event["step"] == 1:
            cancel.set()

    cancelled = train(
        tiny_config(resumed_output), cancel_event=cancel, callback=cancel_after_first_checkpoint,
    )
    assert cancelled["status"] == "cancelled"
    resumed = train(tiny_config(resumed_output, resume=True), callback=lambda event: None)

    assert full["status"] == resumed["status"] == "completed"
    assert full["steps"] == resumed["steps"] == 2
    assert full["tokens_processed"] == resumed["tokens_processed"] == 16
    assert full["evaluation"]["loss"] == resumed["evaluation"]["loss"]
    assert resumed["stream"]["train"]["windows_yielded"] == 2
    assert resumed["stream"]["eval"]["cached_batches"] == 2
    assert (resumed_output / "tokenizer" / "stream-tokenizer.json").is_file()
    assert not list(resumed_output.rglob("*.jsonl"))
    assert not list(resumed_output.rglob("*.bin"))

    expected_weights = load_file(str(full_output / "model.safetensors"))
    actual_weights = load_file(str(resumed_output / "model.safetensors"))
    assert expected_weights.keys() == actual_weights.keys()
    assert all(torch.equal(expected_weights[name], actual_weights[name]) for name in expected_weights)


def test_cancellation_before_first_checkpoint_cannot_resume_as_a_new_run(tmp_path, records):
    output = tmp_path / "cancel-before-checkpoint"
    cancel = Event()

    def cancel_on_ready(event):
        if event["event"] == "ready":
            cancel.set()

    cancelled = train(tiny_config(output), cancel_event=cancel, callback=cancel_on_ready)
    assert cancelled["status"] == "cancelled"
    assert cancelled["steps"] == 0
    assert not (output / "training_state.pt").exists()
    assert not (output / "model.safetensors").exists()
    with pytest.raises(ValueError, match="refusing to start over"):
        train(tiny_config(output, resume=True), callback=lambda event: None)


def test_multi_microbatch_streaming_cache_and_checkpoint_metadata(tmp_path, records):
    output = tmp_path / "multi-microbatch"
    config = replace(
        tiny_config(output), micro_batch_size=2, gradient_accumulation_steps=2,
        save_every=1, eval_every=1, max_eval_batches=2,
    )
    evaluation_cursors = []

    def capture_checkpoint(event):
        if event["event"] == "checkpoint":
            manifest = json.loads((output / "myst.json").read_text())
            evaluation_cursors.append(manifest["stream"]["eval"]["stream"]["records_seen"])

    result = train(config, callback=capture_checkpoint)
    assert result["status"] == "completed"
    assert result["tokens_processed"] == 2 * 2 * 2 * 8
    assert result["evaluation"]["supervised_tokens"] == 2 * 2 * 8
    assert result["stream"]["train"]["windows_yielded"] == 8
    assert result["stream"]["eval"]["cached_batches"] == 2
    assert result["stream"]["eval"]["stream"]["windows_yielded"] == 4
    assert len(evaluation_cursors) == 2
    assert evaluation_cursors[0] == evaluation_cursors[1]

    manifest = json.loads((output / "myst.json").read_text())
    assert manifest["status"] == "candidate"
    assert manifest["step"] == manifest["evaluation_step"] == 2
    assert manifest["evaluation"]["step"] == 2
    selection = json.loads((output / "best_selection.json").read_text())
    best = json.loads((output / "best" / "myst.json").read_text())
    assert best["step"] == best["evaluation_step"] == selection["step"]
    assert best["evaluation"]["loss"] == selection["loss"]
    assert best["stream"]["eval"]["cached_batches"] == 2
    assert not list(output.rglob("*.jsonl"))
    assert not list(output.rglob("*.bin"))
