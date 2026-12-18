import json

import numpy as np
import pytest
import torch

from myst.data.corpus import prepare_corpus
from myst.data.dataset import PackedDataset, SFTDataset, tokenize_pack
from myst.tokenizer import MystTokenizer, render_chat


def test_tokenizer_roundtrip_and_special_ids(tmp_path):
    tokenizer = MystTokenizer.train(["hello world", "def f(x): return x * 2", "_unicode_🙂"], 512, show_progress=False)
    text = "hello 🙂\ndef f(x): return x * 2"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    tokenizer.save(tmp_path)
    assert MystTokenizer.load(tmp_path).encode(text) == tokenizer.encode(text)


def test_chat_template():
    messages = [{"role": "user", "content": "hi"}]
    rendered = render_chat(messages)
    assert rendered.endswith("<|assistant|>\n")
    assert "<|user|>\nhi<|end|>" in rendered


def test_prepare_corpus_splits_and_deduplicates(tmp_path):
    source = tmp_path / "raw.jsonl"
    rows = [{"text": f"document {i} " * 10, "license": "MIT", "source": "test"} for i in range(30)]
    rows.append(rows[0])
    source.write_text("\n".join(json.dumps(r) for r in rows))
    result = prepare_corpus([source], tmp_path / "out", eval_fraction=0.2)
    assert result["counts"]["train"] + result["counts"]["eval"] == 30
    assert result["skipped"]["duplicate"] == 1


def test_packed_dataset_shapes(tmp_path):
    tokenizer = MystTokenizer.train(["alpha beta gamma delta " * 30], 512, show_progress=False)
    source = tmp_path / "raw.jsonl"
    source.write_text(json.dumps({"text": "alpha beta gamma delta " * 30}) + "\n")
    pack = tmp_path / "train.bin"
    tokenize_pack(source, pack, tokenizer, 16)
    dataset = PackedDataset([pack], 16)
    batch = dataset.batch(0, 2)
    assert batch["input_ids"].shape == (2, 16)
    assert batch["labels"].shape == (2, 16)


def test_sft_masks_prompt_tokens(tmp_path):
    tokenizer = MystTokenizer.train(["question answer context " * 20], 512, show_progress=False)
    source = tmp_path / "sft.jsonl"
    record = {"messages": [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]}
    source.write_text(json.dumps(record) + "\n")
    dataset = SFTDataset([source], tokenizer, 64)
    batch = dataset.batch(0, 1)
    assert (batch["labels"][0] == -100).any()
    assert (batch["labels"][0] != -100).any()


def test_packed_dataset_exact_boundary_and_aligned_labels(tmp_path):
    pack = tmp_path / "boundary.bin"
    np.asarray([10, 11, 12, 13, 14], dtype="<u4").tofile(pack)
    dataset = PackedDataset([pack], 4, seed=7)
    batch = dataset.batch(0, 2)
    assert batch["input_ids"].tolist() == [[10, 11, 12, 13], [10, 11, 12, 13]]
    assert torch.equal(batch["labels"], batch["input_ids"])


def test_long_sft_answer_truncates_tokens_and_labels_together(tmp_path):
    tokenizer = MystTokenizer.train(["question answer context " * 40], 512, show_progress=False)
    messages = [{"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer " * 200}]
    source = tmp_path / "long-sft.jsonl"
    source.write_text(json.dumps({"messages": messages}) + "\n")
    dataset = SFTDataset([source], tokenizer, 32)
    ids, labels = dataset.examples[0]
    prompt = tokenizer.encode(render_chat(messages[:-1], add_generation_prompt=True))
    assert len(prompt) < len(ids) == len(labels) <= 32
    assert labels[:len(prompt)] == [-100] * len(prompt)
    assert labels[len(prompt):] == ids[len(prompt):]
    batch = dataset.batch(0, 1)
    assert batch["input_ids"].shape == batch["labels"].shape == (1, len(ids))


def test_packed_dataset_rejects_non_finite_mixture_weights(tmp_path):
    pack = tmp_path / "weights.bin"
    np.asarray(np.arange(20), dtype="<u4").tofile(pack)
    for weights in ([float("nan")], [float("inf")], [-1.0], [0.0]):
        with pytest.raises(ValueError, match="Mixture weights"):
            PackedDataset([pack], 4, weights=weights)
