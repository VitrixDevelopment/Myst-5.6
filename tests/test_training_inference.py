from pathlib import Path

import pytest
import torch

from myst.inference import ModelRuntime
from myst.smoke import run_smoke
from myst.tokenizer import render_chat


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    return run_smoke(tmp_path_factory.mktemp("smoke"))


def test_smoke_training_and_generation(smoke):
    assert smoke["training"]["status"] == "completed"
    assert smoke["generated_events"] >= 1
    best = Path(smoke["output"]) / "run" / "best"
    assert (best / "model.safetensors").exists()
    assert (best / "myst.json").exists()


def test_runtime_streaming_and_cancel(smoke):
    from threading import Event
    runtime = ModelRuntime()
    info = runtime.load(str(Path(smoke["output"]) / "run" / "best"), device="cpu", quantization="none")
    assert info["loaded"]
    events = list(runtime.generate([{"role": "user", "content": "hello"}], max_new_tokens=4, temperature=0.0))
    assert events[-1]["event"] == "done"
    assert events[-1]["completion_tokens"] <= 4
    cancel = Event()
    cancel.set()
    cancelled = list(runtime.generate([{"role": "user", "content": "hello"}], max_new_tokens=4, cancel_event=cancel))
    assert cancelled[-1]["finish_reason"] == "cancelled"


def test_int8_cpu_inference(smoke):
    runtime = ModelRuntime()
    info = runtime.load(str(Path(smoke["output"]) / "run" / "best"), device="cpu", quantization="int8")
    assert info["quantization"] == "int8"
    events = list(runtime.generate([{"role": "user", "content": "def"}], max_new_tokens=3, temperature=0.0))
    assert events[-1]["event"] == "done"


def test_resume_rejects_changed_config(tmp_path, smoke):
    from myst.training.config import TrainConfig
    from myst.training.trainer import train
    output = Path(smoke["output"])
    config = TrainConfig(
        train_files=[str(output / "train.bin")], eval_files=[str(output / "eval.bin")],
        output_dir=str(output / "run"), tokenizer_dir=str(output / "tokenizer"), preset="tiny",
        sequence_length=32, max_steps=6, micro_batch_size=1, gradient_accumulation_steps=1,
        learning_rate=1e-3, warmup_steps=1, save_every=2, eval_every=2, log_every=1,
        max_eval_batches=1, device="cpu", precision="fp32", gradient_checkpointing=False, resume=True,
    )
    with pytest.raises(ValueError, match="Resume configuration differs"):
        train(config, callback=lambda e: None)


def test_resume_without_checkpoint_fails_before_loading_model(tmp_path, smoke, monkeypatch):
    from myst.training.config import TrainConfig
    from myst.training.trainer import train

    source = Path(smoke["output"])
    config = TrainConfig(
        train_files=[str(source / "train.bin")], eval_files=[str(source / "eval.bin")],
        output_dir=str(tmp_path / "missing-checkpoint"), tokenizer_dir=str(source / "tokenizer"),
        preset="tiny", sequence_length=32, max_steps=4, resume=True,
    )
    def unexpected_load(*args, **kwargs):
        raise AssertionError("Model loading ran before resume preflight")
    monkeypatch.setattr("myst.training.trainer.load_training_model", unexpected_load)
    with pytest.raises(ValueError, match="refusing to start over"):
        train(config, callback=lambda event: None)


def test_resume_with_state_but_without_weights_fails_before_loading_model(tmp_path, smoke, monkeypatch):
    from myst.training.config import TrainConfig
    from myst.training.trainer import train

    source = Path(smoke["output"])
    output = tmp_path / "incomplete-checkpoint"
    output.mkdir()
    (output / "training_state.pt").write_bytes(b"incomplete test marker")
    config = TrainConfig(
        train_files=[str(source / "train.bin")], eval_files=[str(source / "eval.bin")],
        output_dir=str(output), tokenizer_dir=str(source / "tokenizer"),
        preset="tiny", sequence_length=32, max_steps=4, resume=True,
    )
    def unexpected_load(*args, **kwargs):
        raise AssertionError("Model loading ran before resume artifact preflight")
    monkeypatch.setattr("myst.training.trainer.load_training_model", unexpected_load)
    with pytest.raises(ValueError, match="missing .*model.safetensors"):
        train(config, callback=lambda event: None)


def test_unload_and_failed_load_reset_all_public_state(smoke):
    runtime = ModelRuntime()
    best = str(Path(smoke["output"]) / "run" / "best")
    runtime.load(best, device="cpu", quantization="none")
    runtime.unload()
    info = runtime.info()
    assert info["loaded"] is False
    assert info["status"] == "unloaded"
    assert info["path"] is None and info["parameters"] == 0 and info["context"] == 0
    assert info["warning"] is None
    runtime.load(best, device="cpu", quantization="none")
    with pytest.raises(FileNotFoundError):
        runtime.load(str(Path(best) / "missing"), device="cpu", quantization="none")
    assert runtime.info()["loaded"] is False
    assert runtime.info()["path"] is None


def test_context_preflight_trims_old_history_and_rejects_oversized_latest(smoke):
    runtime = ModelRuntime()
    runtime.load(str(Path(smoke["output"]) / "run" / "best"), device="cpu", quantization="none")
    messages = [{"role": "system", "content": "Be concise."}]
    for index in range(20):
        messages.append({"role": "user" if index % 2 == 0 else "assistant", "content": f"message {index} " + "hello " * 20})
    messages.append({"role": "user", "content": "latest question"})
    prepared = runtime.prepare_messages(messages, max_new_tokens=16)
    assert prepared.dropped_messages > 0
    assert prepared.messages[0]["role"] == "system"
    assert prepared.messages[-1]["content"] == "latest question"
    assert prepared.prompt_tokens + 16 <= runtime.context
    with pytest.raises(ValueError, match="exceeds context"):
        runtime.prepare_messages([{"role": "system", "content": "Be concise."},
                                  {"role": "user", "content": "hello " * 1000}], max_new_tokens=4)


def test_context_preflight_preserves_the_active_tool_chain(smoke):
    runtime = ModelRuntime()
    runtime.load(str(Path(smoke["output"]) / "run" / "best"), device="cpu", quantization="none")
    system = {"role": "system", "content": "Be concise."}
    current = [
        {"role": "user", "content": "latest question"},
        {"role": "assistant", "content": "```myst-tool\n{}\n```"},
        {"role": "tool", "content": "{}"},
    ]
    messages = [system, {"role": "user", "content": "old " + "hello " * 1000}, *current]
    prepared = runtime.prepare_messages(messages, max_new_tokens=4)
    assert prepared.dropped_messages == 1
    assert prepared.messages == [system, *current]

    def encode(value):
        return len(runtime.tokenizer.encode(render_chat(value)))

    for repeats in range(1, 129):
        tool = {"role": "tool", "content": "hello " * repeats}
        active = [system, current[0], current[1], tool]
        alone = [system, tool]
        if encode(active) + 4 > runtime.context and encode(alone) + 4 <= runtime.context:
            break
    else:
        pytest.fail("Could not construct an active-chain-only context overflow")
    with pytest.raises(ValueError, match="exceeds context"):
        runtime.prepare_messages(active, max_new_tokens=4)


def test_seeded_sampling_is_repeatable_and_does_not_touch_global_rng(smoke):
    runtime = ModelRuntime()
    runtime.load(str(Path(smoke["output"]) / "run" / "best"), device="cpu", quantization="none")
    messages = [{"role": "user", "content": "hello"}]
    torch.manual_seed(99)
    expected = torch.rand(2)
    torch.manual_seed(99)
    first = list(runtime.generate(messages, max_new_tokens=4, temperature=0.8, seed=17))
    assert torch.equal(torch.rand(2), expected)
    second = list(runtime.generate(messages, max_new_tokens=4, temperature=0.8, seed=17))
    assert first[-1]["text"] == second[-1]["text"]


def test_pre_cancelled_generation_skips_model_forward(smoke, monkeypatch):
    from threading import Event
    runtime = ModelRuntime()
    runtime.load(str(Path(smoke["output"]) / "run" / "best"), device="cpu", quantization="none")
    def unexpected_forward(*args, **kwargs):
        raise AssertionError("Model forward ran for an already-cancelled request")
    monkeypatch.setattr(runtime.model, "forward", unexpected_forward)
    cancel = Event()
    cancel.set()
    events = list(runtime.generate([{"role": "user", "content": "hello"}], max_new_tokens=4, cancel_event=cancel))
    assert events[-1]["finish_reason"] == "cancelled"
    assert events[-1]["completion_tokens"] == 0


def test_evaluation_can_run_before_first_checkpoint_save(tmp_path, smoke):
    from myst.training.config import TrainConfig
    from myst.training.trainer import train
    source = Path(smoke["output"])
    output = tmp_path / "different-intervals"
    config = TrainConfig(
        train_files=[str(source / "train.bin")], eval_files=[str(source / "eval.bin")],
        output_dir=str(output), tokenizer_dir=str(source / "tokenizer"), preset="tiny",
        sequence_length=32, max_steps=2, micro_batch_size=1, gradient_accumulation_steps=1,
        learning_rate=1e-3, warmup_steps=1, save_every=2, eval_every=1, log_every=1,
        max_eval_batches=1, device="cpu", precision="fp32", gradient_checkpointing=False,
    )
    result = train(config, callback=lambda event: None)
    assert result["status"] == "completed"
    assert result["steps"] == 2
    assert (output / "best" / "model.safetensors").is_file()
    assert (output / "best_selection.json").is_file()


@pytest.mark.parametrize("changes", [
    {"learning_rate": float("nan")},
    {"learning_rate": float("inf")},
    {"learning_rate": True},
    {"weight_decay": -0.1},
    {"weight_decay": float("nan")},
    {"max_grad_norm": 0},
    {"max_grad_norm": float("inf")},
    {"max_steps": True},
    {"max_steps": 1.5},
    {"gradient_checkpointing": 1},
    {"precision": "fp16"},
    {"device": "cuda:not-an-index"},
    {"seed": -1},
    {"mixture_weights": [float("nan")]},
    {"mixture_weights": [-1.0]},
    {"mixture_weights": [0.0]},
])
def test_train_config_rejects_invalid_numbers_and_types(tmp_path, smoke, changes):
    from myst.training.config import TrainConfig
    source = Path(smoke["output"])
    valid = {
        "train_files": [str(source / "train.bin")], "eval_files": [str(source / "eval.bin")],
        "output_dir": str(tmp_path / "valid"), "tokenizer_dir": str(source / "tokenizer"),
        "preset": "tiny", "sequence_length": 32,
    }
    TrainConfig(**valid)
    with pytest.raises(ValueError):
        TrainConfig(**{**valid, **changes})
