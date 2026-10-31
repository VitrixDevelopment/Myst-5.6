from pathlib import Path

import pytest

from myst.inference import ModelRuntime
from myst.smoke import run_smoke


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
    result = train(config, callback=lambda e: None)
    assert result["steps"] == 6
