"""Tiny synthetic end-to-end test. This is plumbing validation, not a useful AI."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from myst.data.corpus import prepare_corpus
from myst.data.dataset import save_debug_corpus, tokenize_pack
from myst.inference import ModelRuntime
from myst.model import MystConfig
from myst.model.checkpoint import initialize_checkpoint
from myst.tokenizer import MystTokenizer
from myst.training.config import TrainConfig
from myst.training.trainer import train


def run_smoke(output: str | Path) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "synthetic.jsonl"
    save_debug_corpus(raw)
    prepared = output / "prepared"
    prepare_corpus([raw], prepared, eval_fraction=0.34)
    tokenizer = MystTokenizer.train([raw.read_text()], vocab_size=512, show_progress=False)
    tokenizer_dir = output / "tokenizer"
    tokenizer.save(tokenizer_dir)
    train_pack = output / "train.bin"
    eval_pack = output / "eval.bin"
    tokenize_pack(prepared / "train.jsonl", train_pack, tokenizer, 32)
    tokenize_pack(prepared / "eval.jsonl", eval_pack, tokenizer, 32)
    base = output / "base"
    initialize_checkpoint(base, replace(MystConfig.tiny(), vocab_size=tokenizer.vocab_size), tokenizer)
    config = TrainConfig(
        train_files=[str(train_pack)], eval_files=[str(eval_pack)], output_dir=str(output / "run"),
        tokenizer_dir=str(tokenizer_dir), preset="tiny", sequence_length=32,
        max_steps=4, micro_batch_size=1, gradient_accumulation_steps=1,
        learning_rate=1e-3, warmup_steps=1, save_every=2, eval_every=2, log_every=1,
        max_eval_batches=1, device="cpu", precision="fp32", gradient_checkpointing=False,
    )
    result = train(config, callback=lambda event: None)
    runtime = ModelRuntime()
    runtime.load(str(output / "run" / "best"), device="cpu", quantization="none")
    events = list(runtime.generate([{"role": "user", "content": "def add"}], max_new_tokens=8, temperature=0.0))
    return {"status": "ok", "purpose": "synthetic plumbing test only; not Myst-1B and not a quality benchmark",
            "training": result, "generated_events": len(events), "output": str(output)}
