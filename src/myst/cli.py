"""Myst command line: data, tokenizer, training, evaluation, chat and server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from myst import __version__


def _print(value):
    print(json.dumps(value, indent=2, ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="myst", description="Local-first Myst model workbench")
    parser.add_argument("--version", action="version", version=f"Myst {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Report device and optional accelerator availability")

    p = sub.add_parser("init", help="Initialize original, untrained weights")
    p.add_argument("--output", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--preset", choices=["1b", "tiny"], default="1b")

    p = sub.add_parser("tokenizer", help="Train a byte-level BPE tokenizer on approved text")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--vocab-size", type=int, default=32768)

    p = sub.add_parser("data", help="Prepare licensed public data")
    data = p.add_subparsers(dest="data_command", required=True)
    g = data.add_parser("gsm8k", help="Download/prepare GSM8K; test split stays heldout")
    g.add_argument("--output", default="data/processed/gsm8k")
    g.add_argument("--archive", help="Use an already downloaded tar.gz instead of downloading")
    g.add_argument("--accept-mit", action="store_true")
    g = data.add_parser("github", help="Collect allowlisted public code, pinned to commits")
    g.add_argument("--repos-file", default="config/code_repos.txt")
    g.add_argument("--output", default="data/raw")
    g.add_argument("--max-files", type=int, default=200)
    g.add_argument("--accept-licenses", action="store_true")
    g = data.add_parser("prepare", help="Deduplicate, record provenance and split JSONL")
    g.add_argument("--inputs", nargs="+", required=True)
    g.add_argument("--output", default="data/processed")
    g.add_argument("--eval-fraction", type=float, default=0.05)

    p = sub.add_parser("tokenize-data", help="Build a memory-mapped pretraining pack")
    p.add_argument("--input", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--sequence-length", type=int, default=2048)

    p = sub.add_parser("train", help="Run a JSON training recipe")
    p.add_argument("--config", required=True)
    p.add_argument("--resume", action="store_true")

    p = sub.add_parser("evaluate", help="Measure a checkpoint on a local JSONL dataset")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--task", choices=["gsm8k", "exact", "loss"], default="gsm8k")
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--device", default="auto")
    p.add_argument("--quantization", default="auto")

    p = sub.add_parser("chat", help="Terminal chat with a local checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--quantization", default="auto")
    p.add_argument("--max-new-tokens", type=int, default=512)

    p = sub.add_parser("serve", help="Serve the local API and built chat UI")
    p.add_argument("--host", default="127.0.0.1", help="Default is loopback-only; use 0.0.0.0 only on a trusted network")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--home", help="Override local state directory")

    p = sub.add_parser("smoke", help="Run a tiny synthetic end-to-end plumbing test (not Myst-1B)")
    p.add_argument("--output", default="runs/smoke")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "doctor":
            from myst.hardware import snapshot
            _print(snapshot())
        elif args.command == "init":
            from dataclasses import replace

            from myst.model import MystConfig
            from myst.model.checkpoint import initialize_checkpoint
            from myst.tokenizer import MystTokenizer
            tokenizer = MystTokenizer.load(args.tokenizer)
            config = MystConfig.tiny() if args.preset == "tiny" else MystConfig()
            config = replace(config, vocab_size=tokenizer.vocab_size)
            initialize_checkpoint(args.output, config, tokenizer)
            _print({"status": "untrained", "output": args.output, "parameters": None,
                    "note": "Original initialization; train before expecting useful responses."})
        elif args.command == "tokenizer":
            from myst.data.corpus import read_jsonl, record_text
            from myst.tokenizer import MystTokenizer
            tokenizer = MystTokenizer.train((record_text(r) for r in read_jsonl(args.input)), args.vocab_size)
            tokenizer.save(args.output)
            _print({"vocab_size": tokenizer.vocab_size, "output": args.output})
        elif args.command == "data":
            from myst.data.corpus import collect_github, prepare_corpus, prepare_gsm8k
            if args.data_command == "gsm8k":
                _print(prepare_gsm8k(args.output, args.archive, args.accept_mit))
            elif args.data_command == "github":
                repos = [line.strip() for line in Path(args.repos_file).read_text().splitlines() if line.strip() and not line.startswith("#")]
                _print(collect_github(repos, args.output, args.max_files, args.accept_licenses))
            else:
                _print(prepare_corpus(args.inputs, args.output, args.eval_fraction))
        elif args.command == "tokenize-data":
            from myst.data.dataset import tokenize_pack
            from myst.tokenizer import MystTokenizer
            _print(tokenize_pack(args.input, args.output, MystTokenizer.load(args.tokenizer), args.sequence_length))
        elif args.command == "train":
            from myst.training.config import TrainConfig
            from myst.training.trainer import train
            config = TrainConfig.load(args.config)
            if args.resume:
                config.resume = True
            _print(train(config))
        elif args.command == "evaluate":
            from myst.evaluation import evaluate_to_file
            from myst.inference import ModelRuntime
            runtime = ModelRuntime()
            runtime.load(args.checkpoint, args.device, args.quantization)
            _print(evaluate_to_file(runtime, args.dataset, args.output, task=args.task, limit=args.limit, max_new_tokens=args.max_new_tokens))
        elif args.command == "chat":
            from myst.inference import ModelRuntime
            runtime = ModelRuntime()
            info = runtime.load(args.checkpoint, args.device, args.quantization)
            if info.get("warning"):
                print(f"WARNING: {info['warning']}", file=sys.stderr)
            messages = []
            print("Myst terminal chat. /reset clears context; /quit exits.")
            while True:
                try:
                    text = input("you> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not text:
                    continue
                if text == "/quit":
                    break
                if text == "/reset":
                    messages = []
                    continue
                messages.append({"role": "user", "content": text})
                reply = ""
                print("myst> ", end="", flush=True)
                for event in runtime.generate(messages, max_new_tokens=args.max_new_tokens):
                    if event["event"] == "token":
                        reply = event["text"] if event.get("replace") else reply + event["text"]
                    elif event["event"] == "done":
                        reply = event["text"]
                # Decoders can revise earlier text, including across multiple lines.
                # Terminals cannot portably erase that output, so render one final snapshot.
                print(reply, flush=True)
                messages.append({"role": "assistant", "content": reply})
        elif args.command == "serve":
            import uvicorn

            from myst.server.app import create_app
            uvicorn.run(create_app(args.home), host=args.host, port=args.port, log_level="info")
        elif args.command == "smoke":
            from myst.smoke import run_smoke
            _print(run_smoke(args.output))
        return 0
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
