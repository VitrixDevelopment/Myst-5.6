"""A byte-level BPE tokenizer trained only on the approved training split."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|tool|>"]
PAD, BOS, EOS, SYSTEM, USER, ASSISTANT, END, TOOL = range(8)
DEFAULT_SYSTEM = "You are Myst, a local coding and reasoning assistant. Be accurate, concise, and state uncertainty. Never claim unrun checks passed."
CHAT_TEMPLATE = """{{ bos_token }}{% for message in messages %}{% if message['role'] == 'system' %}{{ '<|system|>\\n' + message['content'] + '<|end|>\\n' }}{% elif message['role'] == 'user' %}{{ '<|user|>\\n' + message['content'] + '<|end|>\\n' }}{% elif message['role'] == 'assistant' %}{{ '<|assistant|>\\n' + message['content'] + '<|end|>\\n' }}{% elif message['role'] == 'tool' %}{{ '<|tool|>\\n' + message['content'] + '<|end|>\\n' }}{% else %}{{ raise_exception('Unsupported role') }}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\\n' }}{% endif %}"""


def render_chat(messages: list[dict], add_generation_prompt: bool = True) -> str:
    if not messages:
        raise ValueError("A conversation needs at least one message.")
    parts = ["<bos>"]
    for i, message in enumerate(messages):
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant", "tool") or not isinstance(content, str):
            raise ValueError("Messages require a supported role and string content.")
        if any(token in content for token in SPECIAL_TOKENS):
            raise ValueError("Message content contains a reserved chat token; quote it without the literal control token.")
        if role == "system" and i != 0:
            raise ValueError("The system message must come first.")
        parts.append(f"<|{role}|>\n{content}<|end|>\n")
    if add_generation_prompt:
        if messages[-1]["role"] not in ("user", "tool"):
            raise ValueError("The final message must be from the user or a tool before generation.")
        parts.append("<|assistant|>\n")
    return "".join(parts)


class MystTokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self.backend = tokenizer
        ids = [tokenizer.token_to_id(t) for t in SPECIAL_TOKENS]
        if ids != list(range(8)):
            raise ValueError("Tokenizer has incompatible special token IDs.")

    @property
    def vocab_size(self) -> int:
        return self.backend.get_vocab_size()

    def sha256(self) -> str:
        return hashlib.sha256(self.backend.to_str().encode()).hexdigest()

    def encode(self, text: str) -> list[int]:
        return self.backend.encode(text, add_special_tokens=False).ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return self.backend.decode(list(ids), skip_special_tokens=skip_special_tokens)

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int = 32768, min_frequency: int = 2,
              show_progress: bool = True) -> MystTokenizer:
        tokenizer = Tokenizer(models.BPE())
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size, min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=show_progress,
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return cls(tokenizer)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.backend.save(str(directory / "tokenizer.json"))
        config = {
            "tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 4096,
            "bos_token": "<bos>", "eos_token": "<|end|>", "pad_token": "<pad>",
            "unk_token": None, "clean_up_tokenization_spaces": False,
            "chat_template": CHAT_TEMPLATE,
            "added_tokens_decoder": {str(i): {"content": t, "special": True, "single_word": False,
                                              "lstrip": False, "rstrip": False, "normalized": False}
                                     for i, t in enumerate(SPECIAL_TOKENS)},
        }
        (directory / "tokenizer_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        (directory / "chat_template.jinja").write_text(CHAT_TEMPLATE, encoding="utf-8")
        digest = self.sha256()
        (directory / "tokenizer_manifest.json").write_text(json.dumps({
            "algorithm": "byte-level BPE", "vocab_size": self.vocab_size, "sha256": digest,
            "special_tokens": SPECIAL_TOKENS,
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> MystTokenizer:
        return cls(Tokenizer.from_file(str(Path(directory) / "tokenizer.json")))
