"""Explicitly initiated public-data collection with recorded provenance.

This is a starter curriculum, not a claim that a few thousand examples can
pretrain a competent 1B model. Scale the code mixture deliberately and audit it.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from myst.model.checkpoint import write_json_atomic
from myst.tokenizer import render_chat

ALLOWED_LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"}
CODE_EXTENSIONS = {".py", ".js", ".ts", ".tsx", ".jsx", ".rs", ".go", ".java", ".c", ".h", ".cpp", ".hpp", ".cs", ".md"}
EXCLUDED = re.compile(r"(^|/)(node_modules|vendor|dist|build|third_party|testdata|fixtures)(/|$)|\.min\.|\.lock$|humaneval|mbpp|gsm8k|bigbench", re.I)
SECRET = re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{20,}\b")
GSM8K_URL = "https://codeload.github.com/openai/grade-school-math/tar.gz/refs/heads/master"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: str | Path):
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{number}: expected an object")
            yield value


def record_text(record: dict) -> str:
    if isinstance(record.get("text"), str):
        return record["text"]
    if isinstance(record.get("messages"), list):
        return render_chat(record["messages"], add_generation_prompt=False)
    raise ValueError("Each record needs text or messages.")


def write_jsonl(path: Path, records) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
    return count


def _github_request(url: str, raw: bool = False):
    headers = {"User-Agent": "Myst-curriculum/0.1", "Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if raw:
        headers["Accept"] = "application/vnd.github.raw+json"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            data = response.read(2_000_001)
            if len(data) > 2_000_000:
                raise ValueError("GitHub response exceeds collection limit.")
            return data if raw else json.loads(data)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"GitHub returned {exc.code}. Check the repository, rate limit, or GITHUB_TOKEN.") from exc


def collect_github(repos: list[str], output: str | Path, max_files: int = 200,
                   accept_licenses: bool = False) -> dict:
    if not accept_licenses:
        raise ValueError("Review source licenses, then pass accept_licenses=True.")
    output = Path(output)
    records, sources = [], []
    seen: set[str] = set()
    for repo in repos:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo):
            raise ValueError(f"Invalid owner/repository: {repo}")
        base = f"https://api.github.com/repos/{repo}"
        license_info = _github_request(base + "/license")
        spdx = (license_info.get("license") or {}).get("spdx_id")
        if spdx not in ALLOWED_LICENSES:
            raise ValueError(f"{repo}: license {spdx!r} is not in the allowlist; refusing collection.")
        commit = _github_request(base + "/commits/HEAD")["sha"]
        tree = _github_request(base + f"/git/trees/{commit}?recursive=1")
        if tree.get("truncated"):
            raise RuntimeError(f"{repo}: tree truncated; use a smaller repository or explicit file list.")
        count = 0
        for item in tree["tree"]:
            path = item["path"]
            if item["type"] != "blob" or Path(path).suffix not in CODE_EXTENSIONS or EXCLUDED.search(path):
                continue
            if not 32 <= item.get("size", 0) <= 200_000 or count >= max_files:
                continue
            try:
                text = _github_request(base + f"/contents/{urllib.parse.quote(path)}?ref={commit}", raw=True).decode("utf-8")
            except (UnicodeDecodeError, RuntimeError):
                continue
            if SECRET.search(text):
                continue
            digest = sha256_bytes(text.encode())
            if digest in seen:
                continue
            seen.add(digest)
            records.append({"text": text, "source": f"https://github.com/{repo}/blob/{commit}/{path}",
                            "license": spdx, "sha256": digest, "kind": "code"})
            count += 1
        sources.append({"repository": repo, "commit": commit, "license": spdx, "files": count,
                        "license_url": license_info.get("html_url")})
    total = write_jsonl(output / "code.jsonl", records)
    manifest = {"sources": sources, "records": total, "accept_licenses": True,
                "limitations": "Repository-level license detection is not a per-file legal audit. Review before redistribution."}
    write_json_atomic(output / "code.provenance.json", manifest)
    return manifest


def prepare_gsm8k(output: str | Path, archive: str | Path | None = None,
                  accept_mit: bool = False) -> dict:
    if not accept_mit:
        raise ValueError("Review the MIT license, then pass accept_mit=True.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if archive is None:
        with urllib.request.urlopen(GSM8K_URL, timeout=90) as response:
            data = response.read(30_000_000)
        if len(data) >= 30_000_000:
            raise ValueError("GSM8K archive exceeded expected size.")
    else:
        data = Path(archive).read_bytes()
    train, test, license_text = [], [], None
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as bundle:
        for member in bundle.getmembers():
            suffix = member.name.split("/", 1)[-1]
            if not member.isfile() or member.size > 20_000_000:
                continue
            if suffix == "LICENSE":
                license_text = bundle.extractfile(member).read().decode()
            if suffix not in ("grade_school_math/data/train.jsonl", "grade_school_math/data/test.jsonl"):
                continue
            content = bundle.extractfile(member).read().decode()
            destination = train if suffix.endswith("/train.jsonl") else test
            for line in content.splitlines():
                if line.strip():
                    item = json.loads(line)
                    answer = re.sub(r"<<.*?>>", "", item["answer"])
                    destination.append({"question": item["question"], "answer": answer})
    if not train or not test or not license_text or "MIT" not in license_text:
        raise ValueError("Archive did not contain the expected GSM8K splits and MIT license.")
    (output / "GSM8K-LICENSE.txt").write_text(license_text, encoding="utf-8")
    sft = [{"messages": [{"role": "user", "content": r["question"]},
                         {"role": "assistant", "content": r["answer"]}],
            "source": "openai/grade-school-math:train", "license": "MIT",
            "sha256": sha256_bytes(r["question"].encode())} for r in train]
    write_jsonl(output / "gsm8k_train.jsonl", sft)
    def heldout():
        for r in test:
            answer = r["answer"].split("####")[-1].strip().replace(",", "")
            yield {"prompt": r["question"], "answer": answer, "task": "gsm8k", "license": "MIT"}
    write_jsonl(output / "gsm8k_eval.jsonl", heldout())
    manifest = {"source": GSM8K_URL, "sha256": sha256_bytes(data), "license": "MIT",
                "train": len(train), "heldout": len(test), "test_used_for_training": False}
    write_json_atomic(output / "gsm8k.provenance.json", manifest)
    return manifest


def prepare_corpus(inputs: list[str | Path], output: str | Path, eval_fraction: float = 0.05) -> dict:
    if not 0.01 <= eval_fraction <= 0.5:
        raise ValueError("eval_fraction must be between 0.01 and 0.5.")
    output = Path(output)
    seen, splits, licenses, skipped = set(), {"train": [], "eval": []}, Counter(), Counter()
    threshold = round(eval_fraction * 1_000_000)
    for path in inputs:
        for record in read_jsonl(path):
            text = record_text(record)
            if not text.strip() or len(text) > 2_000_000:
                skipped["empty_or_oversized"] += 1
                continue
            if SECRET.search(text):
                skipped["possible_secret"] += 1
                continue
            if not record.get("license") or not record.get("source"):
                skipped["missing_provenance"] += 1
                continue
            digest = sha256_bytes(text.encode())
            if digest in seen:
                skipped["duplicate"] += 1
                continue
            seen.add(digest)
            record["sha256"] = digest
            bucket = int(digest[:8], 16) % 1_000_000
            split = "eval" if bucket < threshold else "train"
            splits[split].append(record)
            licenses[record["license"]] += 1
    if not splits["train"] or not splits["eval"]:
        raise ValueError("Corpus must yield nonempty train and evaluation splits.")
    counts = {name: write_jsonl(output / f"{name}.jsonl", rows) for name, rows in splits.items()}
    manifest = {"counts": counts, "licenses": dict(licenses), "skipped": dict(skipped),
                "split": "SHA-256 document hash; exact duplicates removed", "created_at": time.time(),
                "inputs": [{"path": str(p), "sha256": sha256_bytes(Path(p).read_bytes())} for p in inputs],
                "limitations": "Exact deduplication is not benchmark decontamination. Audit sources and near duplicates."}
    write_json_atomic(output / "manifest.json", manifest)
    return manifest
