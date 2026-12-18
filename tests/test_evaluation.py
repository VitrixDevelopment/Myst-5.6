import json

import pytest

from myst.evaluation import evaluate, extract_number


def test_extract_number():
    assert extract_number("Reasoning...\n#### 1,234") == "1234"
    assert extract_number("The answer is 42.") == "42"
    assert extract_number("no digits") is None


class FakeRuntime:
    model = object()
    tokenizer = object()
    context = 128
    device = "cpu"
    path = "/fake/checkpoint"
    metadata = {"status": "candidate"}

    def generate(self, messages, **kwargs):
        answers = {"one": "Work\n#### 2", "two": "Work\n#### 4"}
        yield {"event": "done", "text": answers[messages[-1]["content"]]}


def test_evaluation_includes_auditable_predictions(tmp_path):
    dataset = tmp_path / "eval.jsonl"
    rows = [{"question": "one", "answer": "#### 2"}, {"question": "two", "answer": "#### 4"}]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result = evaluate(FakeRuntime(), dataset, task="gsm8k", limit=2, max_new_tokens=4)
    assert result["accuracy"] == 1
    assert result["scored"] == 2
    assert len(result["predictions"]) == 2
    assert all(prediction["correct"] for prediction in result["predictions"])
    with pytest.raises(ValueError, match="limit"):
        evaluate(FakeRuntime(), dataset, limit=0)
