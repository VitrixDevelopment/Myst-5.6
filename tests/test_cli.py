import builtins

from myst.cli import main


def test_cli_chat_renders_decoder_replacements_as_one_final_snapshot(monkeypatch, capsys):
    class FakeRuntime:
        def load(self, *args, **kwargs):
            return {}

        def generate(self, *args, **kwargs):
            yield {"event": "token", "text": "hel", "replace": False}
            yield {"event": "token", "text": "hello", "replace": True}
            yield {"event": "token", "text": " world", "replace": False}
            yield {"event": "done", "text": "hello world"}

    answers = iter(["hello", "/quit"])
    monkeypatch.setattr("myst.inference.ModelRuntime", FakeRuntime)
    monkeypatch.setattr(builtins, "input", lambda prompt: next(answers))

    assert main(["chat", "--checkpoint", "unused"]) == 0
    captured = capsys.readouterr()
    assert captured.out == (
        "Myst terminal chat. /reset clears context; /quit exits.\n"
        "myst> hello world\n"
    )
    assert captured.err == ""
