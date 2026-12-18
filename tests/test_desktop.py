import json
import os
import sys
from types import ModuleType

import myst.desktop as desktop
import myst.server.app as server_app


def test_headless_smoke_checks_api_ui_and_clean_shutdown(tmp_path, monkeypatch):
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<html><head><title>Myst</title></head><body><div id=\"root\"></div></body></html>")
    monkeypatch.setattr(server_app, "STATIC", static)
    monkeypatch.setitem(sys.modules, "webview", ModuleType("webview"))
    original_home = tmp_path / "original-home"
    monkeypatch.setenv("MYST_HOME", str(original_home))
    report = tmp_path / "reports" / "smoke.json"

    assert desktop.main(["--smoke", "--smoke-report", str(report)]) == 0
    result = json.loads(report.read_text())
    assert result["app"] == "Myst"
    assert result["status"] == "ok"
    assert result["mode"] == "source"
    assert result["health"] == {"status": "ok", "version": "0.1.1"}
    assert result["checks"] == {
        "desktop_imports": "passed",
        "loopback_api": "passed",
        "ui_assets": "passed",
        "clean_shutdown": "passed",
    }
    assert str(original_home) == os.environ["MYST_HOME"]


def test_desktop_bridge_controls_window_state():
    class FakeWindow:
        def __init__(self):
            self.calls = []

        def minimize(self):
            self.calls.append("minimize")

        def maximize(self):
            self.calls.append("maximize")

        def restore(self):
            self.calls.append("restore")

        def destroy(self):
            self.calls.append("destroy")

    window = FakeWindow()
    bridge = desktop.DesktopBridge(window)
    assert bridge.minimize() is True
    assert bridge.toggle_maximize() is True
    assert bridge.toggle_maximize() is True
    assert bridge.close() is True
    assert window.calls == ["minimize", "maximize", "restore", "destroy"]


def test_desktop_window_is_dark_and_frameless(monkeypatch):
    fake_webview = ModuleType("webview")
    window = object()
    captured = {}

    def create_window(*args, **kwargs):
        captured.update(kwargs)
        captured["bridge"] = kwargs["js_api"]
        return window

    fake_webview.create_window = create_window
    fake_webview.start = lambda: captured.setdefault("started", True)
    monkeypatch.setattr(desktop.importlib, "import_module", lambda name: fake_webview)
    monkeypatch.setattr(desktop, "_start_server", lambda: (object(), object(), "http://127.0.0.1:8000"))
    monkeypatch.setattr(desktop, "_wait_for_health", lambda url: {"status": "ok"})
    stopped = []
    monkeypatch.setattr(desktop, "_stop_server", lambda server, thread: stopped.append((server, thread)))

    assert desktop._run_desktop() == 0
    assert captured["frameless"] is True
    assert captured["easy_drag"] is True
    assert captured["background_color"] == "#0B0D10"
    assert captured["bridge"]._window is window
    assert captured["started"] is True
    assert len(stopped) == 1


def test_headless_smoke_reports_startup_failure(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "webview", ModuleType("webview"))
    monkeypatch.delenv("MYST_HOME", raising=False)

    def fail_start():
        raise RuntimeError("synthetic startup failure")

    monkeypatch.setattr(desktop, "_start_server", fail_start)
    report = tmp_path / "failed-smoke.json"
    assert desktop.main(["--smoke", "--smoke-report", str(report)]) == 1
    result = json.loads(report.read_text())
    assert result["status"] == "failed"
    assert "synthetic startup failure" in result["error"]
    assert "MYST_HOME" not in os.environ
