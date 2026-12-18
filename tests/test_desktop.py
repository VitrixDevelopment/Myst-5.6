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
    assert result["health"] == {"status": "ok", "version": "0.1.0"}
    assert result["checks"] == {
        "desktop_imports": "passed",
        "loopback_api": "passed",
        "ui_assets": "passed",
        "clean_shutdown": "passed",
    }
    assert str(original_home) == os.environ["MYST_HOME"]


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
