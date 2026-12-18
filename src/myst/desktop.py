"""Native desktop shell and headless packaged-application smoke checks."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import socket
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path


def _start_server():
    import uvicorn

    from myst.server.app import create_app

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, name="myst-desktop-server", daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{port}"


def _stop_server(server, thread) -> None:
    server.should_exit = True
    thread.join(timeout=5)
    if thread.is_alive():
        raise RuntimeError("Local Myst server did not stop cleanly.")


def _wait_for_health(url: str) -> dict:
    last_error = None
    for _ in range(100):
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=0.5) as response:
                health = json.load(response)
            if health.get("status") == "ok" and health.get("local") is True:
                return health
        except (OSError, ValueError) as exc:
            last_error = exc
        time.sleep(0.1)
    raise RuntimeError(f"Local Myst server did not start: {last_error}")


def _run_smoke(report_path: Path | None) -> int:
    """Exercise packaged imports, loopback API and UI without creating a window."""

    result = {"app": "Myst", "status": "failed", "checks": {}, "mode": "source"}
    previous_home = os.environ.get("MYST_HOME")
    server = None
    thread = None
    try:
        result["mode"] = "packaged" if getattr(sys, "frozen", False) else "source"
        importlib.import_module("webview")
        result["checks"]["desktop_imports"] = "passed"
        with tempfile.TemporaryDirectory(prefix="myst-smoke-") as home:
            os.environ["MYST_HOME"] = home
            server, thread, url = _start_server()
            health = _wait_for_health(url)
            result["checks"]["loopback_api"] = "passed"
            result["health"] = {"status": health.get("status"), "version": health.get("version")}
            with urllib.request.urlopen(url + "/", timeout=5) as response:
                html = response.read().decode("utf-8")
            if "<title>Myst</title>" not in html or 'id="root"' not in html:
                raise RuntimeError("The packaged Myst UI entry point is missing or invalid.")
            result["checks"]["ui_assets"] = "passed"
            result["status"] = "ok"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if server is not None and thread is not None:
            try:
                _stop_server(server, thread)
                result["checks"]["clean_shutdown"] = "passed"
            except Exception as exc:
                result["status"] = "failed"
                result["error"] = f"{type(exc).__name__}: {exc}"
        if previous_home is None:
            os.environ.pop("MYST_HOME", None)
        else:
            os.environ["MYST_HOME"] = previous_home
        if report_path is not None:
            try:
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            except Exception as exc:
                result["status"] = "failed"
                result["error"] = f"Smoke report could not be written: {type(exc).__name__}: {exc}"
    return 0 if result["status"] == "ok" else 1


class DesktopBridge:
    """Small native window API exposed only to the local Myst webview."""

    def __init__(self, window=None):
        self._window = window
        self._maximized = False

    def attach(self, window) -> None:
        self._window = window

    def minimize(self) -> bool:
        self._window.minimize()
        return True

    def toggle_maximize(self) -> bool:
        if self._maximized:
            self._window.restore()
        else:
            self._window.maximize()
        self._maximized = not self._maximized
        return True

    def close(self) -> bool:
        self._window.destroy()
        return True


def _run_desktop() -> int:
    try:
        webview = importlib.import_module("webview")
    except ImportError as exc:
        raise SystemExit("Desktop dependencies missing. Install: pip install .[desktop]") from exc
    server, thread, url = _start_server()
    try:
        _wait_for_health(url)
        bridge = DesktopBridge()
        window = webview.create_window(
            "Myst", url, width=1280, height=860, min_size=(900, 640),
            background_color="#0B0D10", frameless=True, easy_drag=True, js_api=bridge,
        )
        bridge.attach(window)
        webview.start()
    finally:
        _stop_server(server, thread)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="Myst", description="Myst local-first AI workbench")
    parser.add_argument("--smoke", action="store_true", help="Check packaged startup without opening a window.")
    parser.add_argument("--smoke-report", type=Path, help="Write the --smoke result as JSON.")
    args = parser.parse_args(argv)
    if args.smoke_report is not None and not args.smoke:
        parser.error("--smoke-report requires --smoke")
    if args.smoke:
        return _run_smoke(args.smoke_report)
    return _run_desktop()


if __name__ == "__main__":
    raise SystemExit(main())
