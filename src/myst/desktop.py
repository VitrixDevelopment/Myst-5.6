"""Native Windows desktop shell using the OS webview; no Electron download."""

from __future__ import annotations

import socket
import threading
import time
import urllib.request


def main() -> int:
    try:
        import uvicorn
        import webview
    except ImportError as exc:
        raise SystemExit("Desktop dependencies missing. Install: pip install .[desktop]") from exc
    from myst.server.app import create_app

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            with urllib.request.urlopen(url + "/api/health", timeout=0.5):
                break
        except OSError:
            time.sleep(0.1)
    else:
        raise SystemExit("Local Myst server did not start.")
    webview.create_window("Myst", url, width=1280, height=860, min_size=(900, 640),
                          background_color="#0B0D10")
    try:
        webview.start()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
