"""What both servers (llm_server, task_server) do the same way: open the socket, serve until stopped, list the model.

The socket is bound BEFORE the model loads: a port clash found after minutes of loading wastes all of it.
TLS is applied when the deployment sets QV_TLS_* (qv_band common/tls.py).
"""
from __future__ import annotations

import sys
import traceback

from ai_engine.web.base_handler import QVHTTPServer


def bind(host: str, port: int, handler, tag: str) -> QVHTTPServer:
    try:
        httpd = QVHTTPServer((host, port), handler)
    except OSError as exc:
        print(f"[{tag}] cannot bind {host}:{port}: {exc}\n[{tag}] another server is probably already running on that "
              f"port -- stop it, or pass another --port.", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc
    from qv_band.api import tls
    tls.wrap_server(httpd)
    return httpd


def serve(httpd: QVHTTPServer, tag: str, on_stop=None) -> None:
    """Serve until Ctrl-C; on_stop() runs before the socket closes (e.g. stop a scheduler thread)."""
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print(f"\n[{tag}] stopping", flush=True)
    finally:
        if on_stop is not None:
            try:
                on_stop()
            except Exception:
                traceback.print_exc()
        httpd.server_close()


def models_list(model_id: str) -> dict:
    """GET /v1/models, OpenAI-shaped."""
    return {"object": "list", "data": [{"id": model_id, "object": "model", "created": 0, "owned_by": "local"}]}


def announce(tag: str, host: str, port: int, extra: str = "") -> None:
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    print(f"[{tag}] ready: http://{shown}:{port}{extra}", flush=True)
    if host == "0.0.0.0":
        print(f"[{tag}] WARNING: listening on 0.0.0.0 with NO authentication", flush=True)
