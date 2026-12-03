"""A small key-value store over the machine link (run/stage_link), for TP ranks joined by QV_TP_XNODE=link.

The TP guard (parallel/guard.py) needs a store that every rank reaches: set, get, check, wait and add, as torch's
TCPStore offers. Ranks of the link mode may run different torch versions, so this store speaks only our own link
protocol: rank 0 serves it on MASTER_PORT + 1 (QV_TP_GUARD_PORT), every connection presents QV_POOL_TOKEN first, and
TLS is used as for every machine link (QV_TLS_*). Values are bytes; one thread per connection on rank 0.
"""
from __future__ import annotations

import base64
import datetime
import hmac
import os
import threading
import time

from qv_band.run.stage_link import Link, StageLost, accept, listen


def port() -> int:
    return int(os.environ.get("QV_TP_GUARD_PORT") or int(os.environ["MASTER_PORT"]) + 1)


def _token() -> str:
    t = os.environ.get("QV_POOL_TOKEN", "")
    if not t:
        raise RuntimeError("QV_TP_XNODE=link: set the same QV_POOL_TOKEN on every rank")
    return t


class LinkStoreServer:
    """Rank 0: holds the values and answers every rank's connections."""

    def __init__(self, host: str = "0.0.0.0"):
        self.values: dict[str, bytes] = {}
        self.cond = threading.Condition()
        self.srv = listen(port(), host)
        self.srv.listen(64)
        threading.Thread(target=self._accept, daemon=True, name="tp-store").start()

    def _accept(self):
        while True:
            try:
                link = accept(self.srv)
            except StageLost:
                continue
            except OSError:
                return
            threading.Thread(target=self._serve, args=(link,), daemon=True, name="tp-store-conn").start()

    def _serve(self, link: Link):
        try:
            link.sock.settimeout(10.0)
            op, f, _ = link.recv()
            if op != "hello" or not hmac.compare_digest(str(f.get("token", "")).encode(), _token().encode()):
                raise StageLost("refused")
            link.sock.settimeout(None)
            link.send("ok")
            while True:
                op, f, _ = link.recv()
                k = str(f.get("k", ""))
                with self.cond:
                    if op == "set":
                        self.values[k] = base64.b64decode(f["v"])
                        self.cond.notify_all()
                        link.send("ok")
                    elif op == "add":
                        n = int(self.values.get(k, b"0")) + int(f["n"])
                        self.values[k] = str(n).encode()
                        self.cond.notify_all()
                        link.send("ok", {"n": n})
                    elif op == "check":
                        link.send("ok", {"has": all(x in self.values for x in f["keys"])})
                    elif op == "get":                       # waits for the key, as TCPStore.get does
                        end = time.monotonic() + float(f.get("timeout", 300))
                        while k not in self.values and time.monotonic() < end:
                            self.cond.wait(end - time.monotonic())
                        if k in self.values:
                            link.send("ok", {"v": base64.b64encode(self.values[k]).decode()})
                        else:
                            link.send("error", {"text": f"key {k!r} not set in time"})
                    elif op == "wait":
                        end = time.monotonic() + float(f.get("timeout", 300))
                        while not all(x in self.values for x in f["keys"]) and time.monotonic() < end:
                            self.cond.wait(max(0.0, end - time.monotonic()))
                        link.send("ok" if all(x in self.values for x in f["keys"]) else "error",
                                  {"text": "timeout"})
                    elif op == "delete":
                        self.values.pop(k, None)
                        link.send("ok")
                    else:
                        link.send("error", {"text": f"unknown op {op!r}"})
        except (StageLost, OSError, KeyError, ValueError):
            link.close()


class LinkStore:
    """One rank's connection to the store (one per thread that waits: a waiting call blocks its connection)."""

    def __init__(self, addr: str, prefix: str = "", timeout: float = 300.0):
        end = time.time() + timeout
        while True:
            try:
                self.link = Link.connect(addr)
                break
            except StageLost:                        # rank 0 has not started the store yet
                if time.time() > end:
                    raise
                time.sleep(0.5)
        self.link.call("hello", {"token": _token()})
        self.prefix, self.lock = prefix, threading.Lock()

    def _call(self, op, **f):
        with self.lock:
            return self.link.call(op, f)[0]

    def set(self, key: str, value) -> None:
        v = value if isinstance(value, (bytes, bytearray)) else str(value).encode()
        self._call("set", k=self.prefix + key, v=base64.b64encode(bytes(v)).decode())

    def get(self, key: str) -> bytes:
        return base64.b64decode(self._call("get", k=self.prefix + key)["v"])

    def check(self, keys) -> bool:
        return bool(self._call("check", keys=[self.prefix + k for k in keys])["has"])

    def wait(self, keys, timeout: datetime.timedelta | None = None) -> None:
        s = 300.0 if timeout is None else timeout.total_seconds()
        while True:                                  # in pieces: the link's own timeouts stay short
            step = min(s, 3600.0)
            try:
                self._call("wait", keys=[self.prefix + k for k in keys], timeout=step)
                return
            except StageLost as e:
                if "timeout" not in str(e) or s <= step:
                    raise
            s -= step

    def add(self, key: str, n: int) -> int:
        return int(self._call("add", k=self.prefix + key, n=int(n))["n"])

    def delete_key(self, key: str) -> None:
        self._call("delete", k=self.prefix + key)
