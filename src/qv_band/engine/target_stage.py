"""Decoder layers on another machine for a model that runs its own forward (engine/adapter.BatchTarget).

The HF-path stages (decode/remote_stage.py) mirror the engine's cache objects; a BatchTarget keeps its state in its own
objects, so here the MODEL provides a part interface and this file only carries it over the link (run/stage_link.py):

  worker side (the model built with QV_LAYERS_HERE=a:b,only holds layers [a, b) only)
      part_forward(metas, h, ids) -> h     metas[r] = {"sid", "pos", "T", "record", "delta"} (+ "img3_<r>" tensors)
      part_keep(sid, keep)                 a speculative verify's rollback
      part_clone(src, dst) / part_drop(sid)
  main side: StageClient(addr) -- one link, calls in order; StageRef(client, sid) sits in a request's state: cloning
  the state clones it on the worker, dropping the state (garbage) drops it there (sent with the next call).

Requests are named by an id the main side gives (sid); the worker creates a request's state on its first forward.
Access: the same QV_POOL_TOKEN on both machines (checked in the first message); TLS as for every machine link (QV_TLS_*).
"""
from __future__ import annotations

import collections
import hmac
import itertools
import os
import sys
import threading

import torch

from qv_band.run.stage_link import Link, StageLost, accept, listen

_IDS = itertools.count(1)


def _log(msg):
    print(msg, file=sys.__stdout__, flush=True)


class StageClient:
    def __init__(self, addr: str, lo: int, hi: int):
        self.addr, self.lo, self.hi = addr, int(lo), int(hi)
        self.link = None
        self.lock = threading.Lock()
        self.dropped = collections.deque()                # sids to drop on the worker, sent with the next call
        # (a deque: a state freed by the garbage collector in the middle of call() appends safely; nothing is lost)
        self._connect()

    def _connect(self):
        self.link = Link.connect(self.addr)
        self.link.call("hello", {"token": os.environ.get("QV_POOL_TOKEN", ""), "layers": [self.lo, self.hi]})
        _log(f"[stage] connected to {self.addr}: layers {self.lo}..{self.hi - 1} run there")

    def call(self, op, fields=None, tensors=None, device=None):
        with self.lock:
            f = dict(fields or {})
            drop = []
            while self.dropped:
                drop.append(self.dropped.popleft())
            if drop:
                f["drop"] = drop
            try:
                return self.link.call(op, f, tensors, device)
            except StageLost:
                self.link.close()
                self._connect()                           # the request of this step fails; the next one reconnects
                raise

    def forward(self, metas, h, ids, extra=None, device=None):
        t = {"h": h, "ids": ids}
        t.update(extra or {})
        _, out = self.call("fwd", {"rows": metas}, t, device)
        return out["h"]


class StageRef:
    """The worker's part of one request's state: a sid. clone() = a new sid holding a copy there; garbage = drop."""

    def __init__(self, client: StageClient, sid: int | None = None):
        self.client, self.sid = client, sid or next(_IDS)

    def clone(self):
        new = StageRef(self.client)
        self.client.call("clone", {"src": self.sid, "dst": new.sid})
        return new

    def nbytes(self):
        return 0

    def __del__(self):
        try:
            self.client.dropped.append(self.sid)
        except Exception:                                 # noqa: BLE001 -- interpreter shutdown
            pass


class StageHost:
    """Serve a model part (part_* methods) on `port` to one main machine at a time."""

    def __init__(self, part, lo, hi):
        self.part, self.lo, self.hi = part, int(lo), int(hi)

    def serve(self, port: int, host: str = "0.0.0.0"):
        srv = listen(port, host)
        _log(f"[stage] layers {self.lo}..{self.hi - 1} on {host}:{port}, waiting for the main machine")
        while True:
            try:
                link = accept(srv)
            except StageLost as e:
                _log(f"[stage] {e}")
                continue
            try:
                self._session(link)
            except StageLost as e:
                _log(f"[stage] {e}; waiting for the main machine again")
            finally:
                link.close()
                self.part.part_reset()

    def _session(self, link):
        op, f, _ = link.recv()
        token = os.environ.get("QV_POOL_TOKEN", "")
        if op != "hello" or not hmac.compare_digest(str(f.get("token", "")), token):
            link.send("error", {"text": "wrong QV_POOL_TOKEN (set the same one on both machines)"})
            raise StageLost(f"{link.peer}: refused (token)")
        if list(f.get("layers", [])) != [self.lo, self.hi]:
            link.send("error", {"text": f"this stage holds layers {self.lo}:{self.hi}, not {f.get('layers')}"})
            raise StageLost(f"{link.peer}: refused (layers)")
        link.send("ok")
        _log(f"[stage] main machine {link.peer} connected")
        dev = self.part.device
        while True:
            op, f, t = link.recv(dev)
            for sid in f.get("drop", []):
                self.part.part_drop(int(sid))
            try:
                with torch.no_grad():
                    if op == "fwd":
                        h = self.part.part_forward(f["rows"], t["h"], t["ids"], t)
                        link.send("ok", None, {"h": h})
                        continue
                    if op == "keep":
                        self.part.part_keep(int(f["sid"]), int(f["keep"]))
                    elif op == "clone":
                        self.part.part_clone(int(f["src"]), int(f["dst"]))
                    elif op == "drop":
                        pass
                    else:
                        raise ValueError(f"unknown op {op!r}")
                    link.send("ok")
            except StageLost:
                raise
            except Exception as e:                       # noqa: BLE001 -- the main machine fails that request only
                from qv_band.common.recover import free_memory
                free_memory()
                _log(f"[stage] {op} failed: {type(e).__name__}: {e}")
                link.send("error", {"text": f"{type(e).__name__}: {e}"})


def stages_from_env():
    """QV_STAGES ("HOST:PORT=a:b,...", set by --pipeline HOST:PORT,local --pipeline-split s) -> [(addr, a, b)]."""
    raw = (os.environ.get("QV_STAGES") or "").strip()
    out = []
    for part in filter(None, (p.strip() for p in raw.split(","))):
        addr, _, rng = part.rpartition("=")
        a, _, b = rng.partition(":")
        out.append((addr, int(a), int(b)))
    return out
