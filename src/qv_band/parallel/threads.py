"""Tensor parallel inside ONE process: one thread per card. The process version is parallel/group.TPGroup.

Hub holds the cards and their collectives; ThreadTP is one card of a Hub with the TPGroup interface. Copies between
cards go through host memory on boards whose card-to-card copies are corrupt (peer_ok, xcopy)."""
from __future__ import annotations

import os
import threading
import time

import torch

from qv_band.backends import device as qdev
from qv_band.parallel.group import split_even, split_weighted

VIA_HOST = os.environ.get("QV_TP_DIT_VIA_HOST", "auto")

_PEER = {}


def peer_ok(a, b) -> bool:
    """Card-to-card copies a -> b give the right bytes (they do not on every board: some PCIe switches corrupt peer
    copies). Checked once per pair; QV_TP_DIT_VIA_HOST=1 / 0 forces the answer."""
    a, b = torch.device(a), torch.device(b)
    if a == b or a.type != "cuda" or b.type != "cuda":
        return True
    if VIA_HOST in ("0", "1"):
        return VIA_HOST == "0"
    k = (a.index, b.index)
    if k not in _PEER:
        x = torch.randn(1 << 22, device=a)
        ok = torch.equal(x.cpu(), x.to(b).cpu())
        x2 = torch.randn(1 << 22, device=b)
        ok = ok and torch.equal(x2.cpu(), x2.to(a).cpu())
        _PEER[k] = _PEER[(b.index, a.index)] = ok
        if not ok:
            print(f"[tp-dit] card-to-card copies {a} <-> {b} are corrupt on this board: copies go through host memory",
                  flush=True)
    return _PEER[k]


def xcopy(t: torch.Tensor, dev) -> torch.Tensor:
    """t on card `dev`, correct on every board (through host memory where card-to-card copies are corrupt)."""
    dev = torch.device("cpu" if dev == "ref" else dev)        # "ref": a share still in its file keeps its bias on the host
    if t.device == dev:
        return t
    if t.device.type == "cuda" and dev.type == "cuda" and not peer_ok(t.device, dev):
        return t.cpu().to(dev)
    return t.to(dev)


class Hub:
    """The cards of one transformer and their all-reduce (threads; one thread per card)."""

    def __init__(self, devices):
        self.devs = [torch.device(d) for d in devices]
        self.world = len(self.devs)
        self.bar = threading.Barrier(self.world)
        self.slot = [None] * self.world
        self.ev = [None] * self.world
        self.via_host = any(not peer_ok(a, b) for a in self.devs for b in self.devs)
        self.pinned = [{} for _ in self.devs]             # per card: pinned host staging buffers by (shape, dtype)
        self.n_reduce = 0
        self.prof = os.environ.get("QV_TP_PROF") == "1"      # QV_TP_PROF=1: seconds in all-reduce (total / waiting at the barrier) per card
        self.t_all = [0.0] * self.world
        self.t_wait = [0.0] * self.world

    def reset(self) -> None:
        """After a failed call: a usable barrier, and nothing kept of what the cards handed each other."""
        self.bar.reset()
        self.slot, self.ev = [None] * self.world, [None] * self.world

    def _stage(self, r, y):
        k = (tuple(y.shape), y.dtype)
        b = self.pinned[r].get(k)
        if b is None:
            b = self.pinned[r][k] = torch.empty(y.shape, dtype=y.dtype, pin_memory=True)
        return b

    def all_reduce(self, y: torch.Tensor, r: int) -> torch.Tensor:
        dev = y.device
        st = qdev.current_stream(dev)
        if self.prof:
            t0 = time.perf_counter()
            st.synchronize()                              # the card's own work up to here is NOT the reduce: separate it
            t1 = time.perf_counter()
            self.t_comp = getattr(self, "t_comp", [0.0] * self.world)
            self.t_comp[r] += t1 - t0
        if self.via_host:                                 # my partial -> pinned host memory, the others' from there
            hb = self._stage(r, y)
            hb.copy_(y, non_blocking=True)
            st.synchronize()
            self.slot[r] = hb
        else:
            self.slot[r] = y
            e = qdev.Event()
            e.record(st)
            self.ev[r] = e
        if self.prof:
            tw = time.perf_counter()
        self.bar.wait()
        if self.prof:
            self.t_wait[r] += time.perf_counter() - tw
        acc = None
        for j in range(self.world):                       # the same order on every card: identical sums
            t = y if j == r else self.slot[j]
            if j != r:
                if self.via_host:
                    t = t.to(dev, non_blocking=True)
                else:
                    self.ev[j].synchronize()
                    t = t.to(dev) if t.device != dev else t
            acc = t.float() if acc is None else acc + t.float()
        st.synchronize()                                  # the others' tensors are read: they may go now
        self.bar.wait()
        if r == 0:
            self.n_reduce += 1
        if self.prof:
            self.t_all[r] += time.perf_counter() - t1
        return acc.to(y.dtype)

    def all_gather(self, y, r):
        """Concatenate every card's y along the last dim, in card order (exact: no arithmetic)."""
        dev = y.device
        st = qdev.current_stream(dev)
        if self.via_host:
            hb = self._stage(r, y)
            hb.copy_(y, non_blocking=True)
            st.synchronize()
            self.slot[r] = hb
        else:
            self.slot[r] = y
            e = qdev.Event()
            e.record(st)
            self.ev[r] = e
        self.bar.wait()
        parts = []
        for j in range(self.world):
            t = y if j == r else self.slot[j]
            if j != r:
                if self.via_host:
                    t = t.to(dev, non_blocking=True)
                else:
                    self.ev[j].synchronize()
                    t = t.to(dev) if t.device != dev else t
            parts.append(t)
        out = torch.cat(parts, -1)
        st.synchronize()
        self.bar.wait()
        return out


class ThreadTP:
    """The TPGroup interface (rank, world, all_reduce) for one card of a Hub."""

    def __init__(self, hub: Hub, rank: int, weights=None):
        self.hub, self.rank, self.world, self.group = hub, rank, hub.world, None
        self.weights = weights                         # share of every split per card (None: even)

    def split(self, n, unit=1):
        if self.weights is None:
            return split_even(n, self.world, self.rank, unit)
        return split_weighted(n, self.weights, self.rank, unit)

    graphable = False

    def all_reduce(self, y):
        return self.hub.all_reduce(y, self.rank)

    def all_gather_last(self, y, full=None):
        return self.hub.all_gather(y, self.rank)


def run_on_cards(fns, devs, hub, args, kw, prepare=None, label=None):
    """Run fns[r](*args, **kw) on every card at once (one thread per card, card 0 on this thread) and return card 0's
    result. The arguments are moved to each other card first; prepare(r, args, kw) -> (args, kw) may change them
    further (per-card caches). Grad and inference mode follow the caller. An error on any card breaks the hub's barrier
    so the others stop too; the first error that is not that breakage is raised, after the hub is reset. label: print
    each card's error with its traceback under this name."""
    from qv_band.run.tp_dit import _tree_to
    world = len(fns)
    outs, errs = [None] * world, [None] * world
    grad, inf = torch.is_grad_enabled(), torch.is_inference_mode_enabled()

    def run(r):
        try:
            qdev.set_device(devs[r])
            with torch.inference_mode(inf), torch.set_grad_enabled(grad):
                a, k = (args, kw) if r == 0 else (_tree_to(args, devs[r]), _tree_to(kw, devs[r]))
                if prepare is not None:
                    a, k = prepare(r, a, k)
                outs[r] = fns[r](*a, **k)
                qdev.current_stream(devs[r]).synchronize()
        except BaseException as e:                              # noqa: BLE001
            if label and not isinstance(e, threading.BrokenBarrierError):
                import traceback
                print(f"[{label}] card {r}: {type(e).__name__}: {e}\n" + "".join(traceback.format_tb(e.__traceback__)[-4:]),
                      flush=True)
            errs[r] = e
            hub.bar.abort()

    ths = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(1, world)]
    for t in ths:
        t.start()
    run(0)
    for t in ths:
        t.join()
    if any(e is not None for e in errs):
        hub.reset()
        real = [e for e in errs if e is not None and not isinstance(e, threading.BrokenBarrierError)]
        raise real[0] if real else next(e for e in errs if e is not None)
    return outs[0]
