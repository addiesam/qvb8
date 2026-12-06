"""THE one prefill progress line of every engine path (HF scheduler, hybrid, Tensor Parallel, engine-owned models):

    [prefill] #3:1536/100023 #4:512/900 2% (thread=batch-scheduler) -- 2048 tok in 12.3s (167 tok/s)

items = [(request id, tokens prefilled, tokens of its prompt)] (a reused prefix counts as prefilled); `tok` and the
tok/s are what THIS call prefilled. Written to the real stdout (a streaming caller swaps sys.stdout for a shim that
treats every write as model text). A path never formats its own line: it makes a PrefillMeter and calls tick() / done().
"""
from __future__ import annotations

import sys
import threading
import time


def line(items, tok: int, dt: float, final: bool = False, note: str = "") -> str:
    parts = " ".join(f"#{r}:{d}/{n}" for r, d, n in items)
    tot_d, tot_n = sum(d for _, d, _ in items), sum(n for _, _, n in items)
    pct = 100 if final else min(99, int(100 * tot_d / max(tot_n, 1)))
    head = f"[prefill] {parts} {'done' if final else str(pct) + '%'} (thread={threading.current_thread().name})"
    return f"{head} -- {tok} tok in {dt:.1f}s ({tok / max(dt, 1e-9):.0f} tok/s){note}"


class PrefillMeter:
    """Throttled progress of one prefill call: tick() at most every `every` seconds, done() once at the end."""

    def __init__(self, every: float = 2.0):
        self.t0 = time.time()
        self.last = self.t0
        self.every = every

    def tick(self, items, tok: int, force: bool = False) -> None:
        now = time.time()
        if force or now - self.last >= self.every:
            print(line(items, tok, now - self.t0), file=sys.__stdout__, flush=True)
            self.last = now

    def done(self, items, tok: int, note: str = "") -> None:
        print(line(items, tok, time.time() - self.t0, final=True, note=note), file=sys.__stdout__, flush=True)
