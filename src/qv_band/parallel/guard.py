"""Keep the ranks of a TP service in step when one of them fails, so one failed request does not stop the server.

Every rank runs the same commands, and a command makes the same collectives in the same order on every rank. When one
rank fails in the middle (out of memory, for example), the others wait for it in a collective it never joins. Before,
the whole service had to stop. Now:

    with guard.region():          # on EVERY rank, around the same command
        ...compute...

  - every collective of the region is noted in a list just before it starts (TPGroup does it; a graph that holds
    collectives is one entry). This costs a list append;
  - a rank that fails tells the others through the process group's TCP store. They publish their lists;
  - a rank that is behind joins the collectives it missed, with zeros. Nobody is left waiting. The others stop before
    their next collective;
  - at the end of the region the ranks agree (flags in shared memory when they are all on one machine, else one small
    gloo all-reduce; chosen when the group starts). If any rank failed, EVERY rank leaves the
    region with an error (torch.OutOfMemoryError when that was the cause). The caller drops that request's state on
    every rank and serves on.

Only a region is protected. Work outside one (start-up, the command header) must not fail on one rank alone. Inside one,
an error must not be caught and worked around on one rank: let it leave the region. PeerFailed is a BaseException so
that `except Exception` cannot do it by accident.

One group per process is guarded: the whole world, or the cards of one pipeline stage (run/tp_pipe, which also tells the
other machines). Not covered: a rank whose process died, and a card with no room even for the zeros. Both end the
process (EXIT_CODE); the launcher starts the service again. Ranks joined by plain TCP (link_group) have no guard: they
run one command and end, no server uses them.
"""
from __future__ import annotations

import datetime
import json
import mmap
import os
import pickle
import sys
import threading
import time
import weakref

import numpy as np
import torch

from qv_band.backends import device as qdev
from qv_band.common.recover import EXIT_CODE, end_process, free_memory, is_oom      # noqa: F401 (EXIT_CODE: for tests)

WAIT_S = float(os.environ.get("QV_TP_GUARD_WAIT_S", "600"))      # a rank that does not answer for this long is gone
_POLL_S = 0.002


REPORT_S = 2.0                                 # how often a rank publishes its memory


class PeerFailed(BaseException):
    """Another rank failed in this region. Only Guard raises and catches it."""


_guard: "Guard | None" = None


def current() -> "Guard | None":
    return _guard


def in_region() -> bool:
    return _guard is not None and _guard.depth > 0


class _NoRegion:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NO_REGION = _NoRegion()


def region():
    """The guarded region of this process's ranks (nothing to guard with one rank)."""
    return _guard if _guard is not None else _NO_REGION


def note(group, kind: str, y: torch.Tensor | None = None, arg: int = 0) -> None:
    """A collective of `group` (None: the whole world) starts now. Its buffers must be allocated already."""
    g = _guard
    if g is None or group is not g.group:
        return
    graph = qdev.captured_graph()
    if graph is not None:                          # recorded, not run: its replay is the collective
        graph.collectives = True
        return
    if g.depth:
        g.add((kind, None if y is None else (tuple(y.shape), y.dtype), arg))


def install(tp, device, ctrl=None, name: str = "world") -> "Guard | None":
    """Guard the ranks of `tp`. Call on each of them, right after the process group was made. When they are only part
    of the world: ctrl is a gloo group of the same ranks (every rank of the world takes part in making it), and `name`
    differs from the other guarded groups'."""
    global _guard
    if tp.world > 1 and _guard is None:
        _guard = Guard(tp, device, ctrl, name)
        qdev.graph_captured, qdev.graph_replays = _guard.captured, _guard.replays
    return _guard


def stop(text: str) -> None:
    """The ranks cannot get back in step: end this process, with the reason."""
    end_process(f"[tp-guard] {text}")


class Guard:
    def __init__(self, tp, device, ctrl=None, name="world"):
        import torch.distributed as dist
        self.tp, self.rank, self.world, self.device = tp, tp.rank, tp.world, torch.device(device)
        self.group, self.name = tp.group, name
        self.link = ctrl == "link"                 # QV_TP_XNODE=link: no torch process group; a store over the link
        if self.link:
            from qv_band.parallel.link_store import LinkStoreServer
            self.ctrl, self.flags = None, None
            self.store_server = LinkStoreServer() if self.rank == 0 else None
            self._agree = self._agree_store
        else:
            from qv_band.parallel import group
            self.ctrl = dist.new_group(backend="gloo", timeout=group.PEER_TIMEOUT) if ctrl is None else ctrl
            self.flags = self._shared_flags()
            self._agree = self._agree_gloo if self.flags is None else self._agree_shared
        self.flag = torch.zeros(1, dtype=torch.int32)
        self.depth = 0
        self.epoch = 0                             # regions entered: the same number on every rank
        self.log, self.final = [], False           # this region's collectives; final: no more will follow
        self.fails = 0                             # failed regions behind us: the same number on every rank
        self.alert = None                          # the epoch in which a rank failed
        self.points = 0                            # captured graphs in this region
        self.graphs = weakref.WeakValueDictionary()      # number -> graph that holds collectives
        self.next_graph = 0
        self.store = self._connect()
        threading.Thread(target=self._watch, args=(self._connect(),), daemon=True, name="tp-guard").start()
        self._read_lock, self._read_store = threading.Lock(), self._connect()
        if self.rank:
            threading.Thread(target=self._report, args=(self._connect(),), daemon=True, name="tp-memory").start()

    def _connect(self):
        """A connection of its own to the process group's store: a waiting thread must not block the other users."""
        if self.link:
            from qv_band.parallel import link_store
            return link_store.LinkStore(f"{os.environ['MASTER_ADDR']}:{link_store.port()}", f"qv_tp_guard/{self.name}/")
        import torch.distributed as dist
        tcp = dist.TCPStore(os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"]), is_master=False,
                            timeout=datetime.timedelta(seconds=300))
        return dist.PrefixStore(f"qv_tp_guard/{self.name}", tcp)

    # -- the region ---------------------------------------------------------------------------------------------------
    def __enter__(self):
        self.depth += 1
        if self.depth == 1:
            self.log, self.final, self.points = [], False, 0      # before the epoch: _watch reads them by epoch
            self.epoch += 1
        return self

    def __exit__(self, et, e, tb):
        if self.depth > 1:                         # a region inside a region is part of it
            self.depth -= 1
            return False
        if et is not None and issubclass(et, (KeyboardInterrupt, SystemExit, GeneratorExit)):
            self.depth = 0
            return False
        try:
            if e is None:
                self.final = True
                if not self._agree(0):
                    self.depth = 0
                    return False
                err = self._error()                # a rank failed after its last collective
            else:
                err = self._fail(e)
        except BaseException as x:                 # noqa: BLE001 -- no way back in step
            stop(f"card {self.rank}: {type(x).__name__}: {x} (while recovering from {e!r})")
        self.depth, self.alert = 0, None
        self.fails += 1                            # _watch waits for the next failure
        if e is not None and not isinstance(e, PeerFailed):
            return False                           # this rank's own error, with its traceback
        raise err from None

    def add(self, entry) -> None:
        if self.alert == self.epoch:
            raise PeerFailed()
        self.log.append(entry)

    # -- a failure ----------------------------------------------------------------------------------------------------
    def _fail(self, e):
        n = self.fails
        if not isinstance(e, PeerFailed):
            text = f"{type(e).__name__}: {e}"[:600]
            self.store.set(f"err/{n}/{self.rank}", pickle.dumps((is_oom(e), text)))
            print(f"[tp-guard] card {self.rank} failed in this request ({text}); the cards get back in step and "
                  f"serve on", file=sys.__stdout__, flush=True)
        self.store.set(f"fail/{n}", str(self.epoch))
        free_memory(e)                             # room for the zeros of the collectives still to join
        self.final = True
        self._drain(n)
        qdev.synchronize(self.device)
        self._agree(1)
        return self._error()

    def _drain(self, n: int) -> None:
        """Join every collective another rank started and this one did not, until no rank will start one."""
        done, end = len(self.log), time.monotonic() + WAIT_S
        keys = [f"log/{n}/{r}" for r in range(self.world)]
        while True:
            got = [pickle.loads(self.store.get(k)) if self.store.check([k]) else ((), False) for k in keys]
            most = max((log for log, _ in got), key=len)
            if len(most) > done:
                for entry in most[done:]:
                    self._join(entry)
                done, end = len(most), time.monotonic() + WAIT_S
            elif all(final for _, final in got):
                return
            elif time.monotonic() > end:
                raise RuntimeError(f"cards {[r for r, g in enumerate(got) if not g[1]]} do not answer")
            else:
                time.sleep(_POLL_S)

    def _join(self, entry) -> None:
        kind, spec, arg = entry
        if kind == "graph":
            graph = self.graphs.get(arg)
            if graph is None:
                raise RuntimeError(f"graph {arg} does not exist on this card")
            graph.run()
        elif kind == "barrier":
            self.tp.run_collective("barrier", None, 0)
        else:
            self.tp.run_collective(kind, torch.zeros(spec[0], dtype=spec[1], device=self.device), arg)

    def _shared_flags(self):
        """[2, world] int64 shared by the ranks when they are all on this machine, else None."""
        import torch.distributed as dist
        size, path, flags = 16 * self.world, [None], None
        if self.rank == 0 and os.path.isdir("/dev/shm"):
            path = [f"/dev/shm/qv_tp_guard_{os.getpid()}_{time.time_ns()}"]
            with open(path[0], "wb") as f:
                f.write(bytes(size))
        dist.broadcast_object_list(path, src=dist.get_global_rank(self.ctrl, 0), group=self.ctrl)
        try:
            with open(path[0], "r+b") as f:
                flags = np.frombuffer(mmap.mmap(f.fileno(), size), np.int64).reshape(2, self.world)
        except (OSError, TypeError, ValueError):          # another machine, or no /dev/shm
            pass
        have = [None] * self.world
        dist.all_gather_object(have, flags is not None, group=self.ctrl)
        if self.rank == 0 and path[0]:
            os.unlink(path[0])                            # the mappings stay
        return flags if all(have) else None

    def _agree_shared(self, failed: int) -> int:
        """Two rows, used in turn: a rank that is already in the next region cannot overwrite what a slower one still
        has to read. One aligned number holds the region and the result."""
        row, want, n = self.flags[self.epoch & 1], 2 * self.epoch, 0
        row[self.rank] = want + failed
        while row.min() < want:
            n += 1
            time.sleep(0 if n < 500 else 1e-4)
        return int((row & 1).any())

    def _agree_store(self, failed: int) -> int:
        """The agreement through the store (link mode): every rank counts itself in; a failed one also marks the epoch."""
        e = self.epoch
        if failed:
            self.store.set(f"agree/{e}/failed", "1")
        self.store.add(f"agree/{e}/n", 1)
        end = time.monotonic() + WAIT_S
        while self.store.add(f"agree/{e}/n", 0) < self.world:
            if time.monotonic() > end:
                stop(f"card {self.rank}: the other cards did not end the request")
            time.sleep(_POLL_S)
        out = int(self.store.check([f"agree/{e}/failed"]))
        if self.rank == 0 and e > 2:                   # every rank is past epoch e - 2
            for k in (f"agree/{e - 2}/n", f"agree/{e - 2}/failed"):
                self.store.delete_key(k)
        return out

    def _agree_gloo(self, failed: int) -> int:
        import torch.distributed as dist
        self.flag.fill_(failed)
        dist.all_reduce(self.flag, op=dist.ReduceOp.MAX, group=self.ctrl)
        return int(self.flag)

    def _error(self) -> BaseException:
        """What the failing ranks reported (every rank wrote its error before the agreement)."""
        oom, texts = False, []
        for r in range(self.world):
            k = f"err/{self.fails}/{r}"
            if self.store.check([k]):
                o, t = pickle.loads(self.store.get(k))
                oom |= o
                texts.append(f"card {r}: {t}")
        return (torch.OutOfMemoryError if oom else RuntimeError)("; ".join(texts) or "a card failed")

    # -- the memory of every rank, for /health ----------------------------------------------------------------------------
    def _report(self, store) -> None:
        """Thread on every rank but 0: publish this rank's memory. No collective and no command is involved."""
        from qv_band.run.start_plan import local_memory
        while True:
            try:
                store.set(f"memory/{self.rank}", json.dumps([time.time(), local_memory()]))
            except Exception:                      # noqa: BLE001 -- the store is gone: the service is ending
                return
            time.sleep(REPORT_S)

    def all_ranks(self, mine: list[dict]) -> list[dict]:
        """`mine` (this rank's devices) and the last report of every other rank. One that has not reported yet, or
        cannot be read, is left out: asking never fails and never waits for a rank."""
        out = [{**d, "rank": self.rank, "age_s": 0.0} for d in mine]
        with self._read_lock:
            for r in range(self.world):
                try:
                    if r == self.rank or not self._read_store.check([f"memory/{r}"]):
                        continue
                    at, theirs = json.loads(self._read_store.get(f"memory/{r}"))
                except Exception:                  # noqa: BLE001
                    continue
                out += [{**d, "rank": r, "age_s": round(max(0.0, time.time() - at), 1)} for d in theirs]
        return sorted(out, key=lambda d: d["rank"])

    def _watch(self, store) -> None:
        """Thread: wait for a failure, then publish this rank's list until the failure is settled."""
        n = 0
        while True:
            try:
                store.wait([f"fail/{n}"], datetime.timedelta(days=3650))
                epoch = int(store.get(f"fail/{n}"))
                self.alert = epoch
                sent = None
                while self.fails == n:
                    if self.epoch == epoch:
                        final, log = self.final, list(self.log)      # in this order: a final list is complete
                        if sent != (len(log), final):
                            store.set(f"log/{n}/{self.rank}", pickle.dumps((log, final)))
                            sent = (len(log), final)
                    time.sleep(_POLL_S)
            except Exception:                      # noqa: BLE001 -- the store is gone: the service is ending
                return
            n += 1

    # -- graphs that hold collectives (called by the step graph, backends/<hardware>/graph.py) --------------------------
    def captured(self, graph) -> None:
        """Every rank captured this graph, or none keeps it. Its number is the same on every rank."""
        if self.depth:
            self.points += 1
            key, end = f"graph/{self.epoch}/{self.points}", time.monotonic() + WAIT_S
            self.store.add(key, 1)
            while self.store.add(key, 0) < self.world:
                if self.alert == self.epoch:
                    raise PeerFailed()
                if time.monotonic() > end:
                    stop(f"card {self.rank}: the other cards did not capture the same graph")
                time.sleep(_POLL_S)
        graph.number = self.next_graph
        self.graphs[graph.number] = graph
        self.next_graph += 1

    def replays(self, graph) -> None:
        if self.depth:
            self.add(("graph", None, graph.number))
