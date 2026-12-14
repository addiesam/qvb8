"""Tensor Parallel over PROCESSES for any BatchTarget: torchrun, one process per card, NCCL all-reduce.

engine/tp_target.TPTarget runs the cards as threads of one process with an all-reduce through a thread barrier: simple,
but the cards' Python share one GIL and that all-reduce cannot sit inside a CUDA graph. Here every card is its own
process (torchrun --nproc-per-node N); the model's tp.all_reduce is NCCL (parallel/group.TPGroup), so a static decode step
(engine/static_decode) captures the whole step -- all-reduces included -- as one graph per card.

    rank 0      the server: engine, HTTP, tokenizer. Its target is ProcTPTarget, the usual BatchTarget surface (+ a
                static stepper); every call is sent to the other ranks first (a small command over a gloo group), then run
                on its own card. Request states stay where they are: rank 0 hands the engine HANDLES, each rank keeps
                its own share of every state under the handle's id (freed on every rank when the engine drops it).
    rank > 0    serve_follower(): receive a command, run it on its card, forever.

A model adapter opts in by building its per-card target with tp=setup(device)'s TPGroup (see models/inkling/adapter.py):

    tp, ctrl = setup(device)
    local = MyTarget(..., tp=tp)
    if tp.rank:  serve_follower(local, ctrl)     # never returns
    return ProcTPTarget(local, tp, ctrl)
The machine-wide shared prefix pool (--prefix-store shared) works through export_state / import_state: every rank
exports its own share of the state and the followers send theirs to rank 0 (gloo, torch.save bytes: any state layout,
loaded on the host), so the pool holds {"ranks": [share of rank 0, share of rank 1, ...]}; an import sends each rank
only its own share and every rank rebuilds the state under the same handle.
"""
from __future__ import annotations
from qv_band.parallel import group
from qv_band.backends import device as qdev

import io
import os
import time
import weakref

import torch
import torch.distributed as dist

from qv_band.common.recover import free_memory
from qv_band.parallel import guard


def setup(device):
    """The NCCL group of the cards (TPGroup) + a gloo group for the commands; call on EVERY rank, same order."""
    from qv_band.parallel.group import init_distributed
    qdev.set_device(torch.device(device))
    tp = init_distributed(device)
    from qv_band.parallel.link_group import LinkGroup
    if isinstance(tp, LinkGroup):
        return tp, LinkCtrl(tp)
    ctrl = DistCtrl(dist.new_group(backend="gloo", timeout=group.PEER_TIMEOUT), tp.rank)      # followers wait here
    return tp, ctrl


class DistCtrl:
    """Rank 0's commands and the followers' answers (python objects) over a gloo group."""

    def __init__(self, group, rank):
        self.group, self.rank = group, rank

    def broadcast(self, objs):
        dist.broadcast_object_list(objs, src=0, group=self.group)

    def gather(self, obj, out):
        dist.gather_object(obj, out, dst=0, group=self.group)

    def scatter(self, out, inp):
        dist.scatter_object_list(out, inp, src=0, group=self.group)


class LinkCtrl:
    """The same over the TP links of QV_TP_XNODE=link (machines with no common torch process group)."""

    def __init__(self, tp):
        self.tp, self.rank, self.world = tp, tp.rank, tp.world

    @staticmethod
    def _t(obj):
        import pickle
        return torch.frombuffer(bytearray(pickle.dumps(obj)), dtype=torch.uint8)

    @staticmethod
    def _o(t):
        import pickle
        return pickle.loads(bytes(t.numpy()))

    def broadcast(self, objs):
        if self.rank == 0:
            for r in range(1, self.world):
                self.tp.links[r].send("ctrl_b", None, {"x": self._t(list(objs))})
        else:
            objs[:] = self._o(self.tp._take(0, "ctrl_b"))

    def gather(self, obj, out):
        if self.rank == 0:
            out[:] = [obj] + [self._o(self.tp._take(r, "ctrl_g")) for r in range(1, self.world)]
        else:
            self.tp.links[0].send("ctrl_g", None, {"x": self._t(obj)})

    def scatter(self, out, inp):
        if self.rank == 0:
            for r in range(1, self.world):
                self.tp.links[r].send("ctrl_s", None, {"x": self._t(inp[r])})
            out[0] = inp[0]
        else:
            out[0] = self._o(self.tp._take(0, "ctrl_s"))


def _cpu(x):
    return x.detach().cpu() if torch.is_tensor(x) else x


def _own(x):
    """x with every tensor in its own HOST storage (a pool entry's tensors are views of ONE arena, in several dtypes,
    which torch.save refuses): tensors copied to host RAM -- a share on the card goes straight to the host, never a
    second copy on the card (a long context's KV would double there) --; dicts, lists, tuples and dataclasses
    (e.g. kv.codec.BandedKV) rebuilt."""
    import dataclasses
    if torch.is_tensor(x):
        return x.detach().to("cpu", copy=True)
    if isinstance(x, dict):
        return {k: _own(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_own(v) for v in x)
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return dataclasses.replace(x, **{f.name: _own(getattr(x, f.name)) for f in dataclasses.fields(x) if f.init})
    return x


def _pack(tree) -> bytes:
    """A rank's state share as bytes (torch.save: tensors inside any object, copied off the card)."""
    b = io.BytesIO()
    torch.save(_own(tree), b)
    return b.getvalue()


def _unpack(data: bytes, device="cpu"):
    return torch.load(io.BytesIO(data), map_location=device, weights_only=False)


class _Handle:
    __slots__ = ("id", "__weakref__")


class ProcTPTarget(torch.nn.Module):
    def __init__(self, local, tp, ctrl):
        super().__init__()
        self.local, self.tp, self.ctrl = local, tp, ctrl
        self.world = tp.world
        self._states, self._next, self._dead = {}, 1, []
        self._sent_at = time.monotonic()
        for k in ("stop_ids", "dtype", "config", "_qv_chat_format", "_qv_eos_ids", "_qv_kv_desc"):
            if hasattr(local, k):
                setattr(self, k, getattr(local, k))
        self.m = getattr(local, "m", None)                   # the engine reads the card from target.m.device
        self.linears = getattr(local, "linears", None)
        self._qv_batch_target = True
        # a drafter plug-in (engine/spec.plugin_step): rank 0 reads its rows (whole after the all-reduce) and drafts
        if hasattr(local, "set_capture"):
            self.set_capture = local.set_capture
            self.captured = lambda h, T: local.captured(self._states[h.id], T)
        if callable(getattr(local, "draft_view", None)):
            self.draft_view = local.draft_view
        if hasattr(local, "static_capture_ok"):
            self.static_capture_ok = local.static_capture_ok

    # -- commands -------------------------------------------------------------------------------------------------
    def _send(self, op, *args):
        dead, self._dead = self._dead, []          # swap FIRST: a handle freed while this message is pickled goes next time
        self.ctrl.broadcast([(op, args, dead)])
        self._sent_at = time.monotonic()

    def idle_beat(self):
        """Called by the scheduler's thread while nothing runs (parallel/group.BEAT_SECONDS)."""
        if time.monotonic() - self._sent_at >= group.BEAT_SECONDS:
            self._send("beat")

    def _handle(self, state):
        h = _Handle()
        h.id, self._next = self._next, self._next + 1
        self._states[h.id] = state
        weakref.finalize(h, self._free, h.id)
        return h

    def _free(self, i):
        self._states.pop(i, None)
        self._dead.append(i)

    def quit(self):
        self._send("quit")

    # -- BatchTarget ---------------------------------------------------------------------------------------------
    def new_state(self):
        self._send("new", self._next)
        with guard.region():
            return self._handle(self.local.new_state())

    def clone_state(self, h):
        self._send("clone", h.id, self._next)
        with guard.region():
            return self._handle(self.local.clone_state(self._states[h.id]))

    def state_nbytes(self, h):
        return self.local.state_nbytes(self._states[h.id]) * self.world

    # -- the machine's shared prefix pool (engine/target_engine, --prefix-store shared) -----------------------------
    def export_state(self, h):
        self._send("export", h.id)
        own, err = None, None
        try:                                              # the followers wait in the gather below: always reach it
            own = self.local.export_state(self._states[h.id])
        except Exception as e:                            # noqa: BLE001
            err = e
        got = [None] * self.world
        self.ctrl.gather(None, got)
        if err is not None:
            raise err
        if any(b is None for b in got[1:]):
            raise RuntimeError("proc-tp export: a follower card could not export its share (see its log)")
        shares = [own] + [_unpack(b) for b in got[1:]]
        if self.canonical_state:                          # one whole, any card count restores it (parallel/shares.py)
            from qv_band.parallel.shares import merge
            return merge(shares)
        return {"ranks": shares}

    @property
    def canonical_state(self):
        return bool(getattr(self.local, "canonical_state", False))

    def import_state(self, tree, device):
        if "ranks" in tree:
            shares = tree["ranks"]
            if len(shares) != self.world:
                raise ValueError(f"a pool entry of {len(shares)} ranks, this target has {self.world}")
        else:                                             # canonical: every card takes its own part of the same tree
            shares = [tree] * self.world
        packed = [None] + [_pack(x) for x in shares[1:]]  # before the command: nothing may fail between it and the scatter
        self._send("import", self._next)
        self.ctrl.scatter([None], packed)
        with guard.region():
            return self._handle(self.local.import_state(shares[0], device))

    def forward(self, rows):
        msg = [(r[0].id, list(r[1]), None if len(r) < 3 or r[2] is None else (list(map(int, r[2][0])), _cpu(r[2][1])))
               for r in rows]
        self._send("fwd", msg)
        with guard.region():
            return self.local.forward([(self._states[r[0].id],) + tuple(r[1:]) for r in rows])

    # -- engine/spec.py protocol: rank 0 drafts (its own drafter), every card verifies and keeps --------------------
    @property
    def spec_propose(self):
        return self._spec_propose if getattr(self.local, "spec_propose", None) is not None else None

    @property
    def spec_max_draft(self):
        return self.local.spec_max_draft

    @property
    def static_verify(self):                         # engine/target_engine: speculative requests may take static slots
        return getattr(self.local, "static_verify", None)

    def _spec_propose(self, rows):
        return self.local.spec_propose([(self._states[h.id], last, sp) for h, last, sp in rows])

    def spec_verify(self, rows):
        self._send("spec_verify", [(h.id, list(toks)) for h, toks in rows])
        with guard.region():
            return self.local.spec_verify([(self._states[h.id], toks) for h, toks in rows])

    def spec_keep(self, rows):
        self._send("spec_keep", [(h.id, int(k)) for h, k in rows])
        with guard.region():
            self.local.spec_keep([(self._states[h.id], k) for h, k in rows])

    # -- static decode: one stepper per card, driven together ----------------------------------------------------
    @property
    def static_stepper(self):
        """Only when the card's own target has static decode (else the engine runs its eager steps)."""
        if not hasattr(self.local, "static_init"):
            raise AttributeError("static_stepper")
        return lambda reserve=None, slots=None, max_len=None: _ProcStepper(self, reserve, slots, max_len)

    def prefill_peak(self, tokens):
        """The largest bytes one prefill of `tokens` tokens takes above what each card holds now (a scratch state)."""
        self._send("peak_reset")
        qdev.synchronize()
        qdev.empty_cache()
        base = qdev.allocated()
        qdev.reset_peak()
        h = self.new_state()
        self.forward([(h, [0] * int(tokens))])
        qdev.synchronize()
        own = qdev.peak() - base
        del h
        self._send("peak")
        got = [None] * self.world
        self.ctrl.gather(None, got)
        qdev.empty_cache()
        return max([own] + [int(x) for x in got[1:]])

    def free_bytes(self):
        """The tightest card's free bytes."""
        self._send("mem")
        qdev.empty_cache()
        got = [None] * self.world
        self.ctrl.gather(None, got)
        return min([qdev.memory()[0]] + [int(x) for x in got[1:]])


class _ProcStepper:
    """engine/static_decode.StaticStepper surface; every card replays its own graph of the same step."""

    def __init__(self, proxy, reserve=None, slots=None, max_len=None):
        from qv_band.engine.static_decode import StaticStepper
        self.p = proxy
        slots = int(slots or os.environ.get("QV_STATIC_SLOTS", "4"))
        max_len = int(max_len or os.environ.get("QV_STATIC_MAX_LEN", "32768"))
        self.local = StaticStepper(proxy.local, slots, max_len, reserve=reserve)
        proxy._send("st_init", self.local.slots, self.local.max_len, self.local.reserve)
        got = [None] * proxy.world
        proxy.ctrl.gather(None, got)
        fits = [(self.local.slots, self.local.max_len)] + [tuple(x) for x in got[1:]]
        agreed = (min(f[0] for f in fits), min(f[1] for f in fits))
        proxy._send("st_size", agreed)
        if agreed[0] == 0:                                # a card has no room at all: every card decodes eagerly
            if hasattr(proxy.local, "static_free"):
                proxy.local.static_free()
            qdev.empty_cache()
            raise RuntimeError("static decode: a follower card has no room for the slots")
        if agreed != (self.local.slots, self.local.max_len):
            if hasattr(proxy.local, "static_free"):
                proxy.local.static_free()
            qdev.empty_cache()
            self.local = StaticStepper(proxy.local, agreed[0], agreed[1], shrink=False, reserve=self.local.reserve)
        self.slots, self.max_len = self.local.slots, self.local.max_len

    @property
    def spec_margin(self):
        return self.local.spec_margin

    def warm(self):
        self.p._send("st_warm")
        with guard.region():
            self.local.warm()

    def close(self):
        self.p._send("st_close")
        self.local.close()
        if getattr(self.p, "_qv_static_stepper", None) is self:
            self.p._qv_static_stepper = None

    def acquire(self):
        return self.local.acquire()

    def release(self, slot):
        self.local.release(slot)

    def release_all(self):
        self.local.release_all()

    def load(self, slot, h):
        self.p._send("st_load", slot, h.id)
        with guard.region():
            self.local.load(slot, self.p._states[h.id])

    def step(self, toks):
        self.p._send("st_step", dict(toks))
        with guard.region():
            return self.local.step(toks)

    def spec(self, rows, drafters=None):
        """StaticStepper.spec with the other cards: they run the measure / verify / commit phases (the all-reduces)
        with rank 0's inputs; the proposal and the plan are rank 0's."""
        L, p = self.local, self.p
        if not L.planner.vcost:
            p._send("sp_measure", min(rows))
            with guard.region():
                L._spec_measure(min(rows))
        order, drafts, dists = L._spec_plan(rows, drafters)  # rank 0 alone: the others wait for a command
        R, inputs = L._spec_rows(order, rows, drafts)
        p._send("sp_verify", R, inputs)
        with guard.region():
            L._spec_load(inputs)
            L._spec_verify(R)
        out, keep = L._spec_accept(order, drafts, inputs, R, rows, dists)
        p._send("sp_commit", keep)
        with guard.region():
            L._spec_commit(keep)
        L._plugin_observe(order, drafts, keep, drafters)     # rank 0's rows (whole after the all-reduce)
        return out


# The commands that compute. Rank 0 runs its part in a region too, one for one: any of them may fail on one card.
_REGION_OPS = frozenset(("new", "clone", "import", "fwd", "st_warm", "st_load", "st_step", "sp_measure", "sp_verify",
                         "sp_commit", "spec_verify", "spec_keep"))


def serve_follower(local, ctrl):
    """Rank > 0: run rank 0's commands on this card until it quits (or dies)."""
    from qv_band.run.start_plan import bind_loaded
    bind_loaded()                          # nothing on this card changes a setting after this
    f = _Follower(local, ctrl)
    while True:
        msg = [None]
        ctrl.broadcast(msg)
        op, args, dead = msg[0]
        for i in dead:
            f.states.pop(i, None)
        if op == "quit":
            return
        if op == "beat":
            continue
        # A failed command failed on every card (parallel/guard): rank 0's scheduler fails that request and serves on,
        # and so does this card.
        try:
            if op in _REGION_OPS:
                got = f.receive(op)
                with guard.region():
                    f.run(op, args, got)
            else:
                f.run(op, args)
        except Exception as e:                          # noqa: BLE001
            print(f"[proc-tp] card {f.rank}: {op} failed: {e!r}", flush=True)
            free_memory(e)


class _Follower:
    """A follower card's side of every command. A command that ends in a collective answers even when its own work
    failed (None / 0), so rank 0 never waits for a card that gave up."""

    def __init__(self, local, ctrl):
        self.local, self.ctrl = local, ctrl
        self.dev = qdev.current_device()
        self.rank = ctrl.rank
        self.states, self.stepper, self.reserve = {}, None, None

    def receive(self, op):
        """What a command brings besides its arguments, taken before its region starts (rank 0 is sending it)."""
        if op != "import":
            return None
        got = [None]
        self.ctrl.scatter(got, None)
        return got[0]

    def run(self, op, args, got=None):
        from qv_band.engine.static_decode import StaticStepper
        local, ctrl, states = self.local, self.ctrl, self.states
        if op == "new":
            states[args[0]] = local.new_state()
        elif op == "clone":
            states[args[1]] = local.clone_state(states[args[0]])
        elif op == "fwd":
            local.forward([(states[i], toks) + (() if vis is None else ((vis[0], vis[1].to(self.dev)),))
                           for i, toks, vis in args[0]])
        elif op == "export":
            try:
                b = _pack(local.export_state(states[args[0]]))
            except Exception as e:                        # noqa: BLE001 -- rank 0 is waiting in the gather
                print(f"[proc-tp] export failed here: {e!r}", flush=True)
                b = None
            ctrl.gather(b, None)
        elif op == "import":
            states[args[0]] = local.import_state(_unpack(got), f"{qdev.KIND}:{self.dev}")
        elif op == "st_init":                             # rank 0's proposal: shrink to what fits here, answer
            try:
                self.stepper = StaticStepper(local, args[0], args[1], reserve=args[2])
                self.reserve = args[2]
                fit = (self.stepper.slots, self.stepper.max_len)
            except Exception as e:                        # noqa: BLE001 -- no size fits (or the init failed): agree on none
                print(f"[proc-tp] static slots: {e!r}", flush=True)
                self.stepper, fit = None, (0, 0)
            ctrl.gather(fit, None)
        elif op == "st_size":                             # the (slots, context) every card agreed on
            n, ml = args[0]
            if self.stepper is None or (self.stepper.slots, self.stepper.max_len) != (n, ml):
                if hasattr(local, "static_free"):
                    local.static_free()
                qdev.empty_cache()
                self.stepper = StaticStepper(local, n, ml, shrink=False, reserve=self.reserve) if n else None
        elif op == "st_warm":
            self.stepper.warm()
        elif op == "st_close":
            self.stepper.close()
            self.stepper = None
        elif op == "peak_reset":
            qdev.synchronize()
            qdev.empty_cache()
            self.peak_base = qdev.allocated()
            qdev.reset_peak()
        elif op == "peak":
            qdev.synchronize()
            ctrl.gather(qdev.peak() - self.peak_base, None)
            qdev.empty_cache()
        elif op == "mem":
            qdev.empty_cache()
            ctrl.gather(qdev.memory()[0], None)
        elif op == "st_load":
            self.stepper.load(args[0], states[args[1]])
        elif op == "st_step":
            self.stepper.step(args[0])
        elif op == "sp_measure":
            self.stepper._spec_measure(args[0])
        elif op == "sp_verify":
            self.stepper._spec_load(args[1])
            self.stepper._spec_verify(args[0])
        elif op == "sp_commit":
            self.stepper._spec_commit(args[0])
        elif op == "spec_verify":                         # rank 0's speculative verify (then "spec_keep")
            local.spec_verify([(states[i], toks) for i, toks in args[0]])
        elif op == "spec_keep":
            local.spec_keep([(states[i], k) for i, k in args[0]])
