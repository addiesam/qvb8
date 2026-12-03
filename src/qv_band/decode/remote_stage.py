"""Decoder layers on another machine (design_doc/engine_architecture.md, section 9).

A remote stage runs a contiguous range of decoder layers [a, b) and keeps the cache of those layers. The main
process (embedding, the other layers, final norm, lm_head, drafter, scheduler) is the continuous-batching engine as
on one machine; this module adds the two ends of the link.

Main side, `RemoteStage`:
  - the cache entries of the remote layers are stateless placeholders, so every cache helper of the engine sees them
    as layers without state and works on the local layers only;
  - layer a's forward is replaced by one round trip: hidden states + the layer's inputs + the step layout go out,
    the hidden states after layer b-1 (and the drafter taps that live there) come back. Layers a+1..b-1 pass through;
  - every cache action of the engine on a slot is repeated on the stage: add, drop, crop, snapshot / restore of the
    recurrent state, ring rollback, slot export / import (prefix store). Actions without an answer are queued and
    travel with the next message, in order.

Stage side, `StageHost`: the same engine class, used for its model preparation and its arming; its cache holds
placeholders for the layers it does not own.

Failure rule: a lost or failing stage raises stage_link.StageLost in the engine step, and the requests of that step
fail. A stage that answered with an error (StageFailed, e.g. out of memory) keeps its connection. A lost one is
connected again when the engine is rebuilt after the failed step or, if it is not back by then, at the next request.
The rebuild clears the stage's cache; the next request clears it before its first action.
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import os
import sys
import threading
import weakref

import torch

from qv_band.common.recover import free_memory
from qv_band.run.stage_link import Link, StageFailed, StageLost, accept, listen

_SCALARS = (bool, int, float, str)


def _log(msg: str) -> None:
    print(msg, file=sys.__stdout__, flush=True)


def _localize(past, own) -> None:
    """Keep the cache layers in `own`; every other layer becomes a stateless placeholder."""
    from qv_band.kv.banded_cache import _StatelessLayer
    if type(past).__name__ != "BandedKVCache":
        raise RuntimeError(f"remote stages: cache type {type(past).__name__} is not supported (BandedKVCache only)")
    for i in range(len(past.layers)):
        if i not in own:
            past.layers[i] = _StatelessLayer()


def _pack_kwargs(kw: dict, fields: dict, tensors: dict) -> None:
    """A decoder layer's keyword inputs -> message fields + tensors. The cache object stays behind."""
    scal, tup, none = {}, {}, []
    for k, v in kw.items():
        if k == "past_key_values":
            continue
        if v is None:
            none.append(k)
        elif isinstance(v, torch.Tensor):
            tensors[f"k:{k}"] = v
        elif isinstance(v, _SCALARS):
            scal[k] = v
        elif isinstance(v, (tuple, list)) and all(isinstance(x, torch.Tensor) for x in v):
            tup[k] = len(v)
            for i, x in enumerate(v):
                tensors[f"k:{k}:{i}"] = x
        else:
            raise TypeError(f"remote stage: layer input {k!r} of type {type(v).__name__} cannot cross the link")
    fields["kw"], fields["tup"], fields["none"] = scal, tup, none


def _unpack_kwargs(fields: dict, tensors: dict) -> dict:
    kw = dict(fields["kw"])
    for k in fields["none"]:
        kw[k] = None
    for k, n in fields["tup"].items():
        kw[k] = tuple(tensors[f"k:{k}:{i}"] for i in range(n))
    for name, t in tensors.items():
        if name.startswith("k:") and name.count(":") == 1:
            kw[name[2:]] = t
    return kw


# ---------------------------------------------------------------------------------------------------------------------
# main side
# ---------------------------------------------------------------------------------------------------------------------
class StagedState(list):
    """A slot state (_export_slot_state's list) whose remote layers are kept on their stage under an id."""
    remote: tuple = ()

    def __del__(self):
        for stage, sid in self.remote:
            stage.queue("free", sid)


class RemoteStage:
    def __init__(self, addr: str, a: int, b: int):
        self.addr, self.a, self.b = addr, a, b
        self.layers = range(a, b)
        self.link = None
        self._ops: list = []
        # queue() is also called by StagedState.__del__, on whatever thread the garbage collector runs: without a lock
        # an action appended while call() swapped the list was lost (a lost "free" leaves an exported state on the
        # stage's GPU for good). Re-entrant: a collection can start inside the swap on the same thread.
        self._ops_lock = threading.RLock()
        self._lock = threading.Lock()
        self._next_id = 0
        self._clear_with = None           # (tau, residual) of a reset() that the lost stage has not got yet
        self.calls = self.sent = self.received = 0
        self.wait_s = 0.0
        # The first stage can embed the tokens itself: then their ids are sent, 4 bytes for each, not a hidden state
        # (attach; QV_STAGE_IDS=1). Only for what came out of the embedding unchanged, not for images.
        self.send_ids = False
        self._embedded = (None, None)     # (the embedding's last output, its token ids)

    def note_embedding(self, _module, args, output) -> None:
        self._embedded = (weakref.ref(output), args[0])

    def memory(self) -> list[dict]:
        """The devices of the stage (its memory message), for /health. While a call holds the link: the last report."""
        last = getattr(self, "_memory", [])
        if self.link is None:
            return [{"stage": self.addr, "alive": False}]
        if not self._lock.acquire(timeout=0.2):
            return last
        try:
            f, _ = self.link.call("memory", {"ops": []})
        finally:
            self._lock.release()
        self._memory = [{**d, "stage": self.addr} for d in f["devices"]]
        return self._memory

    def connect(self, model) -> None:
        cfg = model.config.get_text_config(decoder=True)
        self.hello = {"layers": [self.a, self.b], "num_layers": len(model.model.layers),
                      "hidden": cfg.hidden_size, "dtype": str(model.dtype).split(".")[1]}
        self.token = os.environ.get("QV_POOL_TOKEN", "")        # read once: a reconnect uses the same one
        f = self._open()
        self.where = (f.get("machine"), str(f.get("card") or f.get("device")))      # (machine, card) it computes on
        _log(f"[stage] {self.addr}: layers {self.a}..{self.b - 1} of {len(model.model.layers)} "
             f"on {f.get('device')} ({f.get('pack')})")
        if self.send_ids and not f.get("embedding"):
            raise RuntimeError(f"--stage-ids: the stage worker at {self.addr} has no token embedding -- start it with "
                               f"--stage-embedding")
        if os.environ.get("QV_PREFIX_STORE") == "shared" and not f.get("pool"):
            raise RuntimeError(f"--prefix-store shared: the stage worker at {self.addr} has no prefix pool -- start it "
                               f"with --prefix-store shared too (it keeps its layers of every saved prefix)")
        from qv_band.run.start_plan import add_remote_memory
        add_remote_memory(self.memory)                            # /health lists the stage's devices too

    def _open(self) -> dict:
        link = Link.connect(self.addr)
        try:
            f, _ = link.call("hello", {**self.hello, "token": self.token})
        except StageLost:
            link.close()
            raise
        self.link = link
        return f

    def queue(self, name: str, *args) -> None:
        with self._ops_lock:
            self._ops.append([name, *args])

    def call(self, op: str, fields: dict | None = None, tensors: dict | None = None, device=None, after_send=None):
        """Send a message and wait for its reply. Several calls can be on the link at once (slot groups): each sends
        under the send lock and takes a number; replies come in the order of the messages, so each caller reads its
        own when its number is next. after_send(): run once the message is sent, before the reply (the stage gate
        lets the next group send then, so the round trips overlap)."""
        if self.link is None and self._clear_with is None:
            raise StageLost(f"stage {self.addr} is lost (is its worker running?): the next request connects again")
        import time
        rcv = self.__dict__.setdefault("_rcv", threading.Condition())
        with self._lock:
            if self.link is None:         # every action since that reset() is still queued: the stage misses nothing
                self._reconnect()
                self._seq = self._turn = 0
            fields = dict(fields or {})
            with self._ops_lock:
                fields["ops"], self._ops = self._ops, []
            link, t0 = self.link, time.perf_counter()
            sent = link.sent
            seq = self.__dict__.get("_seq", 0)
            self._seq = seq + 1
            try:
                link.send(op, fields, tensors)
            except StageLost:
                link.close()
                self.link = None
                raise
            finally:
                self.sent += link.sent - sent
        try:
            if after_send is not None:
                after_send()
        finally:
            with rcv:
                rcv.wait_for(lambda: self.__dict__.get("_turn", 0) == seq or self.link is not link)
                try:
                    if self.link is not link:
                        raise StageLost(f"stage {self.addr}: the link was lost before this reply")
                    received = link.received
                    try:
                        rop, rf, rt = link.recv(device)
                    except StageLost:
                        link.close()
                        self.link = None
                        raise
                    finally:
                        self.received += link.received - received
                finally:
                    self._turn = seq + 1
                    rcv.notify_all()
        self.calls += 1
        self.wait_s += time.perf_counter() - t0
        if rop == "error":
            raise StageFailed(f"stage {link.peer}: {op!r} failed there: {rf.get('text')}")
        return rf, rt

    # -- engine cache actions ----------------------------------------------------------------------------------------
    def reset(self, tau: float, residual: int) -> None:
        with self._ops_lock:
            self._ops = []
        if self.link is None:
            self._clear_with = (tau, residual)
            try:
                with self._lock:
                    self._reconnect()
            except StageLost as e:         # the engine still builds; the next request tries again
                _log(f"[stage] {self.addr}: not reachable ({e})")
            return
        self.call("reset", {"tau": tau, "residual": residual})

    def connected(self) -> bool:
        """Asked when a request comes and nothing runs. False: the connection is lost, and only a new engine (reset())
        connects again. A worker that was started again has closed it; without this check, the request would be the
        first to notice, and fail. (After a reset() that did not reach the stage, the next call connects.)"""
        with self._lock:
            if self.link is not None and self.link.lost():
                _log(f"[stage] {self.addr}: the connection was closed while nothing ran")
                self.link.close()
                self.link = None
            return self.link is not None or self._clear_with is not None

    def _reconnect(self) -> None:
        self._open()
        tau, residual = self._clear_with
        try:
            self.link.call("reset", {"tau": tau, "residual": residual})
        except StageLost:
            self.link.close()
            self.link = None
            raise
        self._clear_with = None
        _log(f"[stage] {self.addr}: connected again")

    def export(self, bi: int):
        """-> state id on the stage, or None when a layer there cannot be exported."""
        self._next_id += 1
        f, _ = self.call("export", {"bi": bi, "id": self._next_id})
        return self._next_id if f["ok"] else None

    def export_later(self, bi: int) -> int:
        """export, sent with the next message to this stage (it runs before that message's work): the state as it is
        now, for a caller that may not wait for an answer (inside the stage gate). A failed export is found when the id
        is imported or persisted."""
        with self._ops_lock:                         # the threads of several rounds take ids
            self._next_id += 1
            sid = self._next_id
            self._ops.append(["export", bi, sid])
        return sid

    def import_(self, bi: int, sid: int) -> bool:
        return bool(self.call("import", {"bi": bi, "id": sid})[0]["ok"])

    # --prefix-store shared: the stage keeps ITS layers of a saved prefix in its own machine's pool, named by the prefix's
    # token ids (as the main server's pool names its part); neither side depends on the other's process memory.
    def persist(self, sid: int, tokens: list, branch: bool) -> bool:
        """Copy the stage's exported state `sid` into its pool under `tokens`."""
        t = {"tokens": torch.tensor(tokens, dtype=torch.int32)}
        return bool(self.call("persist", {"id": sid, "branch": bool(branch)}, t)[0]["ok"])

    def restore(self, bi: int, tokens: list) -> bool:
        """Load the stage's part of the prefix `tokens` from its pool into slot bi; False when it does not hold it."""
        t = {"tokens": torch.tensor(tokens, dtype=torch.int32)}
        return bool(self.call("restore", {"bi": bi}, t)[0]["ok"])

    def forget(self, tokens: list) -> None:
        """Drop the stage's part of the prefix `tokens` from its pool (another part of the same save failed)."""
        t = {"tokens": torch.tensor(tokens, dtype=torch.int32)}
        self.call("forget", {}, t)

    def has(self, tokens: list) -> bool:
        """True when the stage's pool holds its part of the prefix `tokens` (asked before any stage restores)."""
        t = {"tokens": torch.tensor(tokens, dtype=torch.int32)}
        return bool(self.call("has", {}, t)[0]["ok"])

    def ring_plan(self, bi: int) -> str:
        """"ok" (a rollback is ready for slot bi), "none" (no recurrent layer here) or "fail"."""
        return self.call("ring_plan", {"bi": bi})[0]["plan"]

    # -- the forward -------------------------------------------------------------------------------------------------
    def forward(self, hidden, kw: dict):
        from qv_band.kv import step_ctx
        c = step_ctx.current()
        if c is None:
            raise RuntimeError("remote stage: a forward outside the continuous-batching engine "
                               "(remote stages are served by the scheduler only)")
        caps = sorted(li for li in c.capture_layers if li in self.layers) if c.capture is not None else []
        past = kw.get("past_key_values")
        ring_rows = getattr(past, "_ring_rows", None) if getattr(past, "_ring", None) is not None else None
        fields = {"segs": c.segs, "real_lens": c.real_lens, "cold_rows": c.cold_rows, "caps": caps,
                  "ring_rows": sorted(ring_rows) if ring_rows is not None else None}
        embedded, ids = self._embedded
        if self.send_ids and embedded is not None and embedded() is hidden:
            tensors = {"ids": ids.to(torch.int32)}
        else:
            tensors = {"h": hidden}
        _pack_kwargs(kw, fields, tensors)
        from qv_band.decode import stage_gate as _sg
        _f, t = self.call("forward", fields, tensors, device=hidden.device, after_send=_sg.leave_early(self.a))
        for li in caps:
            c.capture[li] = t[f"cap{li}"].to(c.capture_dev, non_blocking=True)
        return t["h"]


def machine_id() -> str:
    """Names this machine (the same for every process on it): two stages on one machine and card cannot overlap."""
    import socket
    import uuid
    return f"{socket.gethostname()}/{uuid.getnode():x}"


def hardware_id(device) -> str:
    """The physical card of `device` (its UUID where the driver gives one; CUDA_VISIBLE_DEVICES renames cards, the UUID
    does not), else the device's name."""
    try:
        import torch as _t
        d = _t.device(device)
        if d.type == "cuda":
            return str(_t.cuda.get_device_properties(d).uuid)
    except Exception:                                   # noqa: BLE001 - only a name for comparing
        pass
    return str(device)


def attach(model, stages: list) -> None:
    """Route the layers of every stage in `stages` through its link. One call, at load."""
    old_gate = getattr(model, "_qv_stage_gate", None)
    layers = model.model.layers
    if os.environ.get("QV_STAGE_IDS", "0") == "1":
        first = [st for st in stages if st.a == 0]
        if not first:
            raise RuntimeError("--stage-ids: no stage has layer 0")
        first[0].send_ids = True
        model.get_input_embeddings().register_forward_hook(first[0].note_embedding)
        _log(f"[stage] {first[0].addr}: gets token ids (it has the embedding), and hidden states for images")
    taken: set = set()
    for st in stages:
        if not (0 <= st.a < st.b <= len(layers)) or taken & set(st.layers):
            raise RuntimeError(f"stage {st.addr}: layers {st.a}:{st.b} out of range or overlapping another stage")
        if len(layers) - len(taken | set(st.layers)) < 1:
            raise RuntimeError("remote stages: the main machine must keep at least one decoder layer")
        taken |= set(st.layers)
        st.connect(model)
        layers[st.a].forward = (lambda h, _st=st, **kw: _st.forward(h, kw))
        for i in range(st.a + 1, st.b):
            layers[i].forward = (lambda h, **kw: h)
    model._qv_remote_stages = tuple(stages)
    model._qv_remote_layers = frozenset(taken)
    # One stage gate over the local cards and the remote stages (decode/stage_gate.py): slot groups of a decode step
    # follow each other through them, so every machine computes while the others do.
    cuts = {0, len(layers)} | {b for _, b in getattr(old_gate, "stage_layers", ())}
    for st in stages:
        cuts |= {st.a, st.b}
    edges = sorted(cuts)
    from qv_band.decode import stage_gate
    spans = list(zip(edges, edges[1:]))
    gate = stage_gate.install(model, spans)
    # The hardware of each stage: a remote one says where it computes; the local cards are this machine's. Groups
    # overlap only on different hardware, so the number of groups is the number of distinct (machine, card).
    me, local = machine_id(), [str(d) for d in getattr(old_gate, "devices", ())]
    units = set()
    for k, (lo, hi) in enumerate(spans):
        st = next((x for x in stages if x.a == lo), None)
        if st is not None:
            units.add(getattr(st, "where", (st.addr, "?")))
        else:
            span_old = [j for j, (a, b) in enumerate(getattr(old_gate, "stage_layers", ())) if a <= lo < b]
            if span_old and span_old[0] < len(local):
                units.add((me, hardware_id(local[span_old[0]])))
            else:
                p = next(layers[lo].parameters(), None)
                units.add((me, hardware_id(p.device) if p is not None else "local"))
    gate.parallel = len(units)
    gate.machines = len({m for m, _ in units})
    _log(f"[stage] {gate.n} stages in layer order {gate.stage_layers} on {gate.parallel} distinct machine/card"
         + (": slot groups of a step overlap on them" if gate.parallel > 1 else ": one piece of hardware, no slot groups"))


def stage_report(model) -> list[dict]:
    """What went over the link of each remote stage so far. wait_s: waiting for its answers, with its computing."""
    return [{"stage": st.addr, "layers": [st.a, st.b - 1], "connected": st.link is not None, "calls": st.calls,
             "sent_mb": round(st.sent / 1e6, 2), "received_mb": round(st.received / 1e6, 2), "wait_s": round(st.wait_s, 2)}
            for st in getattr(model, "_qv_remote_stages", ())]


def attach_from_env(model) -> bool:
    """QV_STAGES="HOST:PORT=a:b[,HOST:PORT=a:b]" (set by --pipeline HOST:PORT,local). True when stages were attached."""
    raw = (os.environ.get("QV_STAGES", "") or "").strip()
    if not raw:
        return False
    stages = []
    for item in raw.split(","):
        addr, _, rng = item.partition("=")
        a, _, b = rng.partition(":")
        if not (addr and a.isdigit() and b.isdigit()):
            raise RuntimeError(f"QV_STAGES={raw!r}: each stage as HOST:PORT=a:b")
        stages.append(RemoteStage(addr, int(a), int(b)))
    attach(model, stages)
    return True


# ---------------------------------------------------------------------------------------------------------------------
# stage side
# ---------------------------------------------------------------------------------------------------------------------
class StageHost:
    """Runs layers [a, b) of `model` for one main process at a time."""

    def __init__(self, model, tok, a: int, b: int, pack: str = ""):
        from qv_band.decode.spec_decode import ContinuousBatchEngine
        if not (0 <= a < b <= len(model.model.layers)):
            raise RuntimeError(f"stage layers {a}:{b} out of range (the model has {len(model.model.layers)})")
        self.model, self.a, self.b, self.pack = model, a, b, pack
        self.eng = ContinuousBatchEngine(model, tok)          # model preparation + arming, no drafter
        self.dev = next(model.model.layers[a].parameters()).device
        self.tau = self.residual = None
        from qv_band.run.placement import holds_embedding
        self.embed = model.get_input_embeddings() if a == 0 and holds_embedding() else None
        if self.embed is not None and any(p.is_meta for p in self.embed.parameters()):
            raise RuntimeError("--stage-embedding: the token embedding of this model was not loaded")
        # --prefix-store shared on the stage worker: this machine's pool for the stage's layers of saved prefixes
        from qv_band.decode.shared_prefix import store_from_env
        self.pool = store_from_env()
        self.leases = []                      # per slot: pool blobs a restored prefix reads from (released when it goes)
        # QV_POOL_TOKEN (the same as the servers, router and store): a main process must present it in its first
        # message. Without it anyone who reaches the port drives these layers and this machine's prefix pool.
        self.token = os.environ.get("QV_POOL_TOKEN", "")
        self.authed = not self.token
        if not self.token:
            _log("[stage] WARNING: QV_POOL_TOKEN is not set: any host that reaches this port can use the stage")
        self._clear()

    def _clear(self) -> None:
        if self.pool is not None:
            self.pool.release_all()
        self.leases = []
        self.eng.past = None
        self.states, self.snap, self.ring, self.plan = {}, None, None, None

    # -- cache actions ------------------------------------------------------------------------------------------------
    def _past(self):
        if self.eng.past is None:
            from qv_band.decode.spec_decode import _make_banded_cache
            if self.tau is None:
                raise RuntimeError("stage: cache action before reset")
            past = _make_banded_cache(self.model.config, tau=self.tau, residual_length=self.residual)
            _localize(past, range(self.a, self.b))
            self.eng.past = past
        return self.eng.past

    def _op(self, name: str, *args) -> None:
        from qv_band.decode import spec_decode as sd
        past = self._past()
        if name == "add_slot":
            cfg = self.model.config.get_text_config(decoder=True)
            heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
            head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
            like = torch.zeros(1, heads, 0, head_dim, dtype=self.model.dtype, device=self.dev)
            past.add_slot(like, like)
            self.leases.append(None)
            if sd._linear_attention_state_ready(past):
                sd._grow_linear_attention_batch(past)
        elif name == "drop":
            past.drop_slot(args[0])
            if args[0] < len(self.leases):
                held = self.leases.pop(args[0])
                if held and self.pool is not None:
                    self.pool.release(held)
            if sd._linear_attention_state_ready(past):
                sd._drop_linear_attention_batch(past, args[0])
        elif name == "crop":
            past.crop(args[0], slot=args[1])
        elif name == "snapshot":
            self.snap = sd._snapshot_recurrent_state(past)
        elif name == "restore":
            sd._restore_recurrent_state_slot(past, self.snap, args[0])
        elif name == "ring_apply":
            sd._ring_apply(self.plan, args[0], args[1])
        elif name == "free":
            self.states.pop(args[0], None)
        elif name == "export":                       # queued: the state before the message that carries it runs
            self.states[args[1]] = sd._export_slot_state(past, args[0])
        else:
            raise RuntimeError(f"stage: unknown cache action {name!r}")

    # -- messages -----------------------------------------------------------------------------------------------------
    def handle(self, op: str, f: dict, t: dict):
        from qv_band.decode import spec_decode as sd
        if not self.authed:
            import hmac
            if op != "hello" or not hmac.compare_digest(str(f.get("token", "")), self.token):
                raise PermissionError("QV_POOL_TOKEN missing or wrong (set the same token on the main server)")
            self.authed = True
        for o in f.get("ops", ()):
            self._op(*o)
        if op == "forward":
            return self._forward(f, t)
        if op == "reset":
            self._clear()
            self.tau, self.residual = f["tau"], f["residual"]
            qdev.empty_cache()
            return {}, None
        if op == "export":
            st = sd._export_slot_state(self._past(), f["bi"])
            if st is not None:
                self.states[f["id"]] = st
            return {"ok": st is not None}, None
        if op == "import":
            st = self.states.get(f["id"])
            return {"ok": st is not None and bool(sd._import_slot_state(self._past(), f["bi"], st))}, None
        if op == "persist":
            st = self.states.get(f["id"])
            if st is None or self.pool is None:
                return {"ok": False}, None
            return {"ok": bool(self.pool.put(t["tokens"].tolist(), st, None, f["branch"], self.model.dtype))}, None
        if op == "forget":
            toks = t["tokens"].tolist()
            key = self.pool.key_for(len(toks), toks) if self.pool is not None else None
            return {"ok": bool(key is not None and self.pool.drop(key))}, None
        if op == "has":
            toks = t["tokens"].tolist()
            return {"ok": self.pool is not None and self.pool.key_for(len(toks), toks) is not None}, None
        if op == "restore":
            if self.pool is None:
                return {"ok": False}, None
            toks = t["tokens"].tolist()
            key = self.pool.key_for(len(toks), toks)
            got = self.pool.get(key, self.dev, self.model.dtype) if key is not None else None
            if got is None:
                return {"ok": False}, None
            ok = bool(sd._import_slot_state(self._past(), f["bi"], got[0]))
            if ok and f["bi"] < len(self.leases):
                self.leases[f["bi"]] = got[2]
            else:
                self.pool.release(got[2])
            return {"ok": ok}, None
        if op == "memory":
            from qv_band.run.start_plan import local_memory
            return {"devices": local_memory()}, None
        if op == "ring_plan":
            self.plan = sd._ring_plan(self._past(), self.ring, f["bi"]) if self.ring is not None else None
            return {"plan": "fail" if self.plan is None else "ok" if self.plan else "none"}, None
        if op == "hello":
            cfg = self.model.config.get_text_config(decoder=True)
            mine = {"layers": [self.a, self.b], "num_layers": len(self.model.model.layers),
                    "hidden": cfg.hidden_size, "dtype": str(self.model.dtype).split(".")[1]}
            theirs = {k: f.get(k) for k in mine}             # (the token is checked above, never echoed)
            if theirs != mine:
                raise RuntimeError(f"stage and main do not agree: stage {mine}, main {theirs}")
            return {"device": str(self.dev), "pack": self.pack, "pool": self.pool is not None,
                    "embedding": self.embed is not None, "machine": machine_id(),
                    "card": hardware_id(self.dev)}, None
        raise RuntimeError(f"stage: unknown message {op!r}")

    def _forward(self, f: dict, t: dict):
        from qv_band.kv import step_ctx
        past, eng = self._past(), self.eng
        caps = f["caps"]
        if caps:
            eng._step_hooks(caps)
        kw = _unpack_kwargs(f, t)
        h = t["h"] if "h" in t else self.embed(t["ids"].long())      # ids: only to a stage that said it has the embedding
        self.ring = self.plan = None
        if f["ring_rows"] is not None:
            past._ring, past._ring_rows = {}, set(f["ring_rows"])
        try:
            with eng._armed(), step_ctx.active(
                    segs=[tuple(s) for s in f["segs"]] if f["segs"] is not None else None,
                    real_lens=f["real_lens"], cold_rows=f["cold_rows"], capture={} if caps else None,
                    capture_layers=caps, capture_dev=self.dev) as ctx:
                layers = self.model.model.layers
                for i in range(self.a, self.b):
                    h = layers[i](h, past_key_values=past, **kw)
        finally:
            if f["ring_rows"] is not None:
                self.ring, past._ring, past._ring_rows = past._ring, None, None
        out = {"h": h}
        for li in caps:
            out[f"cap{li}"] = ctx.capture[li]
        return {}, out

    def serve(self, port: int, host: str = "0.0.0.0") -> None:
        srv = listen(port, host)
        _log(f"[stage] layers {self.a}..{self.b - 1} on {self.dev}, listening on {host}:{port}")
        while True:
            try:
                link = accept(srv)
            except StageLost as e:
                _log(f"[stage] {e}")
                continue
            _log(f"[stage] main connected from {link.peer}")
            self.authed = not self.token                 # every connection proves itself
            try:
                while True:
                    op, f, t = link.recv(self.dev)
                    try:
                        with torch.no_grad():
                            rf, rt = self.handle(op, f, t)
                    except PermissionError as e:         # not our main process: say so and hang up
                        _log(f"[stage] {link.peer} refused: {e}")
                        link.send("error", {"text": f"PermissionError: {e}"})
                        break
                    except Exception as e:                # the main side raises StageLost with this text
                        import traceback
                        traceback.print_exc(file=sys.__stdout__)
                        free_memory(e)                     # before the answer: the main side may send the next one at once
                        link.send("error", {"text": f"{type(e).__name__}: {e}"})
                        continue
                    link.send("ok", rf, rt)
            except StageLost as e:
                _log(f"[stage] {e}; cache dropped, waiting for a main process")
            finally:
                link.close()
                self._clear()
                qdev.empty_cache()
