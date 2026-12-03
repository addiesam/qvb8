"""Stage gates for overlapped prefill over N cards (pipeline placement, run/placement.py).

Each prefill round ("chunk") runs the model's own forward in its own thread, holding a ticket (its round number).
The pipeline hooks (run_inference._install_pipeline_hooks) call enter(stage, ticket) before the first layer of a card
and leave(stage, ticket) after its last layer. A card admits rounds strictly in ticket order, so every layer sees
round c before round c + 1 -- the KV evolves exactly as in a sequential loop and the result is identical -- while
round c + 1 can run on card i as soon as round c has moved on to card i + 1.

leave() first runs the callback registered for (stage, ticket), if any: a prefix checkpoint snapshots THAT card's
layers there, the only moment they hold exactly the state after round `ticket`.
A forward without a ticket (every other caller) is never gated.
"""
from __future__ import annotations

import threading
from contextlib import contextmanager

_TLS = threading.local()


def ticket():
    return getattr(_TLS, "ticket", None)


@contextmanager
def as_ticket(t: int):
    prev = getattr(_TLS, "ticket", None)
    _TLS.ticket = t
    try:
        yield
    finally:
        _TLS.ticket = prev


class StageGate:
    def __init__(self, n_stages: int, stage_layers: list[tuple[int, int]]):
        self.n = n_stages
        self.stage_layers = stage_layers           # [(first layer, end layer)] per card
        self._cv = threading.Condition()
        self._next = [0] * n_stages
        self._issued = 0
        self.on_leave: dict = {}                   # (stage, ticket) -> callable, run inside leave()
        self.inert = False                         # replaced by a gate over more stages (install): its hooks pass
        self.parallel = n_stages                   # distinct hardware among the stages: the most slot groups
        self.devices: list = []                    # the card of each stage, where known (pipeline placement)
        self.machines = 1                          # machines among the stages (remote_stage.attach)

    def new_run(self, n_rounds: int) -> int:
        """Reserve tickets for n_rounds rounds; every card expects the first of them next. Returns the first."""
        with self._cv:
            t0 = self._issued
            self._issued += n_rounds
            self._next = [t0] * self.n
            self._cv.notify_all()
            return t0

    def issue(self) -> int:
        """The next ticket, for a forward that follows the ones in flight (slot groups): unlike new_run, the stages
        keep their place, so every forward passes every stage in issue order."""
        with self._cv:
            t = self._issued
            self._issued += 1
            return t

    def enter(self, s: int, t: int) -> None:
        if self.inert:
            return
        with self._cv:
            self._cv.wait_for(lambda: self._next[s] == t)

    def leave(self, s: int, t: int) -> None:
        if self.inert:
            return
        cb = self.on_leave.pop((s, t), None)
        try:
            if cb is not None:
                cb()
        finally:
            with self._cv:
                self._next[s] = t + 1
                self._cv.notify_all()

    def release(self, t: int) -> None:
        """A round that failed (or is skipped after an earlier failure) still passes every card it has not left, so
        later rounds never wait for a turn that is never given."""
        for s in range(self.n):
            with self._cv:
                pending = self._next[s] <= t
            if pending:
                self.enter(s, t)
                self.on_leave.pop((s, t), None)
                with self._cv:
                    self._next[s] = t + 1
                    self._cv.notify_all()


_GATE = [None]                                     # the installed gate (install), for leave_early


def leave_early(first_layer: int):
    """For a remote stage's forward: a function that leaves its span right after the message is sent (the stage
    takes messages in order, so the next group may send at once; its reply is read in order). None without a ticket."""
    gate, t = _GATE[0], ticket()
    if gate is None or t is None:
        return None
    k = next((k for k, (lo, _hi) in enumerate(gate.stage_layers) if lo == first_layer), None)
    if k is None:
        return None

    def go():
        _TLS.left = (k, t)
        gate.leave(k, t)
    return go


def install(model, spans: list[tuple[int, int]]) -> StageGate:
    """One gate over every stage of a model in layer order: each local card's layers and each remote stage
    (decode/remote_stage.py). spans: [(first layer, end layer)], covering the layers in order. The first layer of a
    span enters its turn, its last layer leaves it; only a forward that holds a ticket is gated. A gate installed
    before (the cards of a pipeline placement) is made inert: this one includes its spans."""
    layers = model.model.layers
    old = getattr(model, "_qv_stage_gate", None)
    if isinstance(old, StageGate):
        old.inert = True
    gate = StageGate(len(spans), list(spans))
    starts = {lo: k for k, (lo, hi) in enumerate(spans)}       # layer -> the stage it enters
    ends = {hi - 1: k for k, (lo, hi) in enumerate(spans)}     # layer -> the stage it leaves
    for i in sorted(set(starts) | set(ends)):
        orig = layers[i].forward

        def fwd(*a, _orig=orig, _in=starts.get(i), _out=ends.get(i), **kw):
            t = ticket()
            if t is not None and _in is not None:
                gate.enter(_in, t)
            out = _orig(*a, **kw)
            if t is not None and _out is not None:
                if getattr(_TLS, "left", None) == (_out, t):       # left when its message was sent (leave_early)
                    _TLS.left = None
                else:
                    gate.leave(_out, t)
            return out
        layers[i].forward = fwd
    model._qv_stage_gate = gate
    _GATE[0] = gate
    return gate
