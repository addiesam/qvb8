"""Tensor Parallel for any BatchTarget (engine/adapter.py): one target per card, run together as ONE target.

A model adapter builds one BatchTarget per card, each holding its share of the weights and calling
tp.all_reduce(...) (parallel/threads.ThreadTP over a Hub: one Python thread per card, the cards' partial sums added in
the same order on every card) where its row-parallel outputs meet. TPTarget gives the engine the usual BatchTarget
surface, so engine/target_engine.TargetBatchEngine (continuous batching, prefix reuse, the shared prefix pool) serves
a TP model unchanged:

    state           one per card (each card's K/V heads), as a list
    forward(rows)   every card runs the same rows at once (its own states); card 0's logits are returned
    export/import   {"tp": [card 0's tree, card 1's tree, ...]}: a TP prefix restores only into the same split
    engine/spec.py  card 0 drafts (spec_propose); spec_verify runs on every card at once; spec_keep on every card

Every card computes the same logits (the replicated head after the last all-reduce), so card 0's are the answer.
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import os
import threading

import torch




class TPTarget(torch.nn.Module):
    def __init__(self, ranks: list, devices: list, hub):
        super().__init__()
        self.ranks = torch.nn.ModuleList(ranks) if all(isinstance(r, torch.nn.Module) for r in ranks) else None
        self._ranks = list(ranks)
        self.devices = [torch.device(d) for d in devices]
        self.hub = hub
        self.world = len(self._ranks)
        r0 = self._ranks[0]
        self.stop_ids = set(getattr(r0, "stop_ids", ()) or ())
        self.dtype = getattr(r0, "dtype", None)
        self.config = getattr(r0, "config", None)
        self._qv_batch_target = True
        if getattr(r0, "spec_propose", None) is not None:   # engine/spec.py protocol: card 0 drafts
            self.spec_propose = lambda rows: r0.spec_propose([(st[0], last, sp) for st, last, sp in rows])
            self.spec_max_draft = r0.spec_max_draft
        if hasattr(r0, "spec_verify"):                       # every card verifies (its own drafter, or a plug-in's)
            self.spec_verify, self.spec_keep = self._spec_verify, self._spec_keep
        if hasattr(r0, "set_capture"):                       # a drafter plug-in reads card 0's rows (whole after the
            self.set_capture = r0.set_capture                # all-reduce), drafts there; the other cards only verify
            self.captured = lambda st, T: r0.captured(st[0], T)
        if callable(getattr(r0, "draft_view", None)):
            self.draft_view = r0.draft_view

    def prefill_peak(self, tokens):
        """The largest bytes one prefill of `tokens` tokens takes above what each card holds now (a scratch state)."""
        base = []
        for d in self.devices:
            qdev.synchronize(d)
            qdev.empty_cache()
            base.append(qdev.allocated(d))
            qdev.reset_peak(d)
        st = self.new_state()
        self.forward([(st, [0] * int(tokens))])
        peak = max(qdev.peak(d) - b for d, b in zip(self.devices, base))
        del st
        qdev.empty_cache()
        return int(peak)

    def free_bytes(self):
        qdev.empty_cache()
        return min(qdev.memory(d)[0] for d in self.devices)

    def _parallel(self, work):
        """work(r) on every card at once (one thread per card: their all-reduces meet) -> card 0's result."""
        outs, errs = [None] * self.world, [None] * self.world

        def run(r):
            try:
                qdev.set_device(self.devices[r])
                outs[r] = work(r)
                qdev.current_stream(self.devices[r]).synchronize()
            except BaseException as e:                                   # noqa: BLE001
                errs[r] = e
                self.hub.bar.abort()                                     # the others leave their all-reduce
        ths = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(1, self.world)]
        for t in ths:
            t.start()
        run(0)
        for t in ths:
            t.join()
        if any(e is not None for e in errs):
            self.hub.reset()
            real = [e for e in errs if e is not None and not isinstance(e, threading.BrokenBarrierError)]
            raise (real or [e for e in errs if e is not None])[0]
        return outs[0]

    @torch.no_grad()
    def _spec_verify(self, rows):
        return self._parallel(lambda r: self._ranks[r].spec_verify([(st[r], toks) for st, toks in rows]))

    def _spec_keep(self, rows):
        for r, rk in enumerate(self._ranks):
            rk.spec_keep([(st[r], k) for st, k in rows])

    # -- state: one per card -----------------------------------------------------------------------
    def new_state(self):
        return [r.new_state() for r in self._ranks]

    def clone_state(self, state):
        return [r.clone_state(s) for r, s in zip(self._ranks, state)]

    def state_nbytes(self, state):
        return sum(r.state_nbytes(s) for r, s in zip(self._ranks, state))

    @property
    def canonical_state(self):
        return bool(getattr(self._ranks[0], "canonical_state", False))

    def export_state(self, state):
        shares = [r.export_state(s) for r, s in zip(self._ranks, state)]
        if self.canonical_state:                          # one whole, any card count restores it (parallel/shares.py)
            from qv_band.parallel.shares import merge
            return merge(shares)
        return {"tp": shares}

    def import_state(self, tree, device=None):
        if "tp" not in tree:
            return [r.import_state(tree, d) for r, d in zip(self._ranks, self.devices)]
        parts = tree["tp"]
        if len(parts) != self.world:
            raise ValueError(f"a prefix saved over {len(parts)} cards cannot restore over {self.world}")
        return [r.import_state(t, d) for r, t, d in zip(self._ranks, parts, self.devices)]

    # -- forward: every card at once -----------------------------------------------------------------
    @torch.no_grad()
    def forward(self, rows):
        outs, errs = [None] * self.world, [None] * self.world
        # image features: through host memory once (a card-to-card copy made on another card's stream read zeros on the V100:
        # the source was not finished yet; .cpu() waits for it) -- every card then copies its own
        rows = [(row[0], row[1], (row[2][0], row[2][1].detach().cpu())) if len(row) > 2 and row[2] is not None else row
                for row in rows]


        def run(r):
            try:
                qdev.set_device(self.devices[r])
                dev = self.devices[r]
                outs[r] = self._ranks[r].forward([(row[0][r], row[1]) + (
                    ((row[2][0], row[2][1].to(dev)),) if len(row) > 2 and row[2] is not None else ())
                    for row in rows])
                qdev.current_stream(self.devices[r]).synchronize()
            except BaseException as e:                                   # noqa: BLE001
                errs[r] = e
                self.hub.bar.abort()                                     # the others leave their all-reduce

        ths = [threading.Thread(target=run, args=(r,), daemon=True) for r in range(1, self.world)]
        for t in ths:
            t.start()
        run(0)
        for t in ths:
            t.join()
        if any(e is not None for e in errs):
            self.hub.reset()
            real = [e for e in errs if e is not None and not isinstance(e, threading.BrokenBarrierError)]
            raise (real or [e for e in errs if e is not None])[0]
        return outs[0]
