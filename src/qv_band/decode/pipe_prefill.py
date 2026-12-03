"""Overlapped chunked prefill over several cards, for one request without the scheduler (layers spread over the cards by
run/placement.py). The scheduler has its own (decode/stage_gate.py).

Sequential chunked prefill leaves all cards but one idle: each card runs its layers for a chunk while the others wait.
Here each chunk runs in its own worker thread and passes through one ordered stage per card:

    stage 0: embed + the first card's layers    ...    last stage: the last card's layers

A stage admits chunks strictly in order, so every layer still sees chunk c before chunk c + 1 -- the KV / recurrent
state evolves exactly as in the sequential loop (same kernels, same order per layer) and the result is identical. What
changes is only that a card can start chunk c + 1 while the next ones still work on chunk c.

The stages must never wait on each other's card, or the overlap is lost:
  * rotary cos/sin and positions for the whole run are computed once up
    front, before any chunk is in flight, and sliced per chunk; the
    embedding is looked up in host RAM (a cross-card copy through host
    memory mid-run would synchronise the source card's whole queue,
    including the other chunks' work);
  * the hidden state between two stages is copied on a side stream after an
    event, not on the default stream.

Requires the fused qvb8 attention path (it ignores the attention mask, so no
mask -- whose size depends on the cache length -- has to be built while other
chunks are mid-flight). The caller runs the first chunk(s) sequentially
until the fused path is active and the last chunk sequentially for logits.
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import torch

from qv_band.common.xfer import to_device

_DBG = os.environ.get("QV_PIPE_DEBUG") == "1"
_INFLIGHT = int(os.environ.get("QV_PIPE_INFLIGHT", "0"))          # chunks in flight; 0: one for each card


class _Stage:
    """Admits chunk tickets strictly in order."""

    def __init__(self, first: int):
        self._cv = threading.Condition()
        self._next = first

    def enter(self, c: int) -> None:
        with self._cv:
            self._cv.wait_for(lambda: self._next == c)

    def leave(self, c: int) -> None:
        with self._cv:
            self._next = c + 1
            self._cv.notify_all()


class PipePrefill:
    """Per-model helper, built once (holds the workers and their staging buffers)."""

    def __init__(self, model, devices, bounds):
        """devices: the card of each stage. bounds: the first layer of every stage but the first."""
        lm = model.model
        self.lm = lm
        self.devs = [torch.device(d) for d in devices]
        self.layers = list(lm.layers[: lm.config.num_hidden_layers])
        self.cuts = [0, *bounds, len(self.layers)]
        if len(self.devs) < 2 or len(bounds) != len(self.devs) - 1:
            raise ValueError(f"overlapped prefill: {len(self.devs)} cards and splits {list(bounds)}")
        self.main = self.devs[-1]
        self.rotary = lm.rotary_emb
        self.copy_streams = [qdev.Stream(device=d) for d in self.devs[:-1]]
        self.inflight = _INFLIGHT or len(self.devs)
        self.pool = ThreadPoolExecutor(max_workers=self.inflight, thread_name_prefix="pipe-prefill")
        self._bufs = {}
        self._fail = False

    def _host_buf(self, h):
        """The pinned buffer between two stages, reused: one per worker thread (one chunk each), sized for the largest
        chunk seen (no cudaHostAlloc per chunk)."""
        need = h.numel()
        key = threading.get_ident()
        b, ev = self._bufs.get(key, (None, None))
        if ev is not None:
            ev.synchronize()              # its last H2D (to the next card) has finished
        if b is None or b.numel() < need or b.dtype != h.dtype:
            b = torch.empty(need, dtype=h.dtype, pin_memory=True)
        self._bufs[key] = (b, None)
        return b[:need].view(h.shape)

    def _tables(self, h_like, p_lo: int, p_hi: int):
        """Rotary cos/sin + text positions for [p_lo, p_hi), computed ONCE on
        the main card by the model's own rotary module (before any chunk is in
        flight) and copied to the other cards: per-chunk slices then match the
        sequential path exactly and no stage touches another card."""
        pid = torch.arange(p_lo, p_hi, device=self.main).view(1, 1, -1).expand(4, 1, -1)
        cos, sin = self.rotary(h_like, pid[1:])
        main = (cos, sin, pid[0])
        return {d: main if d == self.main else tuple(to_device(t, d) for t in main) for d in self.devs}

    @staticmethod
    def _pos(tab, a: int, b: int):
        cos, sin, tp = tab
        return (cos[:, a:b], sin[:, a:b]), tp[:, a:b]

    def _run_layers(self, h, lo, hi, pe, tpid, past, capture, feats):
        for i in range(lo, hi):
            h = self.layers[i](h, position_embeddings=pe, attention_mask=None,
                               position_ids=tpid, past_key_values=past, use_cache=True)
            if i in capture:
                feats[i] = h
        return h

    def _chunk(self, c, ids, p0, past, capture, stages, tabs, off):
        """One chunk through all stages. On ANY failure (here or in an earlier
        chunk) the chunk still passes through every stage in order without
        work, so later chunks never wait forever on a turn that is never
        given; the caller re-raises the first error."""
        left = [0]                               # stages this chunk has left
        try:
            if self._fail:
                raise RuntimeError("overlapped prefill: an earlier chunk failed")
            return self._chunk_work(c, ids, p0, past, capture, stages, tabs, off, left)
        except BaseException:
            self._fail = True
            raise
        finally:
            for stage in stages[left[0]:]:
                stage.enter(c)
                stage.leave(c)

    def _embed(self, ids):
        """The chunk's embeddings on the first card, looked up BEFORE its turn there: the host-RAM lookup decodes rows
        on the CPU (~0.15 s per 1024 tokens) and would otherwise hold that card idle at the start of every chunk; here
        it overlaps the previous chunk's work. The H2D copy writes a fresh tensor, so its position in the card's queue
        does not matter."""
        first = self.devs[0]
        emb = self.lm.embed_tokens
        edev = next(iter(emb.buffers()), None)
        h = emb(ids.to(edev.device if edev is not None else first))
        if h.device.type != "cpu":
            return to_device(h, first)
        with qdev.device_ctx(first):             # pinned staging, reused per thread
            key = ("emb", threading.get_ident())
            b, ev = self._bufs.get(key, (None, None))
            if ev is not None:
                ev.synchronize()
            if b is None or b.numel() < h.numel() or b.dtype != h.dtype:
                b = torch.empty(h.numel(), dtype=h.dtype, pin_memory=True)
            staged = b[:h.numel()].view(h.shape)
            staged.copy_(h)
            h = staged.to(first, non_blocking=True)
            ev = qdev.Event()
            ev.record(qdev.current_stream(first))
            self._bufs[key] = (b, ev)
        return h

    @torch.no_grad()      # grad mode is per thread: the workers do not inherit the caller's
    def _chunk_work(self, c, ids, p0, past, capture, stages, tabs, off, left):
        from qv_band.kv import fused_attn
        fused_attn._TLS.require = True        # worker thread: fused attention only
        n, last = ids.shape[-1], len(self.devs) - 1
        here = qdev.current_device()
        h, saved = self._embed(ids), {}       # saved: the drafter's features of the earlier stages, in host memory
        for s, dev in enumerate(self.devs):
            feats: dict = {}
            stages[s].enter(c)
            try:
                qdev.set_device(dev)
                if s:                         # h: the pinned copy of the stage before
                    h = h.to(dev, non_blocking=True)
                    ev = qdev.Event()
                    ev.record(qdev.current_stream(dev))
                    me = threading.get_ident()
                    self._bufs[me] = (self._bufs[me][0], ev)
                if s == last:
                    feats = {i: t.to(dev, non_blocking=True) for i, t in saved.items()}
                pe, tpid = self._pos(tabs[dev], off, off + n)
                h = self._run_layers(h, self.cuts[s], self.cuts[s + 1], pe, tpid, past, capture, feats)
                done = qdev.Event()
                done.record(qdev.current_stream(dev))
                if _DBG:
                    print(f"[pipe-dbg] chunk {c} issued on {dev}: alloc {qdev.allocated(dev)/1e9:.2f} max "
                          f"{qdev.peak(dev)/1e9:.2f}", flush=True)
            finally:
                qdev.set_device(here)
                stages[s].leave(c)
                left[0] = s + 1
            if s == last:
                break
            # The copy to the next stage, on a side stream: it waits for THIS chunk's work on the card only, not for the
            # next chunk already queued behind it.
            copy = self.copy_streams[s]
            with qdev.stream(copy):
                copy.wait_event(done)
                host = self._host_buf(h)
                host.copy_(h, non_blocking=True)
                saved.update({i: t.to("cpu", non_blocking=True) for i, t in feats.items()})
            copy.synchronize()
            h = host
        if capture:
            return torch.cat([feats[i] for i in capture], dim=-1)[0]
        return None

    def run(self, ids, past, p0: int, bounds, capture_layers, on_done):
        """Prefill ids[:, b0:b1] for consecutive (b0, b1) in `bounds` (relative
        to absolute position p0). on_done(i, b0, b1, features) is called in
        chunk order from the calling thread; returning True aborts (chunks
        already issued still complete, so the cache stays consistent)."""
        capture = list(capture_layers or [])
        # The stage threads + the caller share the GIL. After a stage blocks on
        # its card (codec certification reads a few bytes back), it must get the
        # GIL back fast or its card idles: the default 5 ms switch interval
        # measured ~37 ms bubbles per sync. Restored on exit.
        old_si = sys.getswitchinterval()
        sys.setswitchinterval(float(os.environ.get("QV_PIPE_SWITCH", "0.0002")))
        try:
            return self._run(ids, past, p0, bounds, capture, on_done)
        finally:
            sys.setswitchinterval(old_si)

    def _run(self, ids, past, p0, bounds, capture, on_done):
        ids = ids.cpu()                       # once, before any chunk is in flight
        lo = bounds[0][0]
        dt = getattr(self.lm.embed_tokens, "_out_dtype", None) or self.lm.embed_tokens.weight.dtype
        h_like = torch.empty(1, 1, 1, dtype=dt, device=self.main)       # rotary output dtype
        tabs = self._tables(h_like, p0 + lo, p0 + bounds[-1][1])
        stages = [_Stage(0) for _ in self.devs]
        self._fail = False
        futs = []
        nxt = 0
        stopped = False
        err = None
        for i in range(len(bounds)):
            while not stopped and nxt < len(bounds) and nxt <= i + self.inflight - 1:   # chunks in flight
                b0, b1 = bounds[nxt]
                futs.append(self.pool.submit(self._chunk, nxt, ids[:, b0:b1], p0 + b0,
                                             past, capture, stages, tabs, b0 - lo))
                nxt += 1
            if i >= len(futs):
                break
            try:
                f = futs[i].result()
            except BaseException as e:      # wait for the rest, then re-raise the first
                err = err or e
                stopped = True
                continue
            finally:
                # Drop the finished future: it holds the chunk's drafter features
                # (1 x chunk x 5*hidden, ~52 MB per 1024 tokens). Keeping every
                # future alive grew the main card ~50 KB per prompt token.
                futs[i] = None
            if err is None and on_done(i, bounds[i][0], bounds[i][1], f) and not stopped:
                stopped = True      # chunks already issued still finish and report
        if err is not None:
            raise err
        return nxt
