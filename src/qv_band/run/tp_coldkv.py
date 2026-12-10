"""Cold KV for TP long context (framework level): positions older than the VRAM hot window, in pinned host RAM.

Storage: per attention layer, a list of SEGMENTS of whole qvb8 blocks (identical boundaries in every layer), each the
[K, V] wire dicts of kv/pages.py -- the same certified bytes as the card's page pool (the one KV format): a spill moves
the hot window's blocks here as they are (no second rounding), a saved prefix exports them as they are.
Each card stores only its own KV heads (its TP share).

Decode streams the segments back every step (the next one's copy in flight on a copy stream), decodes them on the GPU
and merges their attention exactly by log-sum-exp with the hot window.

Nothing is ever written to disk: the cold KV lives in host RAM only (disk is read-only, for weights).
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import os

import torch


class _Seg:
    __slots__ = ("n", "k", "v", "_sealed")

    def __init__(self, n, k, v):
        self.n, self.k, self.v = n, k, v                  # k, v: wire dicts in pinned host RAM
        self._sealed = None

    def sealed(self):
        """[K, V] wire dicts whose tensors are decode/shared_prefix.Sealed, the same objects for the segment's life: the
        shared pool copies a segment once, later saved prefixes reference it."""
        if self._sealed is None:
            from qv_band.decode.shared_prefix import Sealed
            self._sealed = [{n: Sealed(t) if torch.is_tensor(t) else t for n, t in w.items()} for w in (self.k, self.v)]
        return self._sealed

    def nbytes(self):
        return sum(t.numel() * t.element_size() for w in (self.k, self.v) for t in w.values() if torch.is_tensor(t))


class ColdStore:
    def __init__(self, layers, device, block, page_bytes, seg=8192, dtype=torch.float16):
        from qv_band.kv.pages import floor_bits
        self.tau, self.bits = float(os.environ.get("QV_KV_TAU", "0.2")), floor_bits()   # the ONE KV tau: hot and cold
        self.layers, self.dev, self.B, self.PB, self.dtype = list(layers), device, block, page_bytes, dtype
        self.seg_blocks = max(1, seg // block)            # positions per segment: what one decode step stages
        self.segs = {li: [] for li in self.layers}
        self.stream = qdev.Stream(device)

    # -------------------------------------------------------------- size
    def length(self, li=None):
        li = self.layers[0] if li is None else li
        return sum(s.n for s in self.segs[li])

    def nbytes(self):
        return sum(s.nbytes() for L in self.segs.values() for s in L)

    def clear(self):
        for li in self.layers:
            self.segs[li] = []

    # -------------------------------------------------------------- write
    def append_wires(self, li, wk, wv):
        """Whole blocks of layer li as [K, V] wire dicts (from the hot window or a saved prefix), as they are."""
        from qv_band.kv.pages import wire_blocks, wire_to
        nb = int(wk["bits"].shape[0])
        for b0 in range(0, nb, self.seg_blocks):
            b1 = min(nb, b0 + self.seg_blocks)
            self.segs[li].append(_Seg((b1 - b0) * self.B, wire_to(wire_blocks(wk, b0, b1), pin=True),
                                      wire_to(wire_blocks(wv, b0, b1), pin=True)))

    def append(self, li, k, v):
        """Positions k, v [nkv, n, hd] on the GPU, n a whole number of blocks: encoded once into wires."""
        from qv_band.kv.pages import encode_wire
        H, n, D = k.shape
        assert n % self.B == 0, "the cold KV holds whole qvb8 blocks"
        if n:
            enc = lambda t: encode_wire(t.reshape(H, n // self.B, self.B, D), self.tau, self.bits, t.dtype, self.PB)
            self.append_wires(li, enc(k.contiguous()), enc(v.contiguous()))

    def export(self, li, nblk):
        """The first nblk blocks of layer li for a saved prefix: whole segments sealed (decode/shared_prefix.Sealed),
        a cut last segment as plain wires -> list of [K, V]."""
        from qv_band.kv.pages import wire_blocks
        out, left = [], nblk
        for s in self.segs[li]:
            if left <= 0:
                break
            m = s.n // self.B
            out.append(s.sealed() if m <= left else [wire_blocks(s.k, 0, left), wire_blocks(s.v, 0, left)])
            left -= m
        return out

    def wires(self, li, nblk):
        """The first nblk blocks of layer li as [K, V] wire dicts (pinned host)."""
        from qv_band.kv.pages import wire_blocks, wire_cat
        ks, vs, left = [], [], nblk
        for s in self.segs[li]:
            if left <= 0:
                break
            m = min(left, s.n // self.B)
            ks.append(wire_blocks(s.k, 0, m))
            vs.append(wire_blocks(s.v, 0, m))
            left -= m
        return (wire_cat(ks), wire_cat(vs)) if ks else (None, None)

    def truncate(self, p):
        """Keep the whole blocks of [0, p); returns the rest [p // B * B, p) of each layer as dense GPU (k, v)
        [1, nkv, r, hd] (the caller puts it in the hot window), or {} when p is on a block boundary."""
        from qv_band.kv.pages import wire_blocks
        nb, r = divmod(p, self.B)
        rest = {}
        for li in self.layers:
            out, acc = [], 0
            for s in self.segs[li]:
                m = s.n // self.B
                if acc + m <= nb:
                    out.append(s)
                    acc += m
                    continue
                keep = nb - acc
                if keep > 0:
                    out.append(_Seg(keep * self.B, wire_blocks(s.k, 0, keep), wire_blocks(s.v, 0, keep)))
                if r:
                    k, v = self._decode(_Seg(self.B, wire_blocks(s.k, keep, keep + 1), wire_blocks(s.v, keep, keep + 1)))
                    rest[li] = (k[:, :, :r], v[:, :, :r])
                break
            self.segs[li] = out
        return rest

    # -------------------------------------------------------------- read
    def _decode(self, s):
        from qv_band.kv.pages import decode_wire
        return (decode_wire(s.k, self.B, self.dtype, self.dev)[None], decode_wire(s.v, self.B, self.dtype, self.dev)[None])

    def read_into(self, li, K, V, n):
        """Positions [0, n) of layer li into K, V [1, nkv, >= n, hd] (GPU)."""
        a = 0
        for s in self.segs[li]:
            if a >= n:
                break
            k, v = self._decode(s)
            m = min(s.n, n - a)
            K[:, :, a:a + m].copy_(k[:, :, :m])
            V[:, :, a:a + m].copy_(v[:, :, :m])
            a += m

    def blocks(self, li):
        """Yield (k, v) [1, nkv, n, hd] GPU tensors of each segment, the next one's bytes in flight meanwhile."""
        L = self.segs[li]
        if not L:
            return
        cur, cs = qdev.current_stream(self.dev), self.stream
        cs.wait_stream(cur)
        from qv_band.kv.pages import wire_to

        def issue(j):
            s = L[j]
            with qdev.stream(cs):
                g = _Seg(s.n, wire_to(s.k, self.dev), wire_to(s.v, self.dev))
                ev = qdev.Event()
                ev.record(cs)
            return g, ev

        nxt = issue(0)
        for j in range(len(L)):
            g, ev = nxt
            if j + 1 < len(L):
                nxt = issue(j + 1)
            cur.wait_event(ev)
            for w in (g.k, g.v):
                for t in w.values():
                    if torch.is_tensor(t):
                        t.record_stream(cur)
            yield self._decode(g)
