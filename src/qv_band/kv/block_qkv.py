"""qvb8 K / V of ONE request and layer, eager side: the layout of engine/static_decode.StaticQKV with one slot.

Closed blocks of BLOCK tokens: per (block, head) one certified width 6..16 bits, ids on pages of a pool (kv/pages.py) + per (block, channel) min / step [1, nb, H, D] (kv/codec.py encode_blocks:
x = min + id * step, |error| <= step / 2); the newest tokens dense in a tail. A block is closed when the tail holds
2 * BLOCK tokens, so the newest >= BLOCK stay dense: a rejected speculative tail is always there (truncate).
Loading into a static slot copies the closed blocks as they are (no second rounding).

Readers: dense() (a prompt chunk's attention), gather(idx) (selected tokens; the backend kernel kv.qvb8_gather,
dequantized as read). Used by: layers/sparse_attention callers (models/qwen4) with --kv-cache qvb8.
"""
from __future__ import annotations

import math
import os

import torch

from qv_band.layers.bind import kernels


_HOST = os.environ.get("QV_KV_HOST") == "1"      # --kv-host: the closed blocks live in pinned host RAM


class BlockQKV:
    """--kv-host (QV_KV_HOST=1): the closed blocks (pages, min, step) stay in pinned host RAM; only the dense tail is on
    the card. The card reads the blocks in place over PCIe (a UVA alias of the pinned memory), so a request's KV costs
    no card memory however long the context."""
    BLOCK = 256
    STATS = {"n": 0, "bits": 0, "hist": {}}                          # closed (block, head) K / V pieces sealed since the last take_note()

    @staticmethod
    def take_note() -> str:
        """The prefill line's note: the widths the blocks sealed since the last call took (tau of this run: QV_KV_TAU)."""
        st = BlockQKV.STATS
        n = st["n"]
        note = "" if not n else (f" -- KV {st['bits'] / n:.2f} mean bits ("
                                 + ", ".join(f"{b}-bit {100 * c / n:.0f}%" for b, c in sorted(st["hist"].items()))
                                 + f"; tau {os.environ.get('QV_KV_TAU', '0.2')}, every element certified)")
        st["n"] = st["bits"] = 0
        st["hist"] = {}
        return note

    def __init__(self, heads: int, dim: int, dtype, device):
        self.H, self.D, self.dt, self.dev = int(heads), int(dim), dtype, device
        self.host = _HOST
        self.cdev = device                                           # the closed blocks are addressed from here (host: UVA alias)
        self.pool = None                                             # kv/pages.PagePool, made at the first seal, grown by doubling
        self.pg = self.mn = self.st = self.bw = None                 # (k, v) pairs [1, cap, H, ...]: the layout of StaticQKV with one slot
        self.tau = float(os.environ.get("QV_KV_TAU", "0.2"))         # certified |error| of a closed element (--kv-tau-threshold)
        self.floor = __import__("qv_band.kv.pages", fromlist=["floor_bits"]).floor_bits()     # narrowest width allowed (kv/codec.py)
        self.nc = 0                                                  # closed blocks
        self.tk = self.tv = None                                     # dense tail [H, nt, D]
        self._g = kernels("qvb8 KV gather", ["kv.qvb8_gather"], dtype).qvb8_gather

    @property
    def nt(self) -> int:
        return 0 if self.tk is None else self.tk.shape[1]

    @property
    def lc(self) -> int:
        return self.nc * self.BLOCK

    @property
    def n(self) -> int:
        return self.lc + self.nt

    def _grow(self, nb):
        cap = 1 << max(2, math.ceil(math.log2(max(1, nb))))
        H, D = self.H, self.D
        if self.pool is None:
            from qv_band.kv.pages import PagePool
            self.pool = PagePool(0, self.BLOCK * D // 8, self.cdev, host=self.host, register=False)
        if self.pg is not None and self.pg[0].shape[1] >= cap:
            return
        if self.host:                    # pinned host RAM seen from the card (common/host_alias.py): kernels read it in place
            from qv_band.common.host_alias import host_tensor
            z = lambda *shape, dtype: host_tensor(shape, dtype, self.cdev)
        else:
            z = lambda *shape, dtype: torch.zeros(*shape, dtype=dtype, device=self.cdev)
        new = ([torch.full((1, cap, H, 16), -1, dtype=torch.int32, device=self.cdev) for _ in range(2)],
               [z(1, cap, H, D, dtype=torch.float32) for _ in range(2)],
               [z(1, cap, H, D, dtype=torch.float32) for _ in range(2)],
               [torch.zeros((1, cap, H), dtype=torch.uint8, device=self.cdev) for _ in range(2)])
        if self.pg is not None and self.nc:
            for o, n_ in zip((self.pg, self.mn, self.st, self.bw), new):
                for a, b in zip(o, n_):
                    b[:, : self.nc].copy_(a[:, : self.nc])
        self.pg, self.mn, self.st, self.bw = new
        if self.host:
            torch._C._host_emptyCache()          # the grown-out buffers' pinned blocks go back to the OS, not into the allocator's cache

    def _room(self, pages: int):
        """At least `pages` free pages (the pool doubles)."""
        free = self.pool.n_free()
        if free < pages:
            self.pool.grow(max(2 * self.pool.NP, self.pool.NP - free + pages))

    def _seal(self, nblk):
        from qv_band.kv.pages import pack_to_pages
        B, D = self.BLOCK, self.D
        self._grow(self.nc + nblk)
        self._room(2 * nblk * self.H * 16)
        for j, t in enumerate((self.tk, self.tv)):
            x = t[:, : nblk * B].reshape(self.H, nblk, B, D)
            p, b, lo, sp = pack_to_pages(self.pool, x, self.tau, self.floor, self.dt)
            st = BlockQKV.STATS
            st["n"] += b.numel()
            st["bits"] += int(b.to(torch.int64).sum())
            for w, c in zip(*torch.unique(b, return_counts=True)):
                st["hist"][int(w)] = st["hist"].get(int(w), 0) + int(c)
            self.pg[j][0, self.nc: self.nc + nblk].copy_(p)
            self.bw[j][0, self.nc: self.nc + nblk].copy_(b)
            self.mn[j][0, self.nc: self.nc + nblk].copy_(lo)
            self.st[j][0, self.nc: self.nc + nblk].copy_(sp)
        self.tk, self.tv = self.tk[:, nblk * B:].clone(), self.tv[:, nblk * B:].clone()
        self.nc += nblk

    def append(self, k, v):
        """k, v [H, T, D] after the newest token."""
        k, v = k.to(self.dt), v.to(self.dt)
        self.tk = k.clone() if self.tk is None else torch.cat([self.tk, k], 1)
        self.tv = v.clone() if self.tv is None else torch.cat([self.tv, v], 1)
        if self.nt >= 2 * self.BLOCK:
            self._seal((self.nt - self.BLOCK) // self.BLOCK)

    def truncate(self, n: int):
        """Keep the first n tokens (a rejected speculative tail: inside the dense tail)."""
        cut = self.n - n
        if cut > 0:
            if cut > self.nt:
                raise ValueError(f"qvb8 KV: cannot drop {cut} tokens, the dense tail holds {self.nt}")
            self.tk, self.tv = self.tk[:, : self.nt - cut].clone(), self.tv[:, : self.nt - cut].clone()

    def _read(self, j, c0, c1):
        from qv_band.kv.pages import read_blocks
        return read_blocks(self.pool, self.pg[j][0, c0:c1], self.bw[j][0, c0:c1], self.mn[j][0, c0:c1],
                           self.st[j][0, c0:c1], self.BLOCK, self.dt).to(self.dev)

    def dense(self):
        """[H, n, D] K and V: the closed blocks decoded + the tail."""
        if not self.nc:
            return self.tk, self.tv
        return tuple(torch.cat([self._read(j, 0, self.nc), t], 1) for j, t in enumerate((self.tk, self.tv)))

    def dense_range(self, a: int, b: int):
        """K, V [H, b - a, D] of the keys a <= j < b (a a multiple of BLOCK): only these blocks are decoded, so a context of
        any length is read tile by tile (a host-resident block is read in place)."""
        B, out = self.BLOCK, []
        b = min(b, self.n)
        c0, c1 = a // B, min(self.nc, -(-b // B))
        for j, t in enumerate((self.tk, self.tv)):
            parts = []
            if c1 > c0:
                parts.append(self._read(j, c0, c1))
            if b > self.lc:
                parts.append(t[:, max(a, self.lc) - self.lc: b - self.lc])
            x = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
            out.append(x[:, : b - a])
        return out[0], out[1]

    def gather(self, idx):
        """idx [T, P] token positions (-1 = none) -> K, V [T, P, H, D]."""
        T = idx.shape[0]
        slot = torch.zeros(T, dtype=torch.long, device=idx.device)
        lc = torch.full((1,), self.lc, dtype=torch.long, device=idx.device)
        if not self.nc:                                                     # no closed block yet: the tail only
            pool = torch.zeros(1, self.BLOCK * self.D // 8, dtype=torch.uint8, device=self.dev)
            pg = torch.full((1, 1, self.H, 16), -1, dtype=torch.int32, device=self.dev)
            f = torch.zeros(1, 1, self.H, self.D, dtype=torch.float32, device=self.dev)
            bw = torch.zeros((1, 1, self.H), dtype=torch.uint8, device=self.dev)
            return tuple(self._g(pool, pg, f, f, bw, t.unsqueeze(0).contiguous(), lc, slot, idx, self.BLOCK) for t in (self.tk, self.tv))
        return tuple(self._g(self.pool.pool, self.pg[j], self.mn[j], self.st[j], self.bw[j], t.unsqueeze(0).contiguous(), lc, slot,
                             idx, self.BLOCK) for j, t in enumerate((self.tk, self.tv)))

    def paged_view(self):
        """The closed blocks as the attention kernels' qkv= argument (the layout of engine/static_decode.StaticQKV with one
        slot): read as ids inside the kernel, the tail passed beside it."""
        import types
        B = self.BLOCK
        return types.SimpleNamespace(pool=self.pool, kpg=self.pg[0], vpg=self.pg[1], kmin=self.mn[0], kstep=self.st[0],
                                     vmin=self.mn[1], vstep=self.st[1], kbw=self.bw[0], vbw=self.bw[1],
                                     lc=torch.full((1,), self.lc, dtype=torch.long, device=self.pg[0].device), lc_host=self.lc,
                                     cap=self.pg[0].shape[1] * B, block=B)

    # -- the wire format (kv/pages.py): prefix store, loading into a static slot, transfer --------------------------------
    def export_closed(self) -> list:
        from qv_band.kv.pages import export_blocks
        if not self.nc:
            return []
        return [export_blocks(self.pool, self.pg[j][0, : self.nc], self.bw[j][0, : self.nc], self.mn[j][0, : self.nc],
                              self.st[j][0, : self.nc]) for j in range(2)]

    def import_closed(self, wires: list) -> None:
        """Wire dicts (export_closed of any store with this block and head dim) -> this store's closed blocks."""
        from qv_band.kv.pages import import_blocks
        if not wires:
            return
        nb = wires[0]["bits"].shape[0]
        self._grow(max(1, nb))
        self._room(sum(int(w["bits"].to(torch.int64).sum()) for w in wires))
        for j, w in enumerate(wires):
            p, b, lo, sp = import_blocks(self.pool, w)
            self.pg[j][0, :nb].copy_(p)
            self.bw[j][0, :nb].copy_(b)
            self.mn[j][0, :nb].copy_(lo)
            self.st[j][0, :nb].copy_(sp)
        self.nc = nb

    def clone(self):
        c = BlockQKV(self.H, self.D, self.dt, self.dev)
        c.import_closed(self.export_closed())
        if self.tk is not None:
            c.tk, c.tv = self.tk.clone(), self.tv.clone()
        return c

    def _closed_bytes(self) -> int:
        if self.pg is None:
            return 0
        used = int(sum(b.to(torch.int64).sum() for b in self.bw)) * self.pool.PB
        return used + sum(x.numel() * x.element_size() for g in (self.mn, self.st) for x in g)

    def host_nbytes(self) -> int:
        """Pinned host RAM the closed blocks take (a prefix store counts it against its budget)."""
        return self._closed_bytes() if self.host else 0

    def nbytes(self) -> int:
        n = 0 if self.tk is None else 2 * self.tk.numel() * self.tk.element_size()
        if not self.host:                                              # (host blocks cost no card memory)
            n += self._closed_bytes()
        return n
