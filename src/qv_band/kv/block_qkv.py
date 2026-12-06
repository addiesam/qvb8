"""qvb8 K / V of ONE request and layer, eager side: the layout of engine/static_decode.StaticQKV with one slot.

Closed blocks of BLOCK tokens: 8-bit ids [1, H, cap, D] + per (block, channel) min / step [1, nb, H, D] (qvb8_encode:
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
    """--kv-host (QV_KV_HOST=1): the closed blocks (ids, min, step) stay in pinned host RAM; only the dense tail is on the
    card. The card reads the blocks in place over PCIe (a UVA alias of the pinned memory), so a request's KV costs
    no card memory however long the context."""
    BLOCK = 256

    def __init__(self, heads: int, dim: int, dtype, device):
        self.H, self.D, self.dt, self.dev = int(heads), int(dim), dtype, device
        self.host = _HOST
        self.cdev = device                                           # the closed blocks are addressed from here (host: UVA alias)
        self.ids = self.mn = self.st = None                          # (k, v) pairs, grown by doubling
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
        cap = 1 << max(2, math.ceil(math.log2(nb)))
        if self.ids is not None and self.ids[0].shape[2] >= cap * self.BLOCK:
            return
        B, H, D = self.BLOCK, self.H, self.D
        if self.host:                    # pinned host RAM seen from the card (common/host_alias.py): kernels read it in place
            from qv_band.common.host_alias import host_tensor
            z = lambda *shape, dtype: host_tensor(shape, dtype, self.cdev)
        else:
            z = lambda *shape, dtype: torch.zeros(*shape, dtype=dtype, device=self.cdev)
        new = ([z(1, H, cap * B, D, dtype=torch.uint8) for _ in range(2)],
               [z(1, cap, H, D, dtype=torch.float32) for _ in range(2)],
               [z(1, cap, H, D, dtype=torch.float32) for _ in range(2)])
        if self.ids is not None and self.nc:
            for a, b in zip(self.ids, new[0]):                              # ids [1, H, cap*B, D]
                b[:, :, : self.lc].copy_(a[:, :, : self.lc])
            for o, n_ in ((self.mn, new[1]), (self.st, new[2])):            # min / step [1, nb, H, D]
                for a, b in zip(o, n_):
                    b[:, : self.nc].copy_(a[:, : self.nc])
        self.ids, self.mn, self.st = new
        if self.host:
            torch._C._host_emptyCache()          # the grown-out buffers' pinned blocks go back to the OS, not into the allocator's cache

    def _seal(self, nblk):
        from qv_band.engine.static_decode import qvb8_encode
        B = self.BLOCK
        self._grow(self.nc + nblk)
        for t, ids, mn, st in ((self.tk, self.ids[0], self.mn[0], self.st[0]), (self.tv, self.ids[1], self.mn[1], self.st[1])):
            x = t[:, : nblk * B].reshape(self.H, nblk, B, self.D)
            i, lo, sp = qvb8_encode(x)
            ids[0, :, self.lc: self.lc + nblk * B].copy_(i.reshape(self.H, nblk * B, self.D))
            mn[0, self.nc: self.nc + nblk].copy_(lo.transpose(0, 1))
            st[0, self.nc: self.nc + nblk].copy_(sp.transpose(0, 1))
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

    def dense(self):
        """[H, n, D] K and V: the closed blocks decoded + the tail."""
        if not self.nc:
            return self.tk, self.tv
        B, out = self.BLOCK, []
        for j, t in enumerate((self.tk, self.tv)):
            x = self._on(self.ids[j][0, :, : self.lc]).float().view(self.H, self.nc, B, self.D)
            x = x * self._on(self.st[j][0, : self.nc]).transpose(0, 1).unsqueeze(2) \
                + self._on(self.mn[j][0, : self.nc]).transpose(0, 1).unsqueeze(2)
            out.append(torch.cat([x.reshape(self.H, self.lc, self.D).to(self.dt), t], 1))
        return out[0], out[1]

    def dense_range(self, a: int, b: int):
        """K, V [H, b - a, D] of the keys a <= j < b (a a multiple of BLOCK): only these blocks are decoded, so a context of
        any length is read tile by tile (a host-resident block is read in place)."""
        B, out = self.BLOCK, []
        b = min(b, self.n)
        c0, c1 = a // B, min(self.nc, -(-b // B))
        for j, t in enumerate((self.tk, self.tv)):
            parts = []
            if c1 > c0:
                x = self.ids[j][0, :, c0 * B: c1 * B].float().view(self.H, c1 - c0, B, self.D)
                x = x * self.st[j][0, c0:c1].transpose(0, 1).unsqueeze(2) + self.mn[j][0, c0:c1].transpose(0, 1).unsqueeze(2)
                parts.append(x.reshape(self.H, (c1 - c0) * B, self.D).to(self.dt))
            if b > self.lc:
                parts.append(t[:, max(a, self.lc) - self.lc: b - self.lc])
            x = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
            out.append(x[:, : b - a])
        return out[0], out[1]

    def _on(self, t):
        """t on the card for one read (a host block is copied; it stays on the host)."""
        return t if t.device == torch.device(self.dev) or not self.host else t.to(self.dev).contiguous()

    def gather(self, idx):
        """idx [T, P] token positions (-1 = none) -> K, V [T, P, H, D]."""
        T = idx.shape[0]
        slot = torch.zeros(T, dtype=torch.long, device=idx.device)
        lc = torch.full((1,), self.lc, dtype=torch.long, device=idx.device)
        if not self.nc:                                                     # no closed block yet: the tail only
            dummy_i = torch.zeros(1, self.H, 1, self.D, dtype=torch.uint8, device=self.dev)
            dummy_f = torch.zeros(1, 1, self.H, self.D, dtype=torch.float32, device=self.dev)
            ids, mn, st = (dummy_i, dummy_i), (dummy_f, dummy_f), (dummy_f, dummy_f)
        else:
            ids, mn, st = self.ids, self.mn, self.st
        return tuple(self._g(ids[j], mn[j], st[j], t.unsqueeze(0).contiguous(), lc, slot, idx, self.BLOCK)
                     for j, t in enumerate((self.tk, self.tv)))

    def clone(self):
        c = BlockQKV.__new__(BlockQKV)
        c.__dict__.update(self.__dict__)
        if self.ids is not None:
            def cp(x):
                if not self.host:
                    return x.clone()
                from qv_band.common.host_alias import host_tensor       # a clone of host memory is host memory
                y = host_tensor(x.shape, x.dtype, self.cdev)
                y.copy_(x)
                return y
            c.ids, c.mn, c.st = [cp(x) for x in self.ids], [cp(x) for x in self.mn], [cp(x) for x in self.st]
        if self.tk is not None:
            c.tk, c.tv = self.tk.clone(), self.tv.clone()
        return c

    def host_nbytes(self) -> int:
        """Pinned host RAM the closed blocks take (a prefix store counts it against its budget)."""
        if self.ids is None or not self.host:
            return 0
        return sum(x.numel() * x.element_size() for g in (self.ids, self.mn, self.st) for x in g)

    def nbytes(self) -> int:
        n = 0 if self.tk is None else 2 * self.tk.numel() * self.tk.element_size()
        if self.ids is not None and not self.host:                    # (host blocks cost no card memory)
            n += sum(x.numel() * x.element_size() for g in (self.ids, self.mn, self.st) for x in g)
        return n
