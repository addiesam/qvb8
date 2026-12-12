"""Static decode for any BatchTarget: one-token steps of every live request as ONE CUDA graph replay.

A model running its own forward (engine/adapter.BatchTarget) keeps per-request state in Python objects whose tensors grow
(torch.cat): fine for a prompt, but a decode step is then thousands of tiny kernel launches and the GPU waits on Python. Here the state of
the decoding requests lives in FIXED buffers, one row per slot, updated IN PLACE, positions in device tensors -- so the
step is capturable and replays as one graph.

The engine (target_engine.TargetBatchEngine) runs prompts through the target's usual forward, then moves the request into a
slot (static_load) and decodes it here. A target opts in by implementing:

    static_init(slots, max_len)   allocate its buffers (use the helpers below) and these four tensors:
                                  st_tok [S] long (input token per slot), st_active [S] bool, st_pos [S] long,
                                  st_logits [S, vocab] fp32 (output)
    static_load(slot, state)      copy a request's state (after its prompt) into slot `slot`; set st_pos[slot]
    static_step()                 one token for EVERY slot (inactive slots change nothing): read st_tok / st_active,
                                  write st_logits, advance st_pos[active] -- graph-safe: no host reads, fixed shapes
    static_capacity               max_len: a request whose context would pass it stays on the eager path

Generic state kinds (the model picks per layer):
    StaticKV(slots, heads, cap, dim, window=False)   keys / values, oldest first, count n[S]: a full layer appends;
                                                     window=True keeps the newest `cap` (a cap + WINDOW_SPARE buffer: append,
                                                     move the newest cap - 1 to the front once it fills)
    conv_push(state, x, active)                      a causal conv history [S, K-1, C]: drop the oldest, append x
"""
from __future__ import annotations

import os

import torch

from qv_band.backends import device as qdev
from qv_band.layers.bind import kernels
from qv_band.parallel import guard

WINDOW_SPARE = 128              # spare rows of a window buffer: one move of cap - 1 rows per ~WINDOW_SPARE tokens


class StaticKV:
    """K and V of one cache layer for S slots: [S, H, buf, D], valid keys [0, n) oldest first. buf = cap, or with
    window=True cap + WINDOW_SPARE: the newest cap keys are [n - cap, n) (the attention masks by the window)."""

    def __init__(self, slots: int, heads: int, cap: int, dim: int, dtype, device, window: bool = False):
        buf = int(cap) + (WINDOW_SPARE if window else 0)
        self._move = kernels("static KV window", ["kv.window_move"], dtype).window_move if window else None
        self.k = torch.zeros(slots, heads, buf, dim, dtype=dtype, device=device)
        self.v = torch.zeros_like(self.k)
        self.n = torch.zeros(slots, dtype=torch.long, device=device)
        self.cap, self.window = int(cap), bool(window)

    def load(self, slot: int, k, v) -> None:
        """k / v [1 or None, H, L, D] (oldest first): the newest `cap` of them go to slot `slot`."""
        k, v = (k[0] if k.dim() == 4 else k), (v[0] if v.dim() == 4 else v)
        L = min(k.shape[1], self.cap)
        self.k[slot, :, :L].copy_(k[:, k.shape[1] - L:])
        self.v[slot, :, :L].copy_(v[:, v.shape[1] - L:])
        self.n[slot] = L

    def clear(self, slot: int) -> None:
        self.n[slot] = 0

    def push(self, k_new, v_new, active) -> None:
        """Append one key / value per slot (k_new [S, H, 1, D]) where active; a full window buffer first moves its
        newest cap - 1 keys to the front."""
        S, H, buf, D = self.k.shape
        if self.window:
            at = self._make_room(1, active)
        else:
            at = self.n.clamp(max=buf - 1)
        idx = at.view(S, 1, 1, 1).expand(S, H, 1, D)
        a = active.view(S, 1, 1, 1)
        self.k.scatter_(2, idx, torch.where(a, k_new.to(self.k.dtype), self.k.gather(2, idx)))
        self.v.scatter_(2, idx, torch.where(a, v_new.to(self.v.dtype), self.v.gather(2, idx)))
        self.n.copy_(torch.where(active, (at + 1).clamp(max=buf), self.n))

    def _make_room(self, T, active):
        """Window: where an active slot has no room for T more keys, its newest cap - 1 move to the front (n follows)."""
        S, H, buf, D = self.k.shape
        with qdev.device_ctx(self.k.device):
            self._move[(S * H,)](self.k, self.v, self.n, active, H, buf, self.cap - 1, T, D=D, BR=64, num_warps=4)
        return torch.where(active & (self.n + T > buf), torch.full_like(self.n, self.cap - 1), self.n)

    def write_rows(self, k, v, slot, j, row_active, active, T) -> None:
        """Ragged rows (a speculative verify): key / value row r (k [R, H, D]) at n[slot[r]] + j[r] where row_active,
        NOT counted (commit() keeps some). A window first makes room for T keys (its n may drop to cap - 1)."""
        buf = self.k.shape[2]
        if self.window:
            self.n.copy_(self._make_room(T, active))
        p = (self.n[slot] + j).clamp(max=buf - 1)
        a = row_active.view(-1, 1, 1)
        self.k[slot, :, p] = torch.where(a, k.to(self.k.dtype), self.k[slot, :, p])
        self.v[slot, :, p] = torch.where(a, v.to(self.v.dtype), self.v[slot, :, p])

    def commit(self, keep) -> None:
        """keep [S]: of the keys write() put after n, the first keep[s] count."""
        self.n.copy_((self.n + keep).clamp(max=self.k.shape[2]))

    def nbytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()

    @staticmethod
    def bytes_for(slots, heads, cap, dim, dtype, window=False) -> int:
        """What StaticKV(slots, heads, cap, dim, dtype, window=window) allocates."""
        buf = int(cap) + (WINDOW_SPARE if window else 0)
        return 2 * slots * heads * buf * dim * torch.empty(0, dtype=dtype).element_size() + 8 * slots


class StaticQKV:
    """qvb8 K / V of one GROWING cache layer for S slots, CUDA-graph safe -- THE KV store of every static decoder
    (Inkling static slots, Qwen TP single / batch / speculative decoders).
    Closed blocks of `block` tokens, per (block, head) ONE width b = the smallest in floor..16 bits for which every
    element decodes within tau (kv/codec.py: certified, never more than needed): its ids are one LSB-first stream on
    b pages of block * D / 8 bytes in a page pool (kv/pages.py) shared by K and V; page table kpg / vpg
    [S, nb, H, 16] int32, bits kbw / vbw [S, nb, H] uint8, per (block, channel) min / step [S, nb, H, D] fp32.
    The open block: dense tail [S, H, block + extra, D] (extra = room for a speculative step's tokens before commit).
    A tail of >= block tokens is sealed (its first block encoded, pages popped with one atomic) inside the same graph
    (fixed shapes, chosen per slot by torch.where): push() for one token per step, write() + set_len() for T tokens of
    which only some are kept. Keys j < lc = nc*block are read from the pages (min + id * step), the rest from the tail;
    engine/qvb8_attn reads this layout directly (no dense copy).
    Card memory: the pool is sized for QV_KV_POOL_BITS mean bits (default 8: never more than the old 8-bit store);
    --kv-host puts the pool (and min / step) in pinned host RAM. kv/pages.check_room() before each graph step."""

    def __init__(self, slots: int, heads: int, cap: int, dim: int, dtype, device, block: int = 256, extra: int = 0):
        from qv_band.kv.pages import PagePool, pool_bits
        cap = (int(cap) + block - 1) // block * block
        nb = cap // block
        self.block, self.cap, self.extra = int(block), cap, int(extra)
        host = os.environ.get("QV_KV_HOST") == "1" and torch.device(device).type == "cuda"
        self.pool = PagePool(*self._pages(slots, heads, cap, block), block * dim // 8, device, host=host,
                             reserve=2 * slots * heads * 16)
        if host:                                       # (min / step: 16 bytes a token and head, the next biggest part)
            from qv_band.common.host_alias import host_tensor
            self.kmin = host_tensor((slots, nb, heads, dim), torch.float32, device)
            self.kstep, self.vmin, self.vstep = (host_tensor((slots, nb, heads, dim), torch.float32, device) for _ in range(3))
        else:
            self.kmin = torch.zeros(slots, nb, heads, dim, dtype=torch.float32, device=device)
            self.kstep, self.vmin, self.vstep = (torch.zeros_like(self.kmin) for _ in range(3))
        self.kpg = torch.full((slots, nb, heads, 16), -1, dtype=torch.int32, device=device)
        self.vpg = torch.full_like(self.kpg, -1)
        self.kbw = torch.zeros((slots, nb, heads), dtype=torch.uint8, device=device)   # bits of each closed block
        self.vbw = torch.zeros_like(self.kbw)
        self.tau = float(os.environ.get("QV_KV_TAU", "0.2"))               # certified |error| of a closed element (--kv-tau-threshold)
        self.floor = __import__("qv_band.kv.pages", fromlist=["floor_bits"]).floor_bits()           # narrowest width allowed (kv/codec.py)
        self.kt = torch.zeros(slots, heads, block + self.extra, dim, dtype=dtype, device=device)
        self.vt = torch.zeros_like(self.kt)
        self.nc = torch.zeros(slots, dtype=torch.long, device=device)      # closed blocks
        self.nt = torch.zeros(slots, dtype=torch.long, device=device)      # tokens in the tail
        self._ar = torch.arange(block + self.extra, device=device)          # tail positions (no arange per step)
        self.window = False
        from qv_band.kv.pages import scratch
        scratch(device, slots * heads * block * dim)                       # the seal's ids scratch, before any capture
        self._k = kernels("qvb8 KV cache", ["kv.qvb8_kernel_for", "kv.seal", "kv.qvb8_attention"], dtype)
        self.ext = self._k.qvb8_kernel_for(self.kt.device, dim, self.block, self.kt.dtype)

    @staticmethod
    def _pages(slots, heads, cap, block):
        from qv_band.kv.pages import pool_bits
        import math
        return (math.ceil(2 * slots * heads * (cap // block) * pool_bits()),)

    @property
    def kid(self):                                                          # (the pool: K and V share it)
        return self.pool.pool

    vid = kid

    @property
    def n(self):
        return self.nc * self.block + self.nt

    @property
    def lc(self):
        return self.nc * self.block                                         # keys held as ids

    def _free_from(self, slot, b0: int) -> None:
        """Pages of the slot's blocks >= b0 back to the pool (eager)."""
        sl = slice(None) if slot is None else slot
        for pg, bw in ((self.kpg, self.kbw), (self.vpg, self.vbw)):
            self.pool.release(pg[sl, b0:])
            pg[sl, b0:] = -1
            bw[sl, b0:] = 0

    def clear(self, slot: int) -> None:
        self._free_from(slot, 0)
        self.nc[slot] = 0
        self.nt[slot] = 0

    def reset(self) -> None:
        self._free_from(None, 0)
        self.nc.zero_()
        self.nt.zero_()

    def pages_used(self) -> int:
        return int((self.kbw.to(torch.int64).sum() + self.vbw.to(torch.int64).sum()).item())

    def bits_note(self) -> str:
        """Mean bits of the closed blocks and the card bytes they take, for the prefill / plan lines."""
        n = int(((self.kbw > 0).sum() + (self.vbw > 0).sum()).item())
        if not n:
            return ""
        return f"{self.pages_used() / n:.2f} mean bits"

    # -- eager (prompt) side ---------------------------------------------------------------------------------------
    def _put(self, slot: int, k, v, b0: int) -> None:
        """k / v [H, L, D] = the keys from block b0 on: whole blocks encoded, the rest into the tail."""
        B, L = self.block, k.shape[1]
        nc = L // B
        if (b0 + nc) * B > self.cap or L - nc * B > self.kt.shape[2]:
            raise ValueError(f"{b0 * B + L} tokens do not fit {self.cap}")
        self._free_from(slot, b0)
        if nc:
            from qv_band.kv.pages import pack_to_pages
            D = k.shape[-1]
            for x, pg, mn, st, bw in ((k, self.kpg, self.kmin, self.kstep, self.kbw), (v, self.vpg, self.vmin, self.vstep, self.vbw)):
                p, b, lo, sp = pack_to_pages(self.pool, x[:, :nc * B].reshape(x.shape[0], nc, B, D), self.tau, self.floor, self.kt.dtype)
                pg[slot, b0:b0 + nc].copy_(p)
                bw[slot, b0:b0 + nc].copy_(b)
                mn[slot, b0:b0 + nc].copy_(lo)
                st[slot, b0:b0 + nc].copy_(sp)
        r = L - nc * B
        if r:
            self.kt[slot, :, :r].copy_(k[:, nc * B:])
            self.vt[slot, :, :r].copy_(v[:, nc * B:])
        self.nc[slot], self.nt[slot] = b0 + nc, r

    def load(self, slot: int, k, v, keep: int = 0) -> None:
        """Slot `slot` holds k / v ([1 or None, H, L, D], oldest first). Closed blocks wholly below `keep` (tokens
        already in this slot, unchanged) stay as they are: no second rounding of a kept prefix."""
        k, v = (k[0] if k.dim() == 4 else k), (v[0] if v.dim() == 4 else v)
        b0 = min(int(keep) // self.block, int(self.nc[slot]))
        self._put(slot, k[:, b0 * self.block:], v[:, b0 * self.block:], b0)

    def append(self, slot: int, k, v) -> None:
        """Eager: k / v [1 or None, H, T, D] after the slot's keys (any T; full blocks sealed)."""
        k, v = (k[0] if k.dim() == 4 else k), (v[0] if v.dim() == 4 else v)
        nt = int(self.nt[slot])
        self._put(slot, torch.cat([self.kt[slot, :, :nt], k.to(self.kt.dtype)], 1),
                  torch.cat([self.vt[slot, :, :nt], v.to(self.vt.dtype)], 1), int(self.nc[slot]))

    def truncate(self, slot: int, n: int) -> None:
        """Keep the first n keys: a closed block cut in two goes back to the tail (decoded)."""
        if n >= int(self.n[slot]):
            return
        B = self.block
        nb = n // B
        if nb < int(self.nc[slot]) and n % B:
            k, v = self.dense(slot)
            self.kt[slot, :, :n % B].copy_(k[:, nb * B:n])
            self.vt[slot, :, :n % B].copy_(v[:, nb * B:n])
        if nb < int(self.nc[slot]):
            self._free_from(slot, nb)
        self.nc[slot], self.nt[slot] = nb, n % B

    def export_closed(self, slot: int, b0: int = 0, b1: int | None = None) -> list:
        """[K, V] wire dicts (kv/pages.py) of the slot's closed blocks b0..b1: prefix store, TP / DP / machine transfer."""
        from qv_band.kv.pages import export_blocks
        b1 = int(self.nc[slot]) if b1 is None else b1
        return [export_blocks(self.pool, pg[slot, b0:b1], bw[slot, b0:b1], mn[slot, b0:b1], st[slot, b0:b1])
                for pg, bw, mn, st in ((self.kpg, self.kbw, self.kmin, self.kstep), (self.vpg, self.vbw, self.vmin, self.vstep))]

    def import_closed(self, slot: int, wires: list, b0: int = 0) -> None:
        """[K, V] wire dicts -> the slot's closed blocks from b0 on (the bytes as they are: no second rounding); the
        tail is left empty (the caller puts the rest with append)."""
        from qv_band.kv.pages import import_blocks
        self._free_from(slot, b0)
        nb = 0
        for w, pg, bw, mn, st in zip(wires, (self.kpg, self.vpg), (self.kbw, self.vbw), (self.kmin, self.vmin), (self.kstep, self.vstep)):
            p, b, lo, sp = import_blocks(self.pool, w)
            nb = b.shape[0]
            pg[slot, b0:b0 + nb].copy_(p)
            bw[slot, b0:b0 + nb].copy_(b)
            mn[slot, b0:b0 + nb].copy_(lo)
            st[slot, b0:b0 + nb].copy_(sp)
        self.nc[slot], self.nt[slot] = b0 + nb, 0

    def _read(self, which: int, sl, b0, b1, dtype):
        from qv_band.kv.pages import read_blocks
        pg, bw, mn, st = ((self.kpg, self.kbw, self.kmin, self.kstep), (self.vpg, self.vbw, self.vmin, self.vstep))[which]
        return read_blocks(self.pool, pg[sl, b0:b1], bw[sl, b0:b1], mn[sl, b0:b1], st[sl, b0:b1], self.block, dtype)

    def drop_front(self, nblk: int) -> list:
        """Slot 0 (the TP decoders' one sequence): the oldest nblk closed blocks out as [K, V] wire dicts (the bytes as
        they are: never decoded and rounded again), the rest shifted down (only the page table, min / step and bits
        move; the pages of the dropped blocks go back to the pool)."""
        wires = self.export_closed(0, 0, nblk)
        for pg, mn, st, bw in ((self.kpg, self.kmin, self.kstep, self.kbw), (self.vpg, self.vmin, self.vstep, self.vbw)):
            self.pool.release(pg[:, :nblk])
            for a in (pg, mn, st, bw):
                a[:, :a.shape[1] - nblk].copy_(a[:, nblk:].clone())
            pg[:, pg.shape[1] - nblk:] = -1
            bw[:, bw.shape[1] - nblk:] = 0
        self.nc.sub_(nblk).clamp_(min=0)
        return wires

    # -- graph side ---------------------------------------------------------------------------------------------------
    def _seal(self, seal) -> None:
        """Where seal [S]: encode the tail's first block into block nc, shift the tail down by a block, nc += 1.
        One gated launch per K / V (a slot that does not seal costs a flag read)."""
        B = self.block
        self._seal_ids(seal.to(torch.int32), self.nc.clamp(max=self.cap // B - 1))
        self.nc.copy_(torch.where(seal, self.nc + 1, self.nc))
        self.nt.copy_(torch.where(seal, self.nt - B, self.nt))

    def _seal_ids(self, sl, bi) -> None:
        """The two gated seal launches (K, V): slots with sl [S] int32 encode tail block 0 into block bi [S]."""
        from qv_band.kv.pages import scratch
        S, H, Bt, D = self.kt.shape
        B = self.block
        scr = scratch(self.kt.device, S * H * B * D)
        with qdev.device_ctx(self.kt.device):
            for t, pg, mn, st, bw in ((self.kt, self.kpg, self.kmin, self.kstep, self.kbw),
                                      (self.vt, self.vpg, self.vmin, self.vstep, self.vbw)):
                self._k.seal[(S, H)](t, self.pool.pool, self.pool.free, self.pool.top, pg, mn, st, bw, sl, bi,
                                     self.pool.short, scr, self.tau, self.floor, H, Bt, mn.shape[1], self.pool.PB,
                                     D=D, B=B, DB=32, CH=1024, num_warps=4)

    def push(self, k_new, v_new, active) -> None:
        """One key / value per slot (k_new [S, H, 1, D]) where active."""
        S, H, Bt, D = self.kt.shape
        a = active.view(S, 1, 1, 1)
        idx = self.nt.clamp(max=Bt - 1).view(S, 1, 1, 1).expand(S, H, 1, D)
        self.kt.scatter_(2, idx, torch.where(a, k_new.to(self.kt.dtype), self.kt.gather(2, idx)))
        self.vt.scatter_(2, idx, torch.where(a, v_new.to(self.vt.dtype), self.vt.gather(2, idx)))
        self.nt.copy_(torch.where(active, self.nt + 1, self.nt))
        self._seal(active & (self.nt >= self.block) & (self.nc < self.cap // self.block))

    # A decoder's attention layers hold the same positions (same nc / nt in every layer), so it plans a step's tail
    # write and length update ONCE on one layer's cache and hands the plan to every layer (fewer launches a step).
    def plan_write(self, n0, T: int):
        """The tail index of key positions n0[S] .. n0+T-1 (n0 >= lc), for write()."""
        S, H, Bt, D = self.kt.shape
        off = (n0 - self.nc * self.block).clamp(min=0)
        return (off.view(S, 1, 1, 1) + self._ar[:T].view(1, 1, T, 1)).clamp(max=Bt - 1).expand(S, H, T, D)

    def write(self, k, v, n0=None, idx=None) -> None:
        """k / v [S, H, T, D] at key positions n0[S] .. n0+T-1 (or at plan_write's idx; not counted until set_len)."""
        if idx is None:
            idx = self.plan_write(n0, k.shape[2])
        self.kt.scatter_(2, idx, k.to(self.kt.dtype))
        self.vt.scatter_(2, idx, v.to(self.vt.dtype))

    def plan_len(self, n):
        """For set_len(n): (seal flag int32, block to seal, nc after, nt after) -- at most one block sealed."""
        B = self.block
        nt = (n - self.nc * B).clamp(min=0, max=self.kt.shape[2])
        seal = (nt >= B) & (self.nc < self.cap // B)
        sl = seal.to(torch.int32)
        return sl, self.nc.clamp(max=self.cap // B - 1), self.nc + sl, nt - sl * B

    def set_len(self, n=None, plan=None) -> None:
        """n [S] = keys kept per slot after a step (written by write()), or plan_len(n) of a layer with the same counts."""
        sl, bi, nc, nt = self.plan_len(n) if plan is None else plan
        self._seal_ids(sl, bi)
        self.nc.copy_(nc)
        self.nt.copy_(nt)

    def write_rows(self, k, v, slot, j) -> None:
        """Ragged rows (a speculative verify): key / value row r (k [R, H, D]) at key position n[slot[r]] + j[r]
        (into the tail; not counted until commit)."""
        off = (self.n[slot] - self.lc[slot] + j).clamp(max=self.kt.shape[2] - 1)
        self.kt[slot, :, off] = k.to(self.kt.dtype)
        self.vt[slot, :, off] = v.to(self.vt.dtype)

    def commit(self, keep) -> None:
        """keep [S]: of the keys write_rows() put after n, the first keep[s] count (seals a full block)."""
        self.set_len(self.n + keep)

    def attn(self, q, vis, scale):
        """q [S, Hq, T, D]; vis [S, T] tail keys visible per query -> o fp32 [S, Hq, T, D], lse [S, Hq, T]."""
        return self._k.qvb8_attention(q, self, vis, scale)

    def dense(self, slot: int):
        """[H, n, D] of one slot (prompt reuse, spills, tests): the ids decoded + the tail."""
        nc, nt = int(self.nc[slot]), int(self.nt[slot])
        return [torch.cat([self._read(j, slot, 0, nc, t.dtype), t[slot, :, :nt]], 1) for j, t in enumerate((self.kt, self.vt))]

    def nbytes(self) -> int:
        return self.pool.nbytes() + sum(x.numel() * x.element_size() for x in (
            self.kmin, self.kstep, self.vmin, self.vstep, self.kt, self.vt, self.kbw, self.vbw, self.kpg, self.vpg))

    @staticmethod
    def bytes_for(slots, heads, cap, dim, dtype, block: int = 256, extra: int = 0) -> int:
        """What StaticQKV(slots, heads, cap, dim, dtype, block=block, extra=extra) allocates on the card."""
        cap = (int(cap) + block - 1) // block * block
        nb = cap // block
        es = torch.empty(0, dtype=dtype).element_size()
        host = os.environ.get("QV_KV_HOST") == "1"                          # --kv-host: pool, min and step are in host RAM
        pages = StaticQKV._pages(slots, heads, cap, block)[0] + 2 * slots * heads * 16
        card_pool = 0 if host else pages * (block * dim // 8) + 0
        return (card_pool + pages * 4 + (0 if host else slots * nb * heads * dim * 4 * 4)
                + 2 * slots * nb * heads * (1 + 64) + slots * heads * dim * 2 * (block + extra) * es + 16 * slots)


def conv_push(state, x, active) -> None:
    """state [S, K-1, C] (oldest first) <- drop the oldest row, append x [S, C], where active."""
    new = torch.cat([state[:, 1:], x.unsqueeze(1).to(state.dtype)], 1)
    state.copy_(torch.where(active.view(-1, 1, 1), new, state))


class StaticStepper:
    """Slots + the captured step of one target (one CUDA graph for every slot at once)."""

    def __init__(self, target, slots: int | None = None, max_len: int | None = None, shrink: bool = True,
                 reserve: int | None = None):
        self.t = target
        self.slots = int(slots or os.environ.get("QV_STATIC_SLOTS", "4"))
        self.max_len = int(max_len or os.environ.get("QV_STATIC_MAX_LEN", "32768"))
        # the slot buffers take what the card can spare AND leave QV_STATIC_RESERVE_GB free for prompts (eager prefill):
        # the context halves down to 1024 tokens, then the slots halve -- a full card (experts cached on it) gets fewer,
        # shorter slots. A target that says what its buffers take (static_bytes) is sized before anything is allocated.
        # reserve: bytes to leave free (measure_prefill_peak at engine start), at least QV_STATIC_RESERVE_GB
        reserve = max(float(os.environ.get("QV_STATIC_RESERVE_GB", "2")) * 2**30, float(reserve or 0))
        self.reserve = reserve
        dev = qdev.current_device()
        sizes, sl_ = [], self.slots
        while sl_ >= 1:
            ml = self.max_len
            while True:
                sizes.append((sl_, ml))
                if not shrink or ml <= 1024:
                    break
                ml //= 2
            if not shrink:
                break
            sl_ //= 2
        qdev.empty_cache()
        free_now = qdev.memory(dev)[0]
        if hasattr(self.t, "static_bytes"):
            fit = [z for z in sizes if self.t.static_bytes(*z) + reserve <= free_now]
            if not fit:
                raise RuntimeError(f"static decode: no room for {sizes[-1][0]} slot(s) of {sizes[-1][1]} tokens "
                                   f"({free_now / 2**30:.1f} GiB free, {reserve / 2**30:.1f} GiB kept for prompts)")
            sizes = fit
        why = ""
        for i, (sl_, ml) in enumerate(sizes):
            if i:
                print(f"[static] {self.slots} slots x {self.max_len} tokens {why}: trying {sl_} x {ml}", flush=True)
            self.slots, self.max_len = sl_, ml
            try:
                self.t.static_init(self.slots, self.max_len)
                qdev.empty_cache()
                if qdev.memory(dev)[0] >= reserve:
                    break
                why = "would leave less than the reserve free"
            except torch.OutOfMemoryError:
                why = "out of memory"
            if hasattr(self.t, "static_free"):
                self.t.static_free()
            qdev.empty_cache()
        else:
            raise RuntimeError(f"static decode: no room for {sizes[-1][0]} slot(s) of {sizes[-1][1]} tokens ({why})")
        self.free = list(range(self.slots))
        self.graph = None
        self.pool = qdev.pool_handle()        # the step / verify / commit graphs run one at a time
        from qv_band.engine.spec import SpecPlanner
        self.pgraph, self.vgraph, self.cg = {}, {}, {}      # speculative: proposal / verify / commit graphs
        self.planner = SpecPlanner()                       # their measured costs + the draft plan
        # a target whose step cannot be captured (e.g. experts fetched from host RAM on demand) says static_graphable =
        # False: its static step then runs eagerly (still the fixed slot buffers)
        self.use_graph = bool(getattr(target, "static_graphable", True))
        self.dev = self.t.st_tok.device

    def warm(self) -> None:
        """Capture now every graph decoding will use (the step; a speculative target's proposal / verify / commit), so
        the memory they take is there before the engine checks what prompts have left."""
        if self.use_graph and self.graph is None:
            self._capture()
        t = self.t
        if hasattr(t, "st_vtok") and not self.planner.vcost:
            self._spec_measure(0)
            t.st_acc.zero_()
            self._run(self.cg, 0, t.static_commit)
        qdev.synchronize(self.dev)

    def close(self) -> None:
        """Give everything back (graphs, slot buffers): the engine sizes again, smaller."""
        self.graph, self.pgraph, self.vgraph, self.cg = None, {}, {}, {}
        if hasattr(self.t, "static_free"):
            self.t.static_free()
        if getattr(self.t, "_qv_static_stepper", None) is self:
            self.t._qv_static_stepper = None
        qdev.synchronize(self.dev)
        qdev.empty_cache()

    def acquire(self):
        return self.free.pop(0) if self.free else None

    def release_all(self) -> None:
        for sl in range(self.slots):
            if sl not in self.free:
                self.release(sl)

    def release(self, slot: int) -> None:
        if slot is not None and slot not in self.free:
            self.free.append(slot)
            self.free.sort()
            self.planner.forget(slot)                    # the next request in this slot starts from the prior
            if callable(getattr(self.t, "static_release", None)):
                self.t.static_release(slot)              # what the target holds for the slot outside its buffers

    def load(self, slot: int, state) -> None:
        self.t.static_load(slot, state)

    def _capture(self):
        t = self.t
        t.st_active.zero_()                                  # warm-up and capture change nothing
        from qv_band.run.tp_common import capture_graph
        self.graph = capture_graph(self.dev, t.static_step, self.pool)

    def _graph(self, fn):
        """fn() captured (warm-up twice with no slot active: nothing changes), or None where the target is not capturable."""
        t = self.t
        if not self.use_graph:
            return None
        t.st_active.zero_()
        if hasattr(t, "st_acc"):
            t.st_acc.zero_()
        from qv_band.run.tp_common import capture_graph
        return capture_graph(self.dev, fn, self.pool)

    def _run(self, graphs, key, fn, costs=None):
        """Replay graphs[key] (captured on first use), or fn() eagerly where the target is not capturable. costs: a
        new graph is also timed into costs[key] (only for steps that do not advance a state: proposal, verify)."""
        import time
        t = self.t
        if key not in graphs:
            act, acc = t.st_active.clone(), t.st_acc.clone()
            graphs[key] = self._graph(fn)
            t.st_active.copy_(act)                           # (the capture's warm-up ran with no slot active, keep 0)
            t.st_acc.copy_(acc)
            if costs is not None:
                run = graphs[key].replay if graphs[key] is not None else fn
                run()
                qdev.synchronize(self.dev)
                t0 = time.perf_counter()
                run()
                qdev.synchronize(self.dev)
                self.planner.observe(costs, key, time.perf_counter() - t0, exact=True)
        (graphs[key].replay if graphs[key] is not None else fn)()

    # speculative step (engine/spec.py protocol), in phases: plan (the drafting card only) -> verify + commit (every card
    # of a Tensor Parallel group runs these two and _spec_measure in the same order: they hold the all-reduces;
    # engine/proc_tp._ProcStepper.spec sends them)
    @torch.no_grad()
    def spec(self, rows: dict, drafters: dict | None = None) -> dict:
        """{slot: (last token, (temperature, top_k, top_p))} -> {slot: tokens emitted (the accepted drafts + the target's
        next)}: greedy, or speculative sampling per slot. One proposal graph per number of slots (a step with a sampled
        slot proposes eagerly: its drafts are drawn); the verify runs RAGGED rows (each slot's last token + its drafts,
        back to back: no row for an idle slot), one graph per row count; one commit graph.
        drafters {slot: drafter plug-in}: the plug-ins draft (not the target), and see the rows the target kept
        (target.static_captured)."""
        from qv_band.kv.pages import check_room
        check_room(self.dev)                     # qvb8 KV pages for this step's seals (OOM of the step, else)
        if not self.planner.vcost:
            self._spec_measure(min(rows))
        order, drafts, dists = self._spec_plan(rows, drafters)
        R, inputs = self._spec_rows(order, rows, drafts)
        self._spec_load(inputs)
        self._spec_verify(R)
        out, keep = self._spec_accept(order, drafts, inputs, R, rows, dists)
        self._spec_commit(keep)
        self._plugin_observe(order, drafts, keep, drafters)
        return out

    def _plugin_plan(self, rows, drafters):
        """The plug-ins' drafts: (slots in order, {slot: drafts}, {slot: distributions or None})."""
        from qv_band.engine.spec import plugin_drafts
        order = sorted(rows)
        kmax = int(getattr(self.t, "static_max_draft", 0) or self.t.st_vtok.shape[0] // self.slots - 1)
        dr, ds = plugin_drafts(self.planner, [(drafters[sl], rows[sl][0], rows[sl][1], sl, kmax) for sl in order])
        return order, dict(zip(order, dr)), dict(zip(order, ds))

    def _plugin_observe(self, order, drafts, keep, drafters):
        """After the commit: each plug-in sees the rows its slot kept (first position, captured rows)."""
        if not drafters:
            return
        for sl in order:
            d = drafters[sl]
            if drafts[sl]:
                self.planner.feedback(sl, keep[sl] - 1, len(drafts[sl]))
                if hasattr(d, "feedback"):
                    d.feedback(keep[sl] - 1, len(drafts[sl]))
            if getattr(d, "capture_layers", None):         # (a drafter that reads no layers, e.g. n-gram, needs none)
                first, feats = self.t.static_captured(sl, keep[sl])
                d.observe_features(first, feats)

    @property
    def spec_margin(self) -> int:
        """Positions a speculative request needs past its last token (the verify writes them before the commit)."""
        t = self.t
        return t.st_vtok.shape[0] // self.slots + 1 if hasattr(t, "st_vtok") else 0

    @torch.no_grad()
    def _spec_measure(self, sl):
        """This card's costs (once): the proposal of one slot (a drafting card), a verify of 1..TV rows of slot sl
        (neither advances a state), each graph captured and timed."""
        t, P = self.t, self.planner
        Rm = t.st_vtok.shape[0]
        TV = Rm // self.slots
        t.st_active.zero_()
        t.st_active[sl] = True
        if hasattr(t, "static_propose"):
            t.st_pslot[0], t.st_panchor[0] = sl, 0
            self._run(self.pgraph, 1, lambda: t.static_propose(1), P.pcost)
        t.st_vtok.zero_()
        t.st_vslot.fill_(sl)
        t.st_vstart.zero_()
        for R in range(1, TV + 1):
            t.st_vj.copy_(torch.tensor(list(range(R)) + [TV] * (Rm - R)))
            t.st_vrow.copy_(torch.arange(Rm) < R)
            self._run(self.vgraph, R, lambda R=R: t.static_verify(R), P.vcost)
        print(f"[static] speculative step: proposal {P.pcost.get(1, 0.0) * 1e3:.1f} ms, verify " +
              ", ".join(f"{R} rows {P.vcost[R] * 1e3:.1f}" for R in sorted(P.vcost)) + " ms", flush=True)

    def _spec_plan(self, rows, drafters=None):
        """-> (slots in order, {slot: drafts to verify}, {slot: draft distributions or None}): the proposal (unless the
        planner skips it) + the plan. drafters: the plug-ins draft (_plugin_plan)."""
        if drafters:
            return self._plugin_plan(rows, drafters)
        t, P = self.t, self.planner
        order = sorted(rows)
        n = len(order)
        if not P.want_proposal():
            return order, {sl: [] for sl in order}, {sl: None for sl in order}
        t.st_pslot[:n].copy_(torch.tensor(order))
        t.st_panchor[:n].copy_(torch.tensor([rows[sl][0] for sl in order]))
        sps = [rows[sl][1] if rows[sl][1][0] > 0 else None for sl in order]
        if any(sps):
            t.static_propose(n, sps)                          # drawn drafts: eager
        else:
            self._run(self.pgraph, n, lambda: t.static_propose(n), P.pcost)
        dt, dp = t.st_draft[:n].cpu().tolist(), t.st_dprob[:n].cpu().tolist()
        k = P.plan(dp, t.static_max_draft)
        drafts = {sl: dt[i][:k[i]] for i, sl in enumerate(order)}
        dists = {sl: (list(t.st_ddist[i, :k[i]].unbind(0)) if sps[i] else None) for i, sl in enumerate(order)}
        return order, drafts, dists

    def _spec_rows(self, order, rows, drafts):
        """The verify's ragged rows as host lists (what a Tensor Parallel group sends its other cards)."""
        Rm = self.t.st_vtok.shape[0]
        TV = Rm // self.slots
        tok, slot, j, start = [], [], [], [0] * self.slots
        for sl in order:
            start[sl] = len(tok)
            seq = [rows[sl][0]] + drafts[sl]
            tok += seq
            slot += [sl] * len(seq)
            j += range(len(seq))
        R, pad = len(tok), Rm - len(tok)                      # rows past R: inactive, the padding row TV of a slot
        return R, (tok + [0] * pad, slot + [slot[0]] * pad, j + [TV] * pad, R, start, order)

    def _spec_load(self, inputs):
        t = self.t
        tok, slot, j, R, start, order = inputs
        Rm = t.st_vtok.shape[0]
        act = torch.zeros(self.slots, dtype=torch.bool)
        act[list(order)] = True
        t.st_active.copy_(act)
        t.st_vtok.copy_(torch.tensor(tok))
        t.st_vslot.copy_(torch.tensor(slot))
        t.st_vj.copy_(torch.tensor(j))
        t.st_vrow.copy_(torch.arange(Rm) < R)
        t.st_vstart.copy_(torch.tensor(start))

    def _spec_verify(self, R):
        t = self.t
        self._run(self.vgraph, R, lambda: t.static_verify(R), self.planner.vcost)

    def _spec_accept(self, order, drafts, inputs, R, rows, dists):
        from qv_band.engine.spec import verify_row
        start = inputs[4]
        lg = self.t.st_vlogits
        tgt = lg[:R].argmax(-1).cpu().tolist()
        out, keep = {}, [0] * self.slots
        for sl in order:
            d, r0, sp = drafts[sl], start[sl], rows[sl][1]
            a, nxt = verify_row(d, dists[sl], lg[r0:r0 + len(d) + 1], sp[0], sp[1], sp[2], True,
                                tgt[r0:r0 + len(d) + 1])
            out[sl], keep[sl] = d[:a] + [nxt], a + 1
        return out, keep

    def _spec_commit(self, keep):
        t = self.t
        t.st_acc.copy_(torch.tensor(keep))
        sl = [s for s, k in enumerate(keep) if k > 0]
        if sl and getattr(t, "static_commit_slots", None) is not None:    # only the slots that keep tokens (one graph
            A = len(sl)                                                   # per count; every TP rank has the same keep)
            t.st_cslot[:A].copy_(torch.tensor(sl))
            return self._run(self.cg, ("slots", A), lambda: t.static_commit_slots(A))
        self._run(self.cg, 0, t.static_commit)

    @torch.no_grad()
    def step(self, toks: dict) -> dict:
        """{slot: input token} -> {slot: logits [vocab] fp32} (views into the target's output buffer)."""
        from qv_band.kv.pages import check_room
        check_room(self.dev)                     # qvb8 KV pages for this step's seals (OOM of the step, else)
        t = self.t
        act = torch.zeros(self.slots, dtype=torch.bool)
        tok = torch.zeros(self.slots, dtype=torch.long)
        for sl, x in toks.items():
            act[sl], tok[sl] = True, int(x)
        if self.use_graph and self.graph is None:
            try:
                self._capture()
            except Exception as e:                       # noqa: BLE001 -- run the same step eagerly instead
                if guard.in_region():                    # several ranks: one alone must not go on eagerly
                    raise
                print(f"[static] CUDA graph capture failed ({e!r}): eager static steps", flush=True)
                self.use_graph, self.graph = False, None
                qdev.synchronize(self.dev)
        t.st_tok.copy_(tok, non_blocking=True)
        t.st_active.copy_(act, non_blocking=True)
        if self.graph is not None:
            self.graph.replay()
        else:
            t.static_step()
        return {sl: t.st_logits[sl] for sl in toks}


def free_bytes(target) -> int:
    """Free bytes on the target's tightest card (a Tensor Parallel target: target.free_bytes() over its cards)."""
    if hasattr(target, "free_bytes"):
        return int(target.free_bytes())
    dev = torch.device(getattr(getattr(target, "m", None), "device", "cuda"))
    qdev.empty_cache()
    return int(qdev.memory(dev)[0])


def size_stepper(target, prefill_tokens: int):
    """The engine's static stepper, sized so that a prompt still fits: one real prefill of `prefill_tokens` measured
    first (nothing else allocated: a measurement must not run out of memory -- on a Tensor Parallel group that stops
    every card), then slots sized and every decode graph captured (warm); while the tightest card has less than 1.25x
    that peak free, everything is given back and the slots shrink (context halves to 1024, then the slots halve).
    None: no room."""
    slots = int(os.environ.get("QV_STATIC_SLOTS", "4"))
    max_len = int(os.environ.get("QV_STATIC_MAX_LEN", "32768"))
    peak = measure_prefill_peak(target, prefill_tokens)
    while True:
        st = get_stepper(target, reserve=int(1.25 * peak), slots=slots, max_len=max_len)
        st.warm()
        free = free_bytes(target)
        if free >= 1.25 * peak:
            from qv_band.kv.block_qkv import BlockQKV
            BlockQKV.take_note()                         # the warm-up's seals are not a request's KV widths
            print(f"[static] {st.slots} slots x {st.max_len} tokens, graphs captured; a {prefill_tokens}-token prefill "
                  f"peaks at {peak / 2**30:.2f} GiB, {free / 2**30:.2f} GiB free", flush=True)
            return st
        slots, max_len = st.slots, st.max_len
        print(f"[static] {slots} slots x {max_len} tokens leave {free / 2**30:.2f} GiB free, a prefill needs "
              f"{1.25 * peak / 2**30:.2f}: smaller", flush=True)
        st.close()
        if max_len > 1024:
            max_len //= 2
        elif slots > 1:
            slots //= 2
        else:
            return None


def measure_prefill_peak(target, tokens: int) -> int:
    """Bytes one eager prefill of `tokens` tokens takes above what the cards hold now, on the card where it is most
    (a Tensor Parallel target: target.prefill_peak over its cards) -- the room the static slots must leave free for
    prompts. A scratch state, dropped after."""
    if hasattr(target, "prefill_peak"):
        return int(target.prefill_peak(tokens))
    dev = torch.device(getattr(getattr(target, "m", None), "device", "cuda"))
    qdev.synchronize(dev)
    qdev.empty_cache()
    base = qdev.allocated(dev)
    qdev.reset_peak(dev)
    st = target.new_state()
    target.forward([(st, [0] * int(tokens))])
    qdev.synchronize(dev)
    peak = qdev.peak(dev) - base
    del st
    qdev.empty_cache()
    return int(peak)


def get_stepper(target, reserve: int | None = None, slots: int | None = None, max_len: int | None = None):
    """The target's ONE stepper (created on first use; None when the target has no static decode).
    Shared by the batch engine and the one-request paths (image chats): slots are taken from the same pool."""
    st = getattr(target, "_qv_static_stepper", None)
    if st is None and (hasattr(target, "static_init") or hasattr(target, "static_stepper")):
        st = (target.static_stepper(reserve, slots, max_len) if hasattr(target, "static_stepper")
              else StaticStepper(target, slots, max_len, reserve=reserve))
        target._qv_static_stepper = st
    return st


class SlotDecode:
    """One request's decode after its prompt: through a static slot when one is free and the context fits, else the
    target's eager forward. dec(token) -> logits [vocab] fp32; dec.spec(token) -> tokens (a greedy request of a target
    that drafts by itself, engine/spec.py: the accepted drafts + the target's next); close() frees the slot."""

    def __init__(self, target, state, context: int, speculative: bool = False):
        self.t, self.state, self.slot, self.st = target, state, None, None
        self.speculative = speculative and getattr(target, "spec_propose", None) is not None
        try:
            st = get_stepper(target)
        except Exception as e:                           # noqa: BLE001 -- eager keeps working
            print(f"[static] off: {e!r}", flush=True)
            st = None
        margin = st.spec_margin if st is not None and self.speculative else 0
        if st is not None and context + margin <= st.max_len and \
                (not self.speculative or getattr(target, "static_verify", None) is not None):
            slot = st.acquire()
            if slot is not None:
                st.load(slot, state)
                self.st, self.slot, self.state = st, slot, None
        if self.speculative and self.slot is None:
            from qv_band.engine.spec import SpecPlanner
            self.planner = getattr(target, "_qv_spec_planner", None) or SpecPlanner()
            target._qv_spec_planner = self.planner         # one eager cost table per target

    def __call__(self, tok):
        if self.slot is not None:
            return self.st.step({self.slot: tok})[self.slot]
        return self.t.forward([(self.state, [tok])])[0]

    def spec(self, tok, sp=(0.0, 0, 1.0)) -> list:
        """tok: the last token; sp: (temperature, top_k, top_p) -> tokens emitted (greedy or speculative sampling)."""
        if self.slot is not None:
            return self.st.spec({self.slot: (tok, sp)})[self.slot]
        from qv_band.engine.spec import eager_step
        return eager_step(self.t, self.planner, [(self.state, tok, sp)])[0]

    def close(self):
        if self.slot is not None:
            self.st.release(self.slot)
            self.slot = None
