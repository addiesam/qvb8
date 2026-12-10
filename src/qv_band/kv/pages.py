"""Page pool of the qvb8 KV store (engine/static_decode.StaticQKV, kv/block_qkv.BlockQKV).

A closed (block, head) of width b bits is one stream of b * B * D / 8 bytes (kv/codec.py) = b PAGES of B * D / 8 bytes,
so the card holds exactly the bits the certificate needs (6..16), not a fixed 8- or 16-bit slot. A page table
[..., 16] int32 lists the pages of each (block, head) in stream order (-1 = none). Free pages are a stack:
free[0:top] on the device. Sealing inside a CUDA graph pops from it with one atomic (backends/cuda/
static_decode_kernels._seal_kernel); eager code allocates and releases with torch ops (no sync but the counts).

Size: `pages` is chosen by the owner from a mean-bits budget (QV_KV_POOL_BITS, default 8 = the old 8-bit store's
memory, never more). Running short is an out-of-memory of the request that needs the pages (torch.OutOfMemoryError):
the server's OOM path stops that job, frees its pages and keeps serving (rules: no silent limit, never an
uncertified block).
"""
from __future__ import annotations

import os
import weakref

import torch

MAX_BITS = 16
KV_FORMAT = "qvb8-paged-6to16-v1"     # in every prefix signature: a saved prefix of another layout is never read as this one


def format_tag() -> str:
    return f"{KV_FORMAT}-floor6"
_REG: dict = {}                    # device -> [tops int32 [N], need int32 [N], short int32 [N], used, pools]: every pool of
                                   # the device in one array, so the engine checks them all with ONE read per step


def _key(device) -> str:
    d = torch.device(device)
    if d.type == "cuda" and d.index is None:
        d = torch.device("cuda", torch.cuda.current_device())
    return str(d)


def _slot(dev: torch.device, need: int):
    """An entry of the device's registry. A dead pool's entry is reused; the arrays never move while any entry is live
    (captured graphs hold views of them): they grow only when no pool of the device is alive."""
    dev = torch.device(_key(dev))
    r = _REG.get(str(dev))
    if r is not None:
        for i, ref in enumerate(r[4]):
            if ref is not None and ref() is None:              # reuse (None = a pool being made)
                r[1][i] = need
                r[2][i] = 0
                return r, i
        if r[3] >= r[0].numel() and any(ref is None or ref() is not None for ref in r[4]):
            raise RuntimeError(f"qvb8 KV page pools: more than {r[0].numel()} live pools on {dev}")
    if r is None or r[3] >= r[0].numel():
        n = 4096 if r is None else 2 * r[0].numel()
        r = [torch.zeros(n, dtype=torch.int32, device=dev), torch.zeros(n, dtype=torch.int32, device=dev),
             torch.zeros(n, dtype=torch.int32, device=dev), 0, []]
        _REG[str(dev)] = r
    i = r[3]
    r[3] += 1
    r[1][i] = need
    r[4].append(None)
    return r, i


def check_room(device) -> None:
    """Before a graph step: every pool of the device has its reserve free (a seal pops at most S * H * 2 * 16 pages
    per step), else the OOM of the request that would need them. One device read."""
    r = _REG.get(_key(device))
    if r is None or not r[3]:
        return
    n = r[3]
    bad = ((r[0][:n] < r[1][:n]) | (r[2][:n] > 0)).nonzero()
    if bad.numel():
        ref = r[4][int(bad[0, 0])]
        pool = ref() if ref is not None else None
        if pool is None:
            return
        if int(pool.short.item()):                         # a seal found no pages (a step ran without this check)
            pool.short.zero_()
            raise torch.OutOfMemoryError("qvb8 KV page pool: a block could not be sealed (no free pages); the step's "
                                         "requests are dropped")
        pool.need(int(pool.reserve), "the next step's seals")


def check_room_tp(device, tp=None) -> None:
    """check_room for a step that several Tensor Parallel ranks run together: each rank's pools differ (its own heads), so
    the ranks agree first (one all-reduce of "short here") and EVERY rank raises the same OOM -- one rank alone raising
    would leave the others waiting in their next collective."""
    if tp is None or getattr(tp, "world", 1) <= 1:
        return check_room(device)
    bad = torch.zeros(1, dtype=torch.float32, device=device)
    try:
        check_room(device)
    except torch.OutOfMemoryError:
        bad.fill_(1.0)
    if float(tp.all_reduce(bad).item()) > 0:
        raise torch.OutOfMemoryError("qvb8 KV page pool full on a card of this Tensor Parallel group: the step's "
                                     "requests are dropped on every card")


def floor_bits() -> int:
    """The narrowest width, the same for the eager encoder and the seal kernel."""
    return 6


def pool_bits() -> float:
    """Mean bits per element the pool is sized for (QV_KV_POOL_BITS; default 8)."""
    return float(os.environ.get("QV_KV_POOL_BITS", "8"))


class PagePool:
    def __init__(self, pages: int, page_bytes: int, device, host: bool = False, reserve: int = 0, register: bool = True):
        """reserve = the most pages one graph step can pop (check_room keeps that many free)."""
        self.PB = int(page_bytes)
        self.reserve = int(reserve)
        self.NP = max(1, int(pages) + self.reserve)
        self._host = host
        if host:                                            # --kv-host: pinned host RAM the card reads in place
            from qv_band.common.host_alias import host_tensor
            self.pool = host_tensor((self.NP, self.PB), torch.uint8, device)
        else:
            self.pool = torch.zeros(self.NP, self.PB, dtype=torch.uint8, device=device)
        dev = torch.device(device)
        self.free = torch.arange(self.NP - 1, -1, -1, dtype=torch.int32, device=dev)   # pops page 0 first
        if register:                                        # a graph store: checked by check_room
            r, i = _slot(dev, self.reserve)
            r[4][i] = weakref.ref(self)
            self._bind(r, i)
        else:                                               # an eager store (it grows instead)
            self._need = torch.zeros(1, dtype=torch.int32, device=dev)
            self.top = torch.zeros(1, dtype=torch.int32, device=dev)
            self.short = torch.zeros(1, dtype=torch.int32, device=dev)
        self.top.fill_(self.NP)

    def _bind(self, r, i):
        self._need = r[1][i:i + 1]
        self.top = r[0][i:i + 1]                          # views into the device's registry
        self.short = r[2][i:i + 1]

    def __del__(self):
        try:
            self._need.zero_()                            # a dead pool never fails check_room
            self.short.zero_()
        except Exception:
            pass

    def nbytes(self) -> int:
        return self.pool.numel() + self.free.numel() * 4 + 4

    def n_free(self) -> int:
        return int(self.top.item())

    def need(self, n: int, what: str = "") -> None:
        """Raise the OOM of the request that needs n more free pages than there are."""
        have = self.n_free()
        if have < n:
            raise torch.OutOfMemoryError(
                f"qvb8 KV page pool full{(' (' + what + ')') if what else ''}: {n} pages needed, {have} of {self.NP} free "
                f"({self.PB} B each; pool sized for {pool_bits():g} mean bits, QV_KV_POOL_BITS)")

    def alloc(self, n: int) -> torch.Tensor:
        """n page ids (int32, device), popped from the stack."""
        if n <= 0:
            return torch.empty(0, dtype=torch.int32, device=self.free.device)
        self.need(n + self.reserve)                         # eager use never eats the graph seals' reserve
        t = self.n_free()
        out = self.free[t - n:t].flip(0).clone()
        self.top.fill_(t - n)
        return out

    def release(self, pages: torch.Tensor) -> None:
        """Pages (any shape, -1 ignored) back onto the stack."""
        p = pages.reshape(-1)
        p = p[p >= 0].to(torch.int32)
        if p.numel():
            t = self.n_free()
            self.free[t:t + p.numel()].copy_(p)
            self.top.fill_(t + p.numel())

    def grow(self, pages: int) -> None:
        """Eager only (no graph holds this pool): at least `pages` pages in all; ids of used pages stay."""
        if pages <= self.NP:
            return
        old, n0 = self.pool, self.NP
        host = self._host
        if host:
            from qv_band.common.host_alias import host_tensor
            self.pool = host_tensor((pages, self.PB), torch.uint8, old.device)
        else:
            self.pool = torch.zeros(pages, self.PB, dtype=torch.uint8, device=old.device)
        self.pool[:n0].copy_(old)
        t = self.n_free()
        free = torch.empty(pages, dtype=torch.int32, device=self.free.device)
        free[:t].copy_(self.free[:t])
        free[t:t + pages - n0] = torch.arange(pages - 1, n0 - 1, -1, dtype=torch.int32, device=free.device)
        self.free, self.NP = free, pages
        self.top.fill_(t + pages - n0)

    def write(self, pages: torch.Tensor, stream: torch.Tensor) -> None:
        """stream uint8 [len(pages) * PB] -> those pages, in order."""
        self.pool[pages.long()] = stream.view(-1, self.PB).to(self.pool.device)

    def read(self, pages: torch.Tensor) -> torch.Tensor:
        """The stream of these pages (uint8 [len * PB])."""
        return self.pool[pages.long()].reshape(-1)


_SCR: dict = {}
_OLD: list = []


def scratch(device, n: int) -> torch.Tensor:
    """One int32 scratch per device for the seal kernel's ids (seals run one after another on a stream); grown only
    before a graph is captured (the first seal of each store runs in the warm-up)."""
    k = _key(device)
    t = _SCR.get(k)
    if t is None or t.numel() < n:
        t = _SCR[k] = torch.empty(n, dtype=torch.int32, device=k)
        _OLD.append(t)                                    # a captured graph may hold an older one: never freed
    return t


# -- the ONE wire format of closed qvb8 KV blocks (prefix store, static slot load, TP / DP / machine transfer) ------
# {"bits": uint8 [nb, H], "mn", "st": fp32 [nb, H, D], "data": uint8 [sum(bits), PB]}: the pages of each (block, head)
# in (block, head) order -- exactly the certified bytes, the same on every machine and rank (a TP rank sends its heads).

def export_blocks(pool: PagePool, pg, bw, mn, st) -> dict:
    """pg [nb, H, 16], bw [nb, H], mn / st [nb, H, D] of some blocks -> the wire dict (data copied out of the pool)."""
    nbits = bw.to(torch.int64)
    keep = torch.arange(16, device=pg.device) < nbits.unsqueeze(-1)
    pages = pg[keep]
    return {"bits": bw.clone(), "mn": mn.clone(), "st": st.clone(), "PB": pool.PB,
            "data": pool.pool[pages.long().to(pool.pool.device)].clone() if pages.numel() else
            torch.empty(0, pool.PB, dtype=torch.uint8, device=pool.pool.device)}


def import_blocks(pool: PagePool, w: dict):
    """The wire dict -> (pg [nb, H, 16] int32, bw, mn, st) with fresh pages of `pool` holding the data."""
    if int(w.get("PB", pool.PB)) != pool.PB:
        raise ValueError(f"qvb8 KV blocks of {w['PB']}-byte pages into a pool of {pool.PB}-byte pages")
    bw = w["bits"].to(pool.free.device)
    nbits = bw.to(torch.int64)
    n = int(nbits.sum())
    pages = pool.alloc(n)
    k16 = torch.arange(16, device=pages.device)
    start = (nbits.flatten().cumsum(0) - nbits.flatten()).view_as(nbits)
    keep = k16 < nbits.unsqueeze(-1)
    pg = torch.full((*bw.shape, 16), -1, dtype=torch.int32, device=pages.device)
    if n:
        pg[keep] = pages[(start.unsqueeze(-1) + k16)[keep]]
        pool.pool[pages.long().to(pool.pool.device)] = w["data"].to(pool.pool.device)
    return pg, bw, w["mn"], w["st"]


def pack_to_pages(pool: PagePool, x: torch.Tensor, tau: float, floor: int, dtype):
    """x [H, nb, B, D] dense blocks -> encoded (kv/codec.encode_blocks) into fresh pages:
    (pg [nb, H, 16], bw [nb, H] uint8, mn, st [nb, H, D])."""
    return import_blocks(pool, encode_wire(x, tau, floor, dtype, pool.PB))


def read_blocks(pool: PagePool, pg, bw, mn, st, B: int, dtype):
    """pg [nb, H, 16] ... -> dense [H, nb * B, D] (decoded as the kernels decode)."""
    from qv_band.kv.codec import decode_blocks
    nb, H = bw.shape
    D = mn.shape[-1]
    if not nb:
        return torch.zeros(H, 0, D, dtype=dtype, device=mn.device)
    streams = pool.pool[pg.clamp(min=0).long().to(pool.pool.device)].reshape(nb, H, -1).transpose(0, 1)
    return decode_blocks(streams.to(mn.device), bw.transpose(0, 1), mn.transpose(0, 1), st.transpose(0, 1), B, D, dtype)


def wire_heads(w: dict) -> list:
    """A wire dict of H heads -> H wire dicts of one head each (the pages of head h, in block order)."""
    bits = w["bits"]
    nb, H = bits.shape
    nbits = bits.to(torch.int64).cpu()
    start = (nbits.flatten().cumsum(0) - nbits.flatten()).view(nb, H)
    out = []
    for h in range(H):
        rows = [torch.arange(int(start[b, h]), int(start[b, h] + nbits[b, h])) for b in range(nb)]
        idx = torch.cat(rows) if rows else torch.empty(0, dtype=torch.int64)
        out.append({"bits": bits[:, h:h + 1].clone(), "mn": w["mn"][:, h:h + 1].clone(), "st": w["st"][:, h:h + 1].clone(),
                    "PB": w["PB"], "data": w["data"][idx.to(w["data"].device)].clone()})
    return out


def wire_join(ws: list) -> dict:
    """One-head (or any-head) wire dicts of the same blocks -> one wire dict, heads in the given order."""
    if len(ws) == 1:
        return ws[0]
    bits = torch.cat([w["bits"] for w in ws], 1)
    nb = bits.shape[0]
    parts, offs = [], [0] * len(ws)
    per = [w["bits"].to(torch.int64).cpu() for w in ws]
    for b in range(nb):                                                    # (block, head) order
        for i, w in enumerate(ws):
            for hh in range(per[i].shape[1]):
                n = int(per[i][b, hh])
                parts.append(w["data"][offs[i]: offs[i] + n])
                offs[i] += n
    data = torch.cat(parts) if parts else ws[0]["data"][:0]
    return {"bits": bits, "mn": torch.cat([w["mn"] for w in ws], 1), "st": torch.cat([w["st"] for w in ws], 1),
            "PB": ws[0]["PB"], "data": data}


# ---- wires without a pool: the host KV of the TP decoders (run/tp_coldkv) and saved prefixes ----------------------------
def encode_wire(x: torch.Tensor, tau: float, floor: int, dtype, PB: int) -> dict:
    """x [H, nb, B, D] dense blocks -> one wire dict (as export_blocks gives), no pool involved."""
    from qv_band.kv.codec import encode_blocks, pack_block_ids
    H, nb, B, D = x.shape
    bits, lo, sp, qi, _ = encode_blocks(x, tau, floor, dtype)
    stream = pack_block_ids(qi, bits).transpose(0, 1)                        # [nb, H, 16 * PB]
    bt = bits.transpose(0, 1).contiguous()
    keep = torch.arange(16, device=x.device) < bt.to(torch.int64).unsqueeze(-1)
    return {"bits": bt, "mn": lo.transpose(0, 1).contiguous(), "st": sp.transpose(0, 1).contiguous(), "PB": PB,
            "data": stream.reshape(nb, H, 16, PB)[keep]}


def _wire_pages(bw: torch.Tensor) -> torch.Tensor:
    """bits [nb, H] of a wire -> pg [nb, H, 16]: the wire's own page rows, in order (block, head, page)."""
    nbits = bw.to(torch.int64)
    start = (nbits.flatten().cumsum(0) - nbits.flatten()).view_as(nbits)
    k16 = torch.arange(16, device=bw.device)
    pg = start.unsqueeze(-1) + k16
    return torch.where(k16 < nbits.unsqueeze(-1), pg, torch.full_like(pg, -1))


def decode_wire(w: dict, B: int, dtype, device) -> torch.Tensor:
    """A wire dict -> dense [H, nb * B, D] on `device`, decoded as the kernels decode (no pool pages taken)."""
    from types import SimpleNamespace
    bw = w["bits"].to(device, non_blocking=True)
    src = SimpleNamespace(pool=w["data"].to(device, non_blocking=True))
    return read_blocks(src, _wire_pages(bw), bw, w["mn"].to(device, non_blocking=True),
                       w["st"].to(device, non_blocking=True), B, dtype)


def wire_blocks(w: dict, b0: int, b1: int) -> dict:
    """Blocks [b0, b1) of a wire dict (views where possible; its data rows are in block order)."""
    nbits = w["bits"].to(torch.int64).sum(1).cpu()
    r0, r1 = int(nbits[:b0].sum()), int(nbits[:b1].sum())
    return {"bits": w["bits"][b0:b1], "mn": w["mn"][b0:b1], "st": w["st"][b0:b1], "PB": w["PB"], "data": w["data"][r0:r1]}


def wire_cat(ws: list) -> dict:
    """Wire dicts of consecutive blocks (same heads) -> one wire dict."""
    full = [w for w in ws if w["bits"].shape[0]]
    if len(full) <= 1:
        return full[0] if full else ws[0]
    ws = full
    dev = ws[0]["data"].device
    return {k: torch.cat([w[k].to(dev) for w in ws]) for k in ("bits", "mn", "st", "data")} | {"PB": ws[0]["PB"]}


def wire_to(w: dict, device=None, pin: bool = False) -> dict:
    """A wire dict on `device`, or in pinned host RAM (pin)."""
    def mv(t):
        if pin:
            h = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            h.copy_(t)
            return h
        return t.to(device, non_blocking=True)
    return {k: (mv(v) if torch.is_tensor(v) else v) for k, v in w.items()}
