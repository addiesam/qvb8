"""The Triton kernels of engine/static_decode.py: KV window move, qvb8 block seal, conv-state commit."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _window_move(k_ptr, v_ptr, n_ptr, act_ptr, H, BUF, KEEP, T, D: tl.constexpr, BR: tl.constexpr):
    """Slot s active with no room for T more keys (n + T > BUF): rows [n - KEEP, n) -> [0, KEEP), of every head.
    Ascending chunks, the source n - KEEP > BR rows ahead of the destination (WINDOW_SPARE >= BR + T) and a barrier per
    chunk (the warps of a program are not in step), so the in-place move never reads a row already written."""
    pid = tl.program_id(0)
    s = pid // H
    n = tl.load(n_ptr + s)
    if (tl.load(act_ptr + s) != 0) & (n + T > BUF):
        base = pid.to(tl.int64) * BUF * D
        rd = tl.arange(0, D)
        for r0 in range(0, KEEP, BR):
            r = r0 + tl.arange(0, BR)
            m = (r < KEEP)[:, None]
            src = base + (r + n - KEEP)[:, None] * D + rd[None, :]
            dst = base + r[:, None] * D + rd[None, :]
            kk = tl.load(k_ptr + src, mask=m)
            vv = tl.load(v_ptr + src, mask=m)
            tl.debug_barrier()                            # every warp has read this chunk before any writes it
            tl.store(k_ptr + dst, kk, mask=m)
            tl.store(v_ptr + dst, vv, mask=m)

@triton.jit
def _dec(mn, q, st):
    """THE decode of every reader and of the certificate: min + id * step, multiply and add rounded separately (no
    FMA), as torch and the CUDA kernels (__fmul_rn / __fadd_rn) compute it -- the certified value is the value read."""
    return libdevice.add_rn(mn, libdevice.mul_rn(q, st))


@triton.jit
def _enc_err(x, lo, hi, levels, ty: tl.constexpr):
    """The worst |decode - x| of a [B, DB] tile at `levels` ids per channel (decode = (lo + id * step) cast to `ty`)."""
    step = (hi - lo) / levels
    q = libdevice.rint(libdevice.div_rn(x - lo[None, :], tl.maximum(step, 1e-30)[None, :]))
    q = tl.where(step[None, :] > 0, tl.minimum(tl.maximum(q, 0.0), levels), 0.0)
    rec = _dec(lo[None, :], q, step[None, :]).to(ty).to(tl.float32)
    return tl.max(tl.abs(rec - x))


@triton.jit
def _blk_err(tb, r, levels, D: tl.constexpr, DB: tl.constexpr, ty: tl.constexpr):
    e = 0.0
    for d0 in range(0, D, DB):
        d = d0 + tl.arange(0, DB)
        x = tl.load(tb + r[:, None] * D + d[None, :]).to(tl.float32)
        e = tl.maximum(e, _enc_err(x, tl.min(x, 0), tl.max(x, 0), levels, ty))
    return e


@triton.jit
def _seal_kernel(t_ptr, pool_ptr, free_ptr, top_ptr, pg_ptr, mn_ptr, st_ptr, bw_ptr, seal_ptr, bi_ptr, short_ptr, scr_ptr,
                 tau, floor, H, BT, NB, PB, D: tl.constexpr, B: tl.constexpr, DB: tl.constexpr, CH: tl.constexpr):
    """Slot s sealing: tail rows [0, B) of head h -> block bi[s]. Width b = the smallest in floor..16 for which every
    element decodes within tau ((min + id * step) cast to the tail dtype; tau <= 0: 16); b pages popped from the free
    stack (one atomic), listed in the page table pg [S, NB, H, 16]; the ids written as ONE LSB-first stream over those
    pages (kv/codec.py); per-channel min / step; then tail rows [B, BT) move down by B. No pages left (the engine
    checks before each step, so only a bug gets here): bw = 0 and short += 1, the engine raises the request's OOM."""
    s, h = tl.program_id(0), tl.program_id(1)
    if tl.load(seal_ptr + s) != 0:
        ty = t_ptr.dtype.element_ty
        r = tl.arange(0, B)
        tb = t_ptr + ((s * H + h) * BT).to(tl.int64) * D
        w = 0.0
        for d0 in range(0, D, DB):
            d = d0 + tl.arange(0, DB)
            x = tl.load(tb + r[:, None] * D + d[None, :]).to(tl.float32)
            w = tl.maximum(w, tl.max(tl.max(x, 0) - tl.min(x, 0)))
        lb = tl.ceil(tl.log2(w / (2.0 * tl.maximum(tau, 1e-30)) + 1.0)).to(tl.int32)
        bits = tl.where(tau > 0, tl.minimum(tl.maximum(lb, floor), 16), 16)
        e = _blk_err(tb, r, ((1 << bits) - 1).to(tl.float32), D, DB, ty)
        while (tau > 0) & (bits < 16) & (e > tau):
            bits += 1
            e = _blk_err(tb, r, ((1 << bits) - 1).to(tl.float32), D, DB, ty)
        bi = tl.load(bi_ptr + s)
        blk = (s * NB + bi) * H + h
        old = tl.atomic_add(top_ptr, -bits)
        k16 = tl.arange(0, 16)
        if old < bits:
            tl.atomic_add(top_ptr, bits)
            tl.atomic_add(short_ptr, 1)
            tl.store(bw_ptr + blk, 0)
            tl.store(pg_ptr + blk * 16 + k16, tl.full([16], -1, tl.int32))
        else:
            pages = tl.load(free_ptr + old - 1 - k16, mask=k16 < bits, other=-1)
            tl.store(pg_ptr + blk * 16 + k16, pages)
            tl.store(bw_ptr + blk, bits.to(tl.uint8))
            levels = ((1 << bits) - 1).to(tl.float32)
            scr = scr_ptr + ((s * H + h).to(tl.int64)) * B * D
            for d0 in range(0, D, DB):
                d = d0 + tl.arange(0, DB)
                x = tl.load(tb + r[:, None] * D + d[None, :]).to(tl.float32)
                lo = tl.min(x, 0)
                step = (tl.max(x, 0) - lo) / levels
                q = libdevice.rint(libdevice.div_rn(x - lo[None, :], tl.maximum(step, 1e-30)[None, :]))
                q = tl.where(step[None, :] > 0, tl.minimum(tl.maximum(q, 0.0), levels), 0.0)
                tl.store(scr + r[:, None] * D + d[None, :], q.to(tl.int32))
                pb = blk.to(tl.int64) * D + d
                tl.store(mn_ptr + pb, lo)
                tl.store(st_ptr + pb, step)
            tl.debug_barrier()
            nby = bits * PB                                               # the stream's bytes = bits pages
            n = B * D
            for j0 in range(0, nby, CH):
                j = j0 + tl.arange(0, CH)
                jm = j < nby
                bit0 = j.to(tl.int64) * 8
                e0 = bit0 // bits
                off = bit0 - e0 * bits
                i0 = tl.load(scr + e0, mask=jm & (e0 < n), other=0).to(tl.int64)
                i1 = tl.load(scr + e0 + 1, mask=jm & (e0 + 1 < n), other=0).to(tl.int64)
                i2 = tl.load(scr + e0 + 2, mask=jm & (e0 + 2 < n), other=0).to(tl.int64)
                wd = i0 | (i1 << bits) | (i2 << (2 * bits))
                pg = tl.load(pg_ptr + blk * 16 + j // PB, mask=jm, other=0)
                tl.store(pool_ptr + pg.to(tl.int64) * PB + j % PB, ((wd >> off) & 255).to(tl.uint8), mask=jm)
            tl.debug_barrier()
        for i in range(0, BT - B):                       # the rows past the block (a speculative step's extra) move down
            for d0 in range(0, D, DB):
                d = d0 + tl.arange(0, DB)
                tl.store(tb + i * D + d, tl.load(tb + (B + i) * D + d))


@triton.jit
def _conv_commit_kernel(st_ptr, sc_ptr, keep_ptr, TS, C, K1: tl.constexpr, BC: tl.constexpr):
    s = tl.program_id(0)
    keep = tl.load(keep_ptr + s)
    if keep > 0:
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        m = c < C
        for i in tl.static_range(K1):                    # row i <- row keep+i of [state (K1) | scratch]: ascending,
            jj = keep + i                                # the source always ahead (keep >= 1), one thread per column
            a = tl.load(st_ptr + (s * K1 + jj) * C + c, mask=m & (jj < K1), other=0.0)
            b = tl.load(sc_ptr + (s * TS + jj - K1) * C + c, mask=m & (jj >= K1), other=0.0)
            tl.store(st_ptr + (s * K1 + i) * C + c, tl.where(jj < K1, a, b), mask=m)


window_move, seal = _window_move, _seal_kernel          # the names of the kernel table (Backend.named_kernels)


def conv_commit(state, scratch, keep) -> None:
    """A speculative step's conv history: state [S, K-1, C] fp32 <- the last K-1 of [state | the first keep[s] inputs
    in scratch [S, Ts, C]] (keep 0: unchanged). One launch."""
    from qv_band.backends import device as qdev
    S, K1, C = state.shape
    with qdev.device_ctx(state.device):
        _conv_commit_kernel[(S, -(-C // 512))](state, scratch, keep, scratch.shape[1], C, K1=K1, BC=512, num_warps=4)


@triton.jit
def _ld_ids(pool_ptr, pg_ptr, PB: tl.constexpr, bits, idx, m):
    """The ids at element idx = row * D + channel (any shape) of one (block, head): its stream is LSB-first over the
    pages listed at pg_ptr (16 int32, kv/pages.py), element i at bit i * bits (6..16, so at most 3 bytes)."""
    bit = idx.to(tl.int32) * bits                                        # < 16 * B * D: int32 (PB a power of two: shifts)
    by = bit >> 3
    sh = bit & 7
    end = bits * PB
    w = (sh * 0).to(tl.int32)
    for k in tl.static_range(3):
        b = by + k
        mk = m & (b < end)
        pg = tl.load(pg_ptr + b // PB, mask=mk, other=0)
        v = tl.load(pool_ptr + pg.to(tl.int64) * PB + b % PB, mask=mk, other=0).to(tl.int32)
        w = w | (v << (8 * k))
    return (w >> sh) & ((1 << bits) - 1)


@triton.jit
def _qvb8_gather_kernel(pool_ptr, pg_ptr, mn_ptr, st_ptr, bw_ptr, t_ptr, lc_ptr, slot_ptr, idx_ptr, out_ptr,
                        S, H, NB, BT, B, PB: tl.constexpr, D: tl.constexpr):
    """Row r, pick i, head h: the key / value at token position idx[r, i] of slot slot[r] -> out[r, i, h, :]; ids below
    the slot's closed length lc (min + id * step of its block, read from its pages), the dense tail above it; idx -1 ->
    zeros."""
    ri, h = tl.program_id(0), tl.program_id(1)
    r = ri // S
    p = tl.load(idx_ptr + ri)
    s = tl.load(slot_ptr + r).to(tl.int64)
    d = tl.arange(0, D)
    o = out_ptr + (ri.to(tl.int64) * H + h) * D + d
    if p < 0:
        tl.store(o, tl.zeros([D], dtype=tl.float32).to(out_ptr.dtype.element_ty))
    else:
        lc = tl.load(lc_ptr + s)
        if p < lc:
            blk = p // B
            e = (s * NB + blk) * H + h
            bits = tl.load(bw_ptr + e).to(tl.int32)
            q = _ld_ids(pool_ptr, pg_ptr + e * 16, PB, bits, (p - blk * B) * D + d, d < D).to(tl.float32)
            m = e * D + d
            x = _dec(tl.load(mn_ptr + m), q, tl.load(st_ptr + m))
        else:
            x = tl.load(t_ptr + ((s * H + h) * BT + (p - lc)) * D + d).to(tl.float32)
        tl.store(o, x.to(out_ptr.dtype.element_ty))


def qvb8_gather(pool, pg, mn, step, bw, tail, lc, slot, idx, block):
    """Selected tokens of a qvb8 KV store (engine/static_decode.StaticQKV layout: page pool [NP, PB] uint8, page table
    [S, nb, H, 16] int32, min / step [S, nb, H, D] fp32, bits [S, nb, H], tail [S, H, Bt, D], lc [S] closed tokens):
    rows r of slot slot[r] at positions idx [R, P] (-1 = none) -> [R, P, H, D] in the tail's dtype. Read once,
    dequantized as read (no dense copy of the store)."""
    S_, nb, H, D = mn.shape
    R, P = idx.shape
    out = torch.empty(R, P, H, D, dtype=tail.dtype, device=tail.device)
    if R * P:
        _qvb8_gather_kernel[(R * P, H)](pool, pg, mn, step, bw, tail, lc, slot.contiguous(), idx.contiguous(), out,
                                        P, H, nb, tail.shape[2], block, pool.shape[1], D=D, num_warps=2)
    return out
