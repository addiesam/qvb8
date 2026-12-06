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
def _enc_err(x, lo, hi, levels, ty: tl.constexpr):
    """The worst |decode - x| of a [B, DB] tile at `levels` ids per channel (decode = (lo + id * step) cast to `ty`)."""
    step = (hi - lo) / levels
    q = libdevice.rint(libdevice.div_rn(x - lo[None, :], tl.maximum(step, 1e-30)[None, :]))
    q = tl.where(step[None, :] > 0, tl.minimum(tl.maximum(q, 0.0), levels), 0.0)
    rec = (lo[None, :] + q * step[None, :]).to(ty).to(tl.float32)
    return tl.max(tl.abs(rec - x))


@triton.jit
def _seal_kernel(t_ptr, ids_ptr, mn_ptr, st_ptr, bw_ptr, seal_ptr, bi_ptr, wide_ptr, tau, w6, H, BT, CAP, NB, D: tl.constexpr,
                 B: tl.constexpr, DB: tl.constexpr):
    """Slot s sealing: tail rows [0, B) of head h -> block bi[s]: ONE width per (block, head), 6 if every element of the block
    decodes within tau at 6 bits (w6 = 1: a floor of 6 allows it), else 8 (counted in wide when 8 does not certify either);
    ids bit-packed LSB-first into the block's B*D-byte slot (kv/codec.py), per-channel min / step (x = min + id * step);
    then tail rows [B, BT) move down by B. tau <= 0: always 8."""
    s, h = tl.program_id(0), tl.program_id(1)
    if tl.load(seal_ptr + s) != 0:
        r = tl.arange(0, B)
        tb = t_ptr + ((s * H + h) * BT).to(tl.int64) * D
        e6 = 0.0
        e8 = 0.0
        for d0 in range(0, D, DB):
            d = d0 + tl.arange(0, DB)
            x = tl.load(tb + r[:, None] * D + d[None, :]).to(tl.float32)
            lo = tl.min(x, 0)
            hi = tl.max(x, 0)
            e6 = tl.maximum(e6, _enc_err(x, lo, hi, 63.0, t_ptr.dtype.element_ty))
            e8 = tl.maximum(e8, _enc_err(x, lo, hi, 255.0, t_ptr.dtype.element_ty))
        use6 = (tau > 0) & (w6 != 0) & (e6 <= tau)
        if (tau > 0) & (use6 == 0) & (e8 > tau):
            tl.atomic_add(wide_ptr, 1)
        bi = tl.load(bi_ptr + s)
        levels = tl.where(use6, 63.0, 255.0)
        bs = ((s * H + h) * CAP).to(tl.int64) * D + bi.to(tl.int64) * B * D           # the block's byte slot
        tl.store(bw_ptr + (s * NB + bi) * H + h, tl.where(use6, 6, 8).to(tl.uint8))
        for d0 in range(0, D, DB):
            d = d0 + tl.arange(0, DB)
            x = tl.load(tb + r[:, None] * D + d[None, :]).to(tl.float32)
            lo = tl.min(x, 0)
            step = (tl.max(x, 0) - lo) / levels
            q = libdevice.rint(libdevice.div_rn(x - lo[None, :], tl.maximum(step, 1e-30)[None, :]))
            q = tl.where(step[None, :] > 0, tl.minimum(tl.maximum(q, 0.0), levels), 0.0)
            if use6:
                q4 = tl.reshape(q.to(tl.int32), [B, DB // 4, 4])
                sh = tl.arange(0, 4) * 6
                w = tl.sum(q4 << sh[None, None, :], axis=2)                          # [B, DB / 4] 24-bit words
                g = (r[:, None] * D + d0) // 4 + tl.arange(0, DB // 4)[None, :]
                tl.store(ids_ptr + bs + g * 3, (w & 255).to(tl.uint8))
                tl.store(ids_ptr + bs + g * 3 + 1, ((w >> 8) & 255).to(tl.uint8))
                tl.store(ids_ptr + bs + g * 3 + 2, ((w >> 16) & 255).to(tl.uint8))
            else:
                tl.store(ids_ptr + bs + r[:, None] * D + d[None, :], q.to(tl.uint8))
            pb = ((s * NB + bi) * H + h) * D + d
            tl.store(mn_ptr + pb, lo)
            tl.store(st_ptr + pb, step)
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
def _ld_ids(ids_ptr, base, bits, idx, m):
    """The ids at element idx = row * D + channel (vector) of the block slot at byte `base`: 8 bits = a byte; 6 bits =
    4 ids in 3 bytes (kv/codec.py)."""
    idx = idx.to(tl.int32)
    if bits == 6:
        g = (idx >> 2) * 3
        w = tl.load(ids_ptr + base + g, mask=m, other=0).to(tl.int32) \
            | (tl.load(ids_ptr + base + g + 1, mask=m, other=0).to(tl.int32) << 8) \
            | (tl.load(ids_ptr + base + g + 2, mask=m, other=0).to(tl.int32) << 16)
        v = ((w >> ((idx & 3) * 6)) & 63).to(tl.int32)
    else:
        v = tl.load(ids_ptr + base + idx, mask=m, other=0).to(tl.int32)
    return v


@triton.jit
def _qvb8_gather_kernel(ids_ptr, mn_ptr, st_ptr, bw_ptr, t_ptr, lc_ptr, slot_ptr, idx_ptr, out_ptr,
                        S, H, CAP, NB, BT, B, D: tl.constexpr):
    """Row r, pick i, head h: the key / value at token position idx[r, i] of slot slot[r] -> out[r, i, h, :]; ids below
    the slot's closed length lc (min + id * step of its block; the block's width from bw), the dense tail above it;
    idx -1 -> zeros."""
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
            bits = tl.load(bw_ptr + (s * NB + blk) * H + h).to(tl.int32)
            base = ((s * H + h) * CAP).to(tl.int64) * D + blk.to(tl.int64) * B * D
            q = _ld_ids(ids_ptr, base, bits, (p - blk * B) * D + d, d < D).to(tl.float32)
            m = ((s * NB + blk) * H + h) * D + d
            x = tl.load(mn_ptr + m) + q * tl.load(st_ptr + m)
        else:
            x = tl.load(t_ptr + ((s * H + h) * BT + (p - lc)) * D + d).to(tl.float32)
        tl.store(o, x.to(out_ptr.dtype.element_ty))


def qvb8_gather(ids, mn, step, bw, tail, lc, slot, idx, block):
    """Selected tokens of a qvb8 KV store (engine/static_decode.StaticQKV layout: ids [S, H, cap, D] uint8, min / step
    [S, nb, H, D] fp32, tail [S, H, Bt, D], lc [S] closed tokens): rows r of slot slot[r] at positions idx [R, P]
    (-1 = none) -> [R, P, H, D] in the tail's dtype. Read once, dequantized as read (no dense copy of the store)."""
    S_, H, CAP, D = ids.shape
    R, P = idx.shape
    out = torch.empty(R, P, H, D, dtype=tail.dtype, device=tail.device)
    if R * P:
        _qvb8_gather_kernel[(R * P, H)](ids, mn, step, bw, tail, lc, slot.contiguous(), idx.contiguous(), out,
                                        P, H, CAP, mn.shape[1], tail.shape[2], block, D=D, num_warps=2)
    return out
