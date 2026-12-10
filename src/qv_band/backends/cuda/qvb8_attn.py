"""Attention over a qvb8 KV cache (engine/static_decode.StaticQKV) for ANY model: closed 8-bit blocks + dense tail.

    o, lse = qvb8_attention(q, cache, vis, scale)

q [S, Hq, T, D] (GQA: query head h reads kv head h // (Hq / Hkv)), vis [S, T] long = how many TAIL keys query t sees
(causal inside the tail; every closed block is older than every query, so fully visible). Returns o [S, Hq, T, D] fp32
(normalised) and lse [S, Hq, T] fp32, so a caller can merge more keys exactly (cold KV in host RAM, a prompt chunk).

The closed blocks go through one kernel split over the key axis, reading lc (keys held as ids) from the DEVICE, so the
call is CUDA-graph safe and costs what the CONTEXT costs, not the buffer:
  sm >= 80   the Triton kernel below (grid S*Hkv x P parts x row tiles)
  sm < 80    backends/cuda/cuda_attn's WMMA kernel (fwd_static: ids splits + the tail + the merge in two launches), since Triton has no tensor-core dot on Volta (measured on V100:
             the Triton kernel spilled 1-3 KB per thread -- 0.6-1.1 GB of driver local memory -- and ran ~1 ms per layer)
Each key tile lies inside one qvb8 block: k = min + id * step of that block, decoded on the fly.
The tail (<= block + extra keys) is a plain fp16 matmul. Parts and tail are merged by log-sum-exp.
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import torch
import triton
import triton.language as tl

from qv_band.backends.cuda.static_decode_kernels import _dec, _ld_ids


@triton.jit
def _blk_attn(q_ptr, pool_ptr, kpg_ptr, vpg_ptr, kmn_ptr, kst_ptr, vmn_ptr, vst_ptr, kbw_ptr, vbw_ptr, nc_ptr, o_ptr, l_ptr,
              R, scale, NB, PB: tl.constexpr, sqs, sqh, sqr, sms, smh, smb, sos, soh, sop, sor, sls, slh, slp,
              HKV: tl.constexpr, RP: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, CH: tl.constexpr,
              QBLK: tl.constexpr):
    pid = tl.program_id(0)
    part = tl.program_id(1)
    rb = tl.program_id(2)                                                  # a tile of RP query rows
    s = pid // HKV
    h = pid % HKV
    Lc = tl.load(nc_ptr + s) * QBLK                                     # keys held as ids
    lo = part * CH
    hi = tl.minimum(lo + CH, Lc)
    rr = rb * RP + tl.arange(0, RP)
    rd = tl.arange(0, D)
    rmask = rr < R
    q = tl.load(q_ptr + s * sqs + h * sqh + rr[:, None] * sqr + rd[None, :], mask=rmask[:, None], other=0.0)
    m_i = tl.full((RP,), float("-inf"), tl.float32)
    l_i = tl.zeros((RP,), tl.float32)
    acc = tl.zeros((RP, D), tl.float32)
    for j0 in range(lo, hi, BN):
        rj = j0 + tl.arange(0, BN)
        jm = rj < hi
        mo = s * sms + h * smh + (j0 // QBLK) * smb + rd                  # BN divides QBLK: one block per tile
        blk = j0 // QBLK
        e = (s * NB + blk) * HKV + h                                        # the (block, head): pages e * 16 .., bits e
        rin = (rj - blk * QBLK)[:, None] * D + rd[None, :]
        ids = _ld_ids(pool_ptr, kpg_ptr + e * 16, PB, tl.load(kbw_ptr + e).to(tl.int32), rin, jm[:, None]).to(tl.float32)
        k = _dec(tl.load(kmn_ptr + mo)[None, :], ids, tl.load(kst_ptr + mo)[None, :]).to(tl.float16)
        sc = tl.dot(q, tl.trans(k)).to(tl.float32) * scale
        sc = tl.where(jm[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(sc - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        ids = _ld_ids(pool_ptr, vpg_ptr + e * 16, PB, tl.load(vbw_ptr + e).to(tl.int32), rin, jm[:, None]).to(tl.float32)
        v = _dec(tl.load(vmn_ptr + mo)[None, :], ids, tl.load(vst_ptr + mo)[None, :]).to(tl.float16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v).to(tl.float32)
        m_i = m_new
    ok = l_i > 0
    out = tl.where(ok[:, None], acc / tl.where(ok, l_i, 1.0)[:, None], 0.0)
    lse = tl.where(ok, m_i + tl.log(tl.where(ok, l_i, 1.0)), float("-inf"))
    tl.store(o_ptr + s * sos + h * soh + part * sop + rr[:, None] * sor + rd[None, :], out, mask=rmask[:, None])
    tl.store(l_ptr + s * sls + h * slh + part * slp + rr, lse, mask=rmask)


def _parts(cap: int, block: int) -> tuple[int, int]:
    """(P, CH): the key axis in P parts of CH keys (CH a multiple of the qvb8 block), at most 64 parts."""
    nb = cap // block
    per = max(1, -(-nb // 64))
    CH = per * block
    return -(-cap // CH), CH


@triton.jit
def _tail_merge(q, kt, vt, vis, o, l, out, lse, T, G, P, Bt, scale,
                sq_s, sq_h, sq_t, sk_s, sk_h, sk_b, sv_s, sv_h, sv_b, so_s, so_h, so_p, so_r, sl_s, sl_h, sl_p,
                sout_s, sout_h, sout_t, slse_s, slse_h,
                HKV: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, PB: tl.constexpr):
    """One (slot, KV head, row r = t * G + g): attention over the dense tail keys j < vis[s, t] (online softmax in
    chunks of BN), then merged with the closed parts' (o, lse) by log-sum-exp. -> out [S, Hq, T, D], lse [S, Hq, T]."""
    pid = tl.program_id(0)
    s = pid // HKV
    h = pid % HKV
    r = tl.program_id(1)
    t = r // G
    hq = h * G + r % G
    d = tl.arange(0, D)
    qv = tl.load(q + s * sq_s + hq * sq_h + t * sq_t + d).to(tl.float16).to(tl.float32)
    nv = tl.load(vis + s * T + t)
    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros([D], dtype=tl.float32)
    for j0 in range(0, Bt, BN):
        jj = j0 + tl.arange(0, BN)
        ok = (jj < nv) & (jj < Bt)
        k = tl.load(kt + s * sk_s + h * sk_h + jj[:, None] * sk_b + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        sc = tl.where(ok, tl.sum(k * qv[None, :], 1) * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 0))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_use)
        p = tl.where(ok, tl.exp(sc - m_use), 0.0)
        v = tl.load(vt + s * sv_s + h * sv_h + jj[:, None] * sv_b + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
        l_i = l_i * alpha + tl.sum(p, 0)
        acc = acc * alpha + tl.sum(p[:, None] * v, 0)
        m_i = m_new
    lse_t = tl.where(l_i > 0, m_i + tl.log(tl.maximum(l_i, 1e-30)), float("-inf"))
    ot = acc / tl.maximum(l_i, 1e-30)
    base_l = l + s * sl_s + h * sl_h + r
    M = lse_t
    for p0 in range(0, P, PB):
        pp = p0 + tl.arange(0, PB)
        M = tl.maximum(M, tl.max(tl.load(base_l + pp * sl_p, mask=pp < P, other=float("-inf")), 0))
    M = tl.maximum(M, -1e30)
    wt = tl.exp(lse_t - M)
    den = wt
    res = wt * ot
    base_o = o + s * so_s + h * so_h + r * so_r
    for p0 in range(0, P, PB):
        pp = p0 + tl.arange(0, PB)
        wp = tl.exp(tl.load(base_l + pp * sl_p, mask=pp < P, other=float("-inf")) - M)
        op = tl.load(base_o + pp[:, None] * so_p + d[None, :], mask=(pp < P)[:, None], other=0.0)
        den += tl.sum(wp, 0)
        res += tl.sum(wp[:, None] * op, 0)
    den = tl.maximum(den, 1e-30)
    tl.store(out + s * sout_s + hq * sout_h + t * sout_t + d, res / den)
    tl.store(lse + s * slse_s + hq * slse_h + t, M + tl.log(den))


def _closed_triton(q, cache, scale, T, G):
    """-> o [S, Hkv, P, R, D] (normalised), lse [S, Hkv, P, R]; rows r = t * G + g."""
    S, Hq, _, D = q.shape
    Hkv = Hq // G
    R = G * T
    qg = q.view(S, Hkv, G, T, D).transpose(2, 3).reshape(S, Hkv, R, D).to(torch.float16).contiguous()
    RP = min(max(16, triton.next_power_of_2(R)), 32)
    NR = -(-R // RP)
    P, CH = _parts(cache.cap, cache.block)
    o = torch.empty(S, Hkv, P, NR * RP, D, dtype=torch.float32, device=q.device)
    l = torch.empty(S, Hkv, P, NR * RP, dtype=torch.float32, device=q.device)
    BN = 32 if cache.block % 32 == 0 else cache.block
    km = cache.kmin                                                          # [S, nb, Hkv, D]
    _blk_attn[(S * Hkv, P, NR)](qg, cache.pool.pool, cache.kpg, cache.vpg, cache.kmin, cache.kstep, cache.vmin, cache.vstep,
                                cache.kbw, cache.vbw, cache.nc, o, l, R, float(scale), cache.kmin.shape[1],
                                cache.pool.PB, qg.stride(0), qg.stride(1), qg.stride(2),
                                km.stride(0), km.stride(2), km.stride(1),
                                o.stride(0), o.stride(1), o.stride(2), o.stride(3), l.stride(0), l.stride(1), l.stride(2),
                                HKV=Hkv, RP=RP, D=D, BN=BN, CH=CH, QBLK=cache.block, num_warps=4, num_stages=1)
    return o[:, :, :, :R], l[:, :, :, :R]


def _wmma(ext, q, cache, vis, scale, T, G):
    """Volta: backends/cuda/cuda_attn fwd_static -- ids splits + the tail split + the merge, two launches, final o / lse."""
    S, Hq, _, D = q.shape
    Hkv = Hq // G
    R = G * T
    plan = getattr(cache, "_wmma_plan", None)
    if plan is None:                                                         # splits of the whole capacity (fixed)
        n_tiles = cache.cap // 32
        sms = qdev.properties(q.device).multi_processor_count
        want = max(1, min(n_tiles, 2 * sms // max(1, S * Hkv)))
        tps = -(-n_tiles // want)
        plan = cache._wmma_plan = (tps, -(-n_tiles // tps))
    tps, NSP = plan
    o = torch.empty(S, NSP + 1, Hkv, R, D, dtype=torch.float32, device=q.device)
    m = torch.empty(S, NSP + 1, Hkv, R, dtype=torch.float32, device=q.device)
    l = torch.empty_like(m)
    out = torch.empty(S, Hq, T, D, dtype=torch.float32, device=q.device)
    lse = torch.empty(S, Hq, T, dtype=torch.float32, device=q.device)
    ext.fwd_static(q, cache.pool.pool, cache.kpg, cache.vpg, cache.kmin, cache.kstep, cache.vmin, cache.vstep, cache.kbw, cache.vbw, cache.kt, cache.vt,
                   cache.lc.contiguous(), vis.contiguous(), o, m, l, out, lse, tps, cache.block, float(scale))
    return out, lse


def kernel_for(device, head_dim: int, block: int, dtype):
    """The WMMA kernels for a cache of this shape on a card before sm_80, else None: the Triton kernel. StaticQKV asks
    once, when it is made."""
    if not (qdev.HW.wmma_kernels and head_dim in (128, 256) and block % 32 == 0 and dtype == torch.float16):
        return None
    from qv_band.backends.cuda.wmma_ext import ext as _cuda_ext
    return _cuda_ext(device)


def plan_line(device, config, dtype) -> str:
    """The start log's line about the attention over the static qvb8 KV cache (Tensor Parallel decoders)."""
    from qv_band.backends.cuda.wmma_ext import head_dim_of
    d = head_dim_of(config)
    kernel = "WMMA kernels" if kernel_for(device, d, 256, dtype) is not None else "Triton kernel"
    return f"[plan] attention over the static qvb8 KV cache / {qdev.HW.caps.name} / head dim {d} / {dtype}: {kernel}"


def qvb8_attention(q, cache, vis, scale: float):
    S, Hq, T, D = q.shape
    Hkv = cache.kmin.shape[2]
    G = Hq // Hkv
    R = G * T
    if cache.ext is not None:
        q = q.to(torch.float16)
        if q.stride(3) != 1:
            q = q.contiguous()
        return _wmma(cache.ext, q, cache, vis.long(), scale, T, G)
    o, l = _closed_triton(q.contiguous(), cache, scale, T, G)
    # the dense tail (keys j < vis[s, t] of query t) and the merge with the closed parts by log-sum-exp: one launch
    P = o.shape[2]
    kt, vt = cache.kt, cache.vt                                             # [S, Hkv, Bt, D]
    out = torch.empty(S, Hq, T, D, dtype=torch.float32, device=q.device)
    lse = torch.empty(S, Hq, T, dtype=torch.float32, device=q.device)
    vis = vis.to(torch.long).contiguous()
    _tail_merge[(S * Hkv, R)](q, kt, vt, vis, o, l, out, lse, T, G, P, kt.shape[2], float(scale),
                              q.stride(0), q.stride(1), q.stride(2), kt.stride(0), kt.stride(1), kt.stride(2),
                              vt.stride(0), vt.stride(1), vt.stride(2), o.stride(0), o.stride(1), o.stride(2), o.stride(3),
                              l.stride(0), l.stride(1), l.stride(2), out.stride(0), out.stride(1), out.stride(2),
                              lse.stride(0), lse.stride(1),
                              HKV=Hkv, D=D, BN=32, PB=8, num_warps=4)
    return out, lse
