"""Selected-token attention of a prompt chunk read straight off the qvb8 ids (paper II "attention on the indices", S4 of
ai_engine/kv_cache_modeify.md): no dense copy of the context, no gathered copy of a selection.

    o = selected_ids_attention(q, kv, bits, nbq, pos, scale)

q [T, Hq, D] (query t at position pos[t], GQA: head hq reads kv head hq // G); kv a kv/block_qkv.BlockQKV (closed
blocks on pages: any width 6..16 bits, kv/pages.py; the newest keys dense in its tail). The selection of the sparse
indexer (layers/sparse_attention.SparseIndexer.select_bits): query t sees key j iff
    j < nbq[t] * R  and bit (j // R) of its block bitmap is set   (R = the indexer's block, 4 tokens), or
    nbq[t] * R <= j <= pos[t]                                    (its own unfinished block).
bits uint8 [T, W]: byte w holds blocks 8w .. 8w+7 = keys 32w .. 32w+31 = ONE key tile, so a tile no query of a query
tile chose costs one byte read per query and is skipped. Chosen tiles: K / V decoded as read (min + id * step, the
certified value: static_decode_kernels._dec), scores on tensor cores (fp16), each query's own mask, online softmax.
Grid (query tiles, kv heads). Work per query tile ~ the union of its queries' selections, not the context.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl



@triton.jit
def _sel_stripe_attn(q_ptr, k_ptr, v_ptr, bits_ptr, nbq_ptr, pos_ptr, acc_ptr, m_ptr, l_ptr, T, J0, NS, W, scale,
                     sqt, sqh, skj, skh, LAST: tl.constexpr, G: tl.constexpr, BM: tl.constexpr, D: tl.constexpr,
                     BN: tl.constexpr, R: tl.constexpr, MP: tl.constexpr):
    """One stripe of keys J0 .. J0+NS (already decoded once: k / v [NS, Hk, D]) for a tile of queries and one kv head;
    the online-softmax state (acc [T, Hq, D], m / l [T, Hq] fp32) carried from the previous stripe; LAST: normalise
    and write o (into acc's place as q's dtype: the caller passes o for that) ."""
    pt, h = tl.program_id(0), tl.program_id(1)
    rows = tl.arange(0, MP)                                               # BM * G rows, padded to a power of two
    t = pt * BM + rows // G
    g = rows % G
    tm = (t < T) & (rows < BM * G)
    tt = tl.where(tm, t, 0)
    hq = h * G + g
    rd = tl.arange(0, D)
    q = tl.load(q_ptr + tt.to(tl.int64)[:, None] * sqt + hq[:, None] * sqh + rd[None, :], mask=tm[:, None], other=0.0).to(tl.float16)
    pos = tl.load(pos_ptr + tt, mask=tm, other=-1)
    nbr = tl.load(nbq_ptr + tt, mask=tm, other=0) * R
    so = tt.to(tl.int64) * (G * tl.num_programs(1)) + hq                  # state row of (t, hq)
    m_i = tl.load(m_ptr + so, mask=tm, other=float("-inf"))
    l_i = tl.load(l_ptr + so, mask=tm, other=0.0)
    acc = tl.load(acc_ptr + so[:, None] * D + rd[None, :], mask=tm[:, None], other=0.0)
    jend = tl.minimum(J0 + NS, tl.max(pos) + 1)
    rn = tl.arange(0, BN)
    for j0 in range(J0, jend, BN):
        byte = tl.load(bits_ptr + tt.to(tl.int64) * W + j0 // BN, mask=tm & (j0 < nbr), other=0).to(tl.int32)
        own = tm & (j0 + BN > nbr) & (j0 <= pos)
        if tl.max(((byte != 0) | own).to(tl.int32)) > 0:
            rj = j0 + rn
            inb = rj[None, :] < nbr[:, None]
            bit = (byte[:, None] >> ((rj[None, :] - j0) // R)) & 1
            see = tl.where(inb, bit != 0, rj[None, :] <= pos[:, None]) & tm[:, None]
            jm = rj < J0 + NS
            kk = tl.load(k_ptr + (rj - J0).to(tl.int64)[:, None] * skj + h * skh + rd[None, :], mask=jm[:, None], other=0.0).to(tl.float16)
            sc = tl.dot(q, tl.trans(kk)).to(tl.float32) * scale
            sc = tl.where(see, sc, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(sc, 1))
            m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_use)
            p = tl.exp(sc - m_use[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            vv = tl.load(v_ptr + (rj - J0).to(tl.int64)[:, None] * skj + h * skh + rd[None, :], mask=jm[:, None], other=0.0).to(tl.float16)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), vv).to(tl.float32)
            m_i = m_new
    if LAST:
        out = acc / tl.where(l_i > 0, l_i, 1.0)[:, None]
        tl.store(acc_ptr + so[:, None] * D + rd[None, :], out, mask=tm[:, None])
    else:
        tl.store(acc_ptr + so[:, None] * D + rd[None, :], acc, mask=tm[:, None])
        tl.store(m_ptr + so, m_i, mask=tm)
        tl.store(l_ptr + so, l_i, mask=tm)


STRIPE = 8192                                                              # keys decoded at once (bounded card memory)


def selected_ids_attention(q, kv, bits, nbq, pos, scale, ratio: int = 4):
    """See the module doc. Keys in stripes of STRIPE: each stripe decoded ONCE from the ids (the gather kernel: the
    certified value) into a small buffer, then every query tile attends to the tiles of it that its queries chose
    (online softmax carried across stripes). Card memory ~ one stripe + the state, whatever the context."""
    T, Hq, D = q.shape
    Hk = kv.H
    G = Hq // Hk
    if not T:
        return torch.empty_like(q)
    BN = 8 * ratio
    BM = max(1, 64 // G)
    acc = torch.zeros(T, Hq, D, dtype=torch.float32, device=q.device)
    m = torch.full((T, Hq), float("-inf"), dtype=torch.float32, device=q.device)
    l = torch.zeros(T, Hq, dtype=torch.float32, device=q.device)
    qc = q if q.stride(2) == 1 else q.contiguous()
    jend = int(pos[-1]) + 1
    grid = (triton.cdiv(T, BM), Hk)
    bits = bits.contiguous()
    from qv_band.backends import device as qdev
    if qdev.HW.wmma_kernels:                                               # Volta: the WMMA twin (cuda_attn/qvattn_cuda.cu)
        from qv_band.backends.cuda.wmma_ext import ext as _cuda_ext
        ext = _cuda_ext(q.device)
        q16 = q.to(torch.float16)
        q16 = q16 if q16.stride(2) == 1 else q16.contiguous()
        for J0 in range(0, jend, STRIPE):
            J1 = min(jend, J0 + STRIPE)
            K, V = kv.gather(torch.arange(J0, J1, device=q.device).view(1, -1))
            ext.sel_stripe(q16, K[0].to(torch.float16).contiguous(), V[0].to(torch.float16).contiguous(), bits, nbq.long(),
                           pos.long(), acc, m, l, J0, ratio, float(scale))
        return (acc / l.clamp(min=1e-30).unsqueeze(-1)).to(q.dtype)
    for J0 in range(0, jend, STRIPE):
        J1 = min(jend, J0 + STRIPE)
        idx = torch.arange(J0, J1, device=q.device).view(1, -1)
        K, V = kv.gather(idx)                                              # [1, NS, Hk, D], decoded once
        K, V = K[0], V[0]
        _sel_stripe_attn[grid](qc, K, V, bits, nbq, pos, acc, m, l, T, J0, J1 - J0, bits.shape[1], float(scale),
                               qc.stride(0), qc.stride(1), K.stride(0), K.stride(1), LAST=J1 >= jend,
                               G=G, BM=BM, D=D, BN=BN, R=ratio, MP=triton.next_power_of_2(BM * G), num_warps=8, num_stages=1)
    return acc.to(q.dtype)


def _causal_args(q, K, pos):
    T, Hq, D = q.shape
    dev = q.device
    acc = torch.zeros(T, Hq, D, dtype=torch.float32, device=dev)
    m = torch.full((T, Hq), float("-inf"), dtype=torch.float32, device=dev)
    l = torch.zeros(T, Hq, dtype=torch.float32, device=dev)
    bits = torch.zeros(T, 1, dtype=torch.uint8, device=dev)
    nbq = torch.zeros(T, dtype=torch.long, device=dev)                    # no chosen blocks: the "own" rule j <= pos
    return acc, m, l, bits, nbq, pos.long().contiguous()


def causal_stripe_triton(q, K, V, pos, scale):
    """Plain causal attention on the Triton stripe kernel (cards with Triton but neither flash attention nor the WMMA
    kernels, e.g. Intel XPU): q [T, Hq, D], K / V [L, Hk, D] (D contiguous) -> [T, Hq, D] in q's dtype. Memory: the fp32
    state of the queries only."""
    T, Hq, D = q.shape
    G = Hq // K.shape[1]
    acc, m, l, bits, nbq, pos = _causal_args(q, K, pos)
    L = int(pos.max()) + 1
    BM = max(1, 64 // G)
    _sel_stripe_attn[(triton.cdiv(T, BM), K.shape[1])](q, K, V, bits, nbq, pos, acc, m, l, T, 0, L, 1, float(scale),
                                                       q.stride(0), q.stride(1), K.stride(0), K.stride(1), LAST=False,
                                                       G=G, BM=BM, D=D, BN=32, R=4, MP=triton.next_power_of_2(BM * G),
                                                       num_warps=8, num_stages=1)
    return (acc / l.clamp(min=1e-30).unsqueeze(-1)).to(q.dtype)


def causal_stripe_wmma(q, K, V, pos, scale):
    """Plain causal attention on the Volta WMMA stripe kernel (cuda_attn sel_stripe; no indexer: every key j <= pos[t]):
    q [T, Hq, D] (D contiguous), K / V [L, Hk, D] views of dense keys (D contiguous) -> [T, Hq, D] in q's dtype.
    Memory: the fp32 state of the queries only -- never a [T, L] score matrix (SDPA with a mask builds one on a card
    without flash attention: the 27B's 100k-token prefill ran out of memory on the V100)."""
    from qv_band.backends.cuda.wmma_ext import ext as _cuda_ext
    acc, m, l, bits, nbq, pos = _causal_args(q, K, pos)
    L = int(pos.max()) + 1
    h = lambda x: x if x.dtype == torch.float16 else x.to(torch.float16)
    _cuda_ext(q.device).sel_stripe(h(q), h(K[:L]), h(V[:L]), bits, nbq, pos, acc, m, l, 0, 4, float(scale))
    return (acc / l.clamp(min=1e-30).unsqueeze(-1)).to(q.dtype)


def causal_flash(q, K, V, pos, scale):
    """The same on flash attention (cards with it): the queries are the LAST T of the L = pos[-1] + 1 keys, which is
    flash attention's causal alignment; memory = its tiles only."""
    from flash_attn import flash_attn_func
    L = int(pos[-1]) + 1
    return flash_attn_func(q.unsqueeze(0), K[:L].unsqueeze(0), V[:L].unsqueeze(0), softmax_scale=float(scale),
                           causal=True)[0]
