"""Triton kernels that replace chains of small torch ops in a decode / verify step (one launch instead of 4-12 each).

A decode step of Qwen4-35B-A3B ran ~5,700 kernels, ~3,300 of them short torch element-wise ops (21% of the GPU time on
the dev GPU, nsys): every op is its own launch, also inside a CUDA graph. Each kernel here is one pass, fp32 inside,
and rounds where the torch chain it replaces rounds, so results equal the chain up to the order of fp32 sums.

  route_topk(logits, k, e0, e1, active)   MoE router: softmax (fp32), top-k, renormalise, keep experts [e0, e1) of
                                          active rows -> (w [N, k] logits.dtype, idx [N, k] int64, -1 = skipped)
  gate_post(g, r)                         gated residual: g [T, r + n] -> (silu(g[:, :r]) [T, r], 2*sigmoid(g[:, r:]))
  gdn_gates(b, a, A, dt_bias)             Gated DeltaNet: (sigmoid(b) b.dtype, A * softplus(a + dt_bias) fp32)
  gdn_conv(conv, xin, w, kd, vd, Hk, Hv)  Gated DeltaNet short conv over [conv state | xin] + silu, split into q, k
                                          (heads repeated Hk -> Hv) and v
  gdn_out(o, z, norm_w, eps)              RMSNorm per head * norm_w * sigmoid(z)    -> o.dtype [R, Hv*Dv]
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# ------------------------------------------------------------------------------------------------ MoE router
@triton.jit
def _route_topk(l_ptr, act_ptr, w_ptr, i_ptr, E, e0, e1, HAS_ACT: tl.constexpr, K: tl.constexpr,
                BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    m = c < E
    x = tl.load(l_ptr + row * E + c, mask=m, other=float("-inf")).to(tl.float32)
    p = tl.exp(x - tl.max(x, 0))
    p = p / tl.sum(p, 0)
    p = tl.where(m, p, -1.0)
    on = True
    if HAS_ACT:
        on = tl.load(act_ptr + row) != 0
    kk = tl.arange(0, K)
    ws = tl.zeros([K], dtype=tl.float32)
    ids = tl.zeros([K], dtype=tl.int64)
    for j in tl.static_range(K):
        v = tl.max(p, 0)
        i = tl.argmax(p, 0)
        ws = tl.where(kk == j, v, ws)
        ids = tl.where(kk == j, i.to(tl.int64), ids)
        p = tl.where(c == i, -1.0, p)
    ws = ws / tl.sum(ws, 0)
    ws = ws.to(w_ptr.dtype.element_ty)
    keep = (ids >= e0) & (ids < e1) & on
    tl.store(w_ptr + row * K + kk, tl.where(keep, ws, 0.0).to(w_ptr.dtype.element_ty))
    tl.store(i_ptr + row * K + kk, tl.where(keep, ids - e0, -1))


def route_topk(logits, k, e0, e1, active=None):
    N, E = logits.shape
    lg = logits.contiguous()
    w = torch.empty(N, k, dtype=logits.dtype, device=logits.device)
    idx = torch.empty(N, k, dtype=torch.int64, device=logits.device)
    if N:
        act = active.contiguous().view(-1) if active is not None else lg
        _route_topk[(N,)](lg, act, w, idx, E, int(e0), int(e1), HAS_ACT=active is not None, K=int(k),
                          BLOCK=triton.next_power_of_2(E), num_warps=4)
    return w, idx


# ------------------------------------------------------------------------------------------------ gated residual
@triton.jit
def _gate_post(g_ptr, a_ptr, j_ptr, C, R, N, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    m = c < C
    x = tl.load(g_ptr + t * C + c, mask=m, other=0.0).to(tl.float32)
    s = 1.0 / (1.0 + tl.exp(-x))
    tl.store(a_ptr + t * R + c, (x * s).to(a_ptr.dtype.element_ty), mask=c < R)
    tl.store(j_ptr + t * N + (c - R), (2.0 * s).to(j_ptr.dtype.element_ty), mask=m & (c >= R))


def gate_post(g, r):
    T, C = g.shape
    gg = g.contiguous()
    a = torch.empty(T, r, dtype=g.dtype, device=g.device)
    j = torch.empty(T, C - r, dtype=g.dtype, device=g.device)
    if T:
        _gate_post[(T,)](gg, a, j, C, r, C - r, BLOCK=triton.next_power_of_2(C), num_warps=4)
    return a, j


# ------------------------------------------------------------------------------------------------ Gated DeltaNet
@triton.jit
def _gdn_gates(b_ptr, a_ptr, A_ptr, d_ptr, beta_ptr, g_ptr, H, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, BLOCK)
    m = c < H
    b = tl.load(b_ptr + r * H + c, mask=m, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + r * H + c, mask=m, other=0.0).to(tl.float32)
    A = tl.load(A_ptr + c, mask=m, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + c, mask=m, other=0.0).to(tl.float32)
    x = a + d
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))                  # torch softplus, threshold 20
    tl.store(beta_ptr + r * H + c, (1.0 / (1.0 + tl.exp(-b))).to(beta_ptr.dtype.element_ty), mask=m)
    tl.store(g_ptr + r * H + c, A * sp, mask=m)


def gdn_gates(b, a, A, dt_bias):
    R, H = b.shape
    beta = torch.empty_like(b)
    g = torch.empty(R, H, dtype=torch.float32, device=b.device)
    if R:
        _gdn_gates[(R,)](b.contiguous(), a.contiguous(), A.contiguous(), dt_bias.contiguous(), beta, g, H,
                         BLOCK=triton.next_power_of_2(H), num_warps=1)
    return beta, g


@triton.jit
def _gdn_conv(cs_ptr, x_ptr, w_ptr, q_ptr, k_ptr, v_ptr, W, C, KD, VD, DK, DV, REP, Hv,
              KS: tl.constexpr, BLOCK: tl.constexpr):
    sw = tl.program_id(0).to(tl.int64)                                     # (slot s, column j)
    s, j = sw // W, sw % W
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < C
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for t in tl.static_range(KS):                                          # ctx row j + t of [conv (KS-1) | xin (W)]
        pos = j + t
        from_state = pos < KS - 1
        xs = tl.load(cs_ptr + (s * (KS - 1) + pos) * C + c, mask=m & from_state, other=0.0)
        xx = tl.load(x_ptr + (s * W + pos - (KS - 1)) * C + c, mask=m & (pos >= KS - 1), other=0.0)
        xv = tl.where(from_state, xs, xx).to(tl.float32)
        acc += xv * tl.load(w_ptr + c * KS + t, mask=m, other=0.0).to(tl.float32)
    y = (acc / (1.0 + tl.exp(-acc))).to(q_ptr.dtype.element_ty)
    # q: channels [0, KD), k: [KD, 2 KD) (Hk heads of DK, each written to REP heads), v: [2 KD, 2 KD + VD)
    isq = c < KD
    isk = (c >= KD) & (c < 2 * KD)
    cq = tl.where(isk, c - KD, c)
    hk, d = cq // DK, cq % DK
    for r in tl.static_range(8):
        if r < REP:
            o = (sw * Hv + hk * REP + r) * DK + d
            tl.store(q_ptr + o, y, mask=m & isq)
            tl.store(k_ptr + o, y, mask=m & isk)
    cv = c - 2 * KD
    tl.store(v_ptr + sw * VD + cv, y, mask=m & (c >= 2 * KD))


def gdn_conv(conv, xin, w, kd, vd, Hk, Hv, Dk, Dv):
    """conv [S, K-1, C], xin [S, W, C], w [C, K] -> q, k [S, W, Hv, Dk], v [S, W, Hv, Dv] (xin.dtype)."""
    S, W, C = xin.shape
    K = w.shape[-1]
    rep = Hv // Hk
    assert rep <= 8, "gdn_conv: at most 8 value heads per key head"
    q = torch.empty(S, W, Hv, Dk, dtype=xin.dtype, device=xin.device)
    k = torch.empty_like(q)
    v = torch.empty(S, W, Hv, Dv, dtype=xin.dtype, device=xin.device)
    BLOCK = 512
    _gdn_conv[(S * W, triton.cdiv(C, BLOCK))](conv.contiguous(), xin.contiguous(), w.contiguous(), q, k, v, W, C,
                                              kd, vd, Dk, Dv, rep, Hv, KS=K, BLOCK=BLOCK, num_warps=4)
    return q, k, v


@triton.jit
def _gdn_out(o_ptr, z_ptr, w_ptr, y_ptr, D, eps, W_BF16: tl.constexpr, BLOCK: tl.constexpr):
    rh = tl.program_id(0).to(tl.int64)                                     # (row, head)
    c = tl.arange(0, BLOCK)
    m = c < D
    o = tl.load(o_ptr + rh * D + c, mask=m, other=0.0).to(tl.float32)
    o = o * tl.rsqrt(tl.sum(o * o, 0) / D + eps)
    t = o.to(y_ptr.dtype.element_ty).to(tl.float32)                       # of.to(x.dtype)
    nw = tl.load(w_ptr + c, mask=m, other=0.0).to(tl.float32)
    u = nw * t
    if W_BF16:
        u = u.to(y_ptr.dtype.element_ty).to(tl.float32)                    # norm_w (model dtype) * t rounds there
    z = tl.load(z_ptr + rh * D + c, mask=m, other=0.0).to(tl.float32)
    tl.store(y_ptr + rh * D + c, (u / (1.0 + tl.exp(-z))).to(y_ptr.dtype.element_ty), mask=m)


def gdn_out(o, z, norm_w, eps, out_dtype):
    """o [R, Hv, Dv], z [R, Hv*Dv] -> [R, Hv*Dv] out_dtype."""
    R, H, D = o.shape
    y = torch.empty(R, H * D, dtype=out_dtype, device=o.device)
    if R:
        _gdn_out[(R * H,)](o.contiguous(), z.contiguous(), norm_w.contiguous(), y, D, float(eps),
                           W_BF16=norm_w.dtype == out_dtype, BLOCK=triton.next_power_of_2(D), num_warps=2)
    return y


# ------------------------------------------------------------------------------------------------ RMSNorm + rotary
@triton.jit
def _rms_rope(x_ptr, w_ptr, c_ptr, s_ptr, y_ptr, H, D, RD, eps, BLOCK: tl.constexpr):
    rh = tl.program_id(0).to(tl.int64)                                     # (row, head)
    row = rh // H
    c = tl.arange(0, BLOCK)
    m = c < D
    x = tl.load(x_ptr + rh * D + c, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
    w = tl.load(w_ptr + c, mask=m, other=0.0)
    y = (x * r * w).to(y_ptr.dtype.element_ty)                             # rms1: rounds to the model dtype
    half = RD // 2
    rot = c < RD
    p = tl.where(c < half, c + half, c - half)                             # rotate_half partner
    xp = tl.load(x_ptr + rh * D + p, mask=m & rot, other=0.0).to(tl.float32)
    wp = tl.load(w_ptr + p, mask=m & rot, other=0.0)
    yp = (xp * r * wp).to(y_ptr.dtype.element_ty)
    yp = tl.where(c < half, -yp.to(tl.float32), yp.to(tl.float32)).to(y_ptr.dtype.element_ty)
    cs = tl.load(c_ptr + row * RD + c, mask=m & rot, other=0.0)
    sn = tl.load(s_ptr + row * RD + c, mask=m & rot, other=0.0)
    a = (y.to(tl.float32) * cs.to(tl.float32)).to(y_ptr.dtype.element_ty)
    b = (yp.to(tl.float32) * sn.to(tl.float32)).to(y_ptr.dtype.element_ty)
    o = tl.where(rot, (a.to(tl.float32) + b.to(tl.float32)).to(y_ptr.dtype.element_ty), y)
    tl.store(y_ptr + rh * D + c, o, mask=m)


def rms_rope(x, w1, eps, cos, sin):
    """rope_partial(rms1(x, w1, eps), cos, sin) for x [N, H, D] (or [N, D]), cos / sin [N, RD] in x.dtype."""
    shp = x.shape
    xs = x.reshape(shp[0], -1, shp[-1]).contiguous()
    N, H, D = xs.shape
    y = torch.empty_like(xs)
    if N:
        _rms_rope[(N * H,)](xs, w1.contiguous(), cos.contiguous(), sin.contiguous(), y, H, D, cos.shape[-1], float(eps),
                            BLOCK=triton.next_power_of_2(D), num_warps=2)
    return y.view(shp)


# ------------------------------------------------------------------------------------------------ sparse attention
@triton.jit
def _masked_softmax(s_ptr, v_ptr, p_ptr, S, ROWS_PER_R, scale, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)                                      # (r, kv head, group) row
    r = i // ROWS_PER_R
    c = tl.arange(0, BLOCK)
    m = c < S
    ok = tl.load(v_ptr + r * S + c, mask=m, other=0) != 0
    x = tl.load(s_ptr + i * S + c, mask=m, other=0.0).to(tl.float32) * scale
    x = tl.where(ok & m, x, float("-inf"))
    e = tl.exp(x - tl.max(x, 0))
    tl.store(p_ptr + i * S + c, (e / tl.sum(e, 0)).to(p_ptr.dtype.element_ty), mask=m)


def masked_softmax(s, valid, scale, out_dtype):
    """softmax(s.float() * scale, masked where not valid) -> out_dtype; s [R, ..., S], valid [R, S]."""
    S = s.shape[-1]
    ss = s.contiguous()
    rows = ss.numel() // S
    p = torch.empty(ss.shape, dtype=out_dtype, device=s.device)
    if rows:
        _masked_softmax[(rows,)](ss, valid.contiguous(), p, S, rows // valid.shape[0], float(scale),
                                 BLOCK=triton.next_power_of_2(S), num_warps=8)
    return p


@triton.jit
def _gate_mul(o_ptr, qg_ptr, y_ptr, H, D, BLOCK: tl.constexpr):
    rh = tl.program_id(0).to(tl.int64)                                     # (row, head)
    c = tl.arange(0, BLOCK)
    m = c < D
    o = tl.load(o_ptr + rh * D + c, mask=m, other=0.0).to(tl.float32)
    g = tl.load(qg_ptr + rh * 2 * D + D + c, mask=m, other=0.0).to(tl.float32)
    sg = (1.0 / (1.0 + tl.exp(-g))).to(y_ptr.dtype.element_ty).to(tl.float32)
    tl.store(y_ptr + rh * D + c, (o * sg).to(y_ptr.dtype.element_ty), mask=m)


def gate_mul(o, qg):
    """o [R, H*D] * sigmoid(gate), the gate being the second half of each head of qg [R, H, 2D] (no copy of it)."""
    R, H, D2 = qg.shape
    D = D2 // 2
    y = torch.empty(R, H * D, dtype=o.dtype, device=o.device)
    if R:
        _gate_mul[(R * H,)](o.contiguous(), qg.contiguous(), y, H, D, BLOCK=triton.next_power_of_2(D), num_warps=2)
    return y


@triton.jit
def _index_scores(q_ptr, b_ptr, sl_ptr, nb_ptr, o_ptr, NBC, inv, HI: tl.constexpr, DI: tl.constexpr,
                  BB: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1) * BB + tl.arange(0, BB)
    mb = b < NBC
    slot = tl.load(sl_ptr + r).to(tl.int64)
    nbq = tl.load(nb_ptr + r)
    d = tl.arange(0, DI)
    live = mb & (b < nbq)                       # blocks past the context are -inf: not read (--kv-host: host RAM)
    k = tl.load(b_ptr + (slot * NBC + b)[:, None] * DI + d[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    acc = tl.zeros([BB], dtype=tl.float32)
    for h in tl.static_range(HI):
        q = tl.load(q_ptr + (r * HI + h) * DI + d).to(tl.float32)
        acc += tl.maximum(tl.sum(k * q[None, :], 1), 0.0)
    acc = acc * inv
    tl.store(o_ptr + r * NBC + b, tl.where(b < nbq, acc, float("-inf")), mask=mb)


def index_scores(iq, blocks, slot, nbq):
    """Indexer: sc[r, b] = sum_h relu(iq[r, h] . blocks[slot[r], b]) / sqrt(Di) (fp32), -inf for b >= nbq[r]."""
    R, HI, DI = iq.shape
    NBC = blocks.shape[1]
    # (a program whose blocks all lie past every row's context reads nothing: its loads are masked)
    sc = torch.empty(R, NBC, dtype=torch.float32, device=iq.device)
    if R:
        BB = 32
        _index_scores[(R, triton.cdiv(NBC, BB))](iq.contiguous(), blocks.contiguous(), slot.contiguous(),
                                                 nbq.contiguous(), sc, NBC, 1.0 / (DI ** 0.5), HI=HI, DI=DI, BB=BB,
                                                 num_warps=4)
    return sc


@triton.jit
def _select_idx(val_ptr, sel_ptr, nbq_ptr, p_ptr, idx_ptr, TOP, RT, SPAN, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < SPAN
    i = c // RT                                                            # top block i, token u inside it
    u = c % RT
    intop = c < TOP * RT
    v = tl.load(val_ptr + r * TOP + i, mask=m & intop, other=float("-inf"))
    s = tl.load(sel_ptr + r * TOP + i, mask=m & intop, other=0)
    tok = tl.where(v > float("-inf"), s * RT + u, -1)
    nbq = tl.load(nbq_ptr + r)
    p = tl.load(p_ptr + r)
    t = nbq * RT + (c - TOP * RT)                                          # the unfinished block's tokens
    tail = tl.where(t <= p, t, -1)
    tl.store(idx_ptr + r * SPAN + c, tl.where(intop, tok, tail).to(tl.int64), mask=m)


def select_idx(val, sel, nbq, p, ratio):
    """Token ids a query attends to: each selected block's `ratio` tokens (-1 where the score is -inf), then the
    ratio - 1 tokens of the unfinished block up to the query's position p (-1 past it) -> idx [R, top*ratio + ratio-1]."""
    R, TOP = val.shape
    SPAN = TOP * ratio + ratio - 1
    idx = torch.empty(R, SPAN, dtype=torch.int64, device=val.device)
    if R:
        BLOCK = 1024
        _select_idx[(R, triton.cdiv(SPAN, BLOCK))](val.contiguous(), sel.contiguous(), nbq.contiguous(),
                                                   p.contiguous(), idx, TOP, ratio, SPAN, BLOCK=BLOCK, num_warps=4)
    return idx


# ------------------------------------------------------------------------------------------------ MoE shared expert
@triton.jit
def _silu_mul(a_ptr, b_ptr, y_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    a = tl.load(a_ptr + i, mask=m, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + i, mask=m, other=0.0).to(tl.float32)
    sa = (a / (1.0 + tl.exp(-a))).to(y_ptr.dtype.element_ty).to(tl.float32)  # F.silu rounds, then the product
    tl.store(y_ptr + i, (sa * b).to(y_ptr.dtype.element_ty), mask=m)


def silu_mul(a, b):
    """F.silu(a) * b (rounded where torch rounds)."""
    y = torch.empty_like(a)
    n = a.numel()
    if n:
        BLOCK = 1024
        _silu_mul[(triton.cdiv(n, BLOCK),)](a.contiguous(), b.contiguous(), y, n, BLOCK=BLOCK, num_warps=4)
    return y


@triton.jit
def _shared_add(y_ptr, g_ptr, s_ptr, o_ptr, C, BLOCK: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < C
    y = tl.load(y_ptr + r * C + c, mask=m, other=0.0).to(o_ptr.dtype.element_ty).to(tl.float32)
    g = tl.load(g_ptr + r).to(tl.float32)
    sg = (1.0 / (1.0 + tl.exp(-g))).to(o_ptr.dtype.element_ty).to(tl.float32)
    s = tl.load(s_ptr + r * C + c, mask=m, other=0.0).to(tl.float32)
    gs = (sg * s).to(o_ptr.dtype.element_ty).to(tl.float32)
    tl.store(o_ptr + r * C + c, (y + gs).to(o_ptr.dtype.element_ty), mask=m)


def shared_add(y, glogit, shared):
    """y.to(shared.dtype) + sigmoid(glogit) * shared; y [N, C] (any dtype), glogit [N, 1], shared [N, C]."""
    N, C = shared.shape
    o = torch.empty_like(shared)
    if N:
        BLOCK = 1024
        _shared_add[(N, triton.cdiv(C, BLOCK))](y.contiguous(), glogit.contiguous(), shared.contiguous(), o, C,
                                                BLOCK=BLOCK, num_warps=4)
    return o



# ------------------------------------------------------------------------------------------------ Gated DeltaNet scan
@triton.jit
def _gdn_rec(q_ptr, k_ptr, v_ptr, g_ptr, b_ptr, o_ptr, h_ptr, n_ptr, scale, W, HV: tl.constexpr, K: tl.constexpr,
             V: tl.constexpr, BV: tl.constexpr, STORE_O: tl.constexpr, STORE_H: tl.constexpr):
    i_v, i_nh = tl.program_id(0), tl.program_id(1)
    i_n = i_nh // HV
    T = tl.load(n_ptr + i_n).to(tl.int32)                                 # (any integer dtype)
    if T > 0:                                                              # a slot with no step reads nothing
        i_hv = i_nh % HV
        o_k = tl.arange(0, K)
        o_v = i_v * BV + tl.arange(0, BV)
        p_h = h_ptr + i_nh.to(tl.int64) * K * V + o_k[:, None] * V + o_v[None, :]
        b_h = tl.load(p_h).to(tl.float32)
        bos = i_n.to(tl.int64) * W
        for t in range(0, T):                                              # fla's fused_recurrent order, op for op
            row = (bos + t) * HV + i_hv
            b_q = tl.load(q_ptr + row * K + o_k).to(tl.float32)
            b_k = tl.load(k_ptr + row * K + o_k).to(tl.float32)
            b_v = tl.load(v_ptr + row * V + o_v).to(tl.float32)
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_q = b_q * scale
            b_beta = tl.load(b_ptr + row).to(tl.float32)
            b_h *= tl.exp(tl.load(g_ptr + row).to(tl.float32))
            b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
            b_h += b_k[:, None] * b_v
            if STORE_O:
                tl.store(o_ptr + row * V + o_v, tl.sum(b_h * b_q[:, None], 0).to(o_ptr.dtype.element_ty))
        if STORE_H:
            tl.store(p_h, b_h.to(p_h.dtype.element_ty))


def gdn_recurrent(q, k, v, g, beta, state, nsteps, store_o=True, store_h=False):
    """Gated delta rule over a slot grid, fla's fused_recurrent arithmetic (q, k l2-normalised in the kernel, scale
    K^-0.5), with a step count per slot: slot s runs its first nsteps[s] cells; 0 = its state is neither read nor
    written. q, k [S, W, HV, K] (heads already repeated), v [S, W, HV, V], g [S, W, HV] fp32, beta [S, W, HV],
    state [S, HV, K, V] fp32, updated in place when store_h. -> o [S, W, HV, V] (cells not run: unwritten) or None."""
    S, W, HV, K = q.shape
    V = v.shape[-1]
    # (cells not run are left unwritten: no row reads them -- idle slots and columns past a slot's rows are never
    # selected, and the padding row's cell is in a slot that runs every column)
    o = torch.empty(S, W, HV, V, dtype=q.dtype, device=q.device) if store_o else q
    BV = 8
    _gdn_rec[(triton.cdiv(V, BV), S * HV)](q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(),
                                           beta.contiguous(), o, state, nsteps.contiguous(),
                                           float(K) ** -0.5, W, HV=HV, K=K, V=V, BV=BV, STORE_O=store_o,
                                           STORE_H=store_h, num_warps=1, num_stages=3)
    return o if store_o else None
