"""Fused Gated-DeltaNet recurrence for the graph decoder (DFlash verify and decode), framework level.

The eager version runs, per token and layer, ~10 small kernels (l2 norms, decay, read-out of k, delta, rank-1
update, certified rounding, history copy, read-out of q) and moves the fp32 state (heads x d_k x d_v) through HBM
several times per token. Here ONE kernel does all T tokens of a layer: each program owns one head and a block of
d_v columns, keeps that slice of the state in registers for the whole block, and writes only what is needed:
the outputs (a verify) or the state after the accepted tokens (a commit: the same kernel run again over them).

Same math, same order per token as the eager loop, and row-deterministic (a token's result does not depend on how
many tokens are in the block), so speculative output == plain output still holds:
    q, k <- l2(q) * d_k^-0.5, l2(k)            (per token, fp32)
    S    <- S * exp(g)
    d    <- (v - k S) * beta
    S    <- S + k (x) d
    S    <- min_col + round((S - min_col) / (2 tau)) * 2 tau      (certified rounding, when tau > 0)
    o    <- q S
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

GDN_BV = 16      # d_v columns per program (more programs = more SMs busy)
GDN_WARPS = 4


@triton.jit
def _round_half_even(x):
    # round half to even, as torch.round (ties are measure-zero in practice; kept for bit-compatibility)
    f = tl.floor(x)
    r = x - f
    up = (r > 0.5) | ((r == 0.5) & ((f - 2.0 * tl.floor(f * 0.5)) != 0.0))
    return tl.where(up, f + 1.0, f)


@triton.jit(do_not_specialize=["T"])       # T=1 must run the same code as T=8 (row determinism)
def _gdn_fused(Q, K, V, G, B, S0, HIST, O, T, H, NST,
               scale, step, eps,
               DK: tl.constexpr, DV: tl.constexpr, BV: tl.constexpr, ROUND: tl.constexpr,
               FINAL: tl.constexpr, STORE_O: tl.constexpr, DYN_T: tl.constexpr, PER_TOKEN: tl.constexpr):
    """FINAL: write only the state after the last token run into HIST[0] (a commit: T = NST[0] tokens, read on the
    card); else no state is written (a verify: the caller keeps the inputs and recomputes at the commit)."""
    h = tl.program_id(0)
    vb = tl.program_id(1)
    if DYN_T:
        T = tl.load(NST).to(tl.int32)
    dk = tl.arange(0, DK)
    dv = vb * BV + tl.arange(0, BV)
    sl = h * DK * DV + dk[:, None] * DV + dv[None, :]
    S = tl.load(S0 + sl)
    for t in range(T):
        row = t * H + h
        q = tl.load(Q + row * DK + dk)
        k = tl.load(K + row * DK + dk)
        q = q * (1.0 / tl.sqrt(tl.sum(q * q, axis=0) + eps)) * scale
        k = k * (1.0 / tl.sqrt(tl.sum(k * k, axis=0) + eps))
        v = tl.load(V + row * DV + dv)
        g = tl.load(G + row)
        b = tl.load(B + row)
        S = S * tl.exp(g)
        kv = tl.sum(S * k[:, None], axis=0)
        d = (v - kv) * b
        S = S + k[:, None] * d[None, :]
        if ROUND:
            mn = tl.min(S, axis=0)
            S = mn[None, :] + _round_half_even((S - mn[None, :]) / step) * step
        if PER_TOKEN:                                    # (several slots, each keeping its own count: the batch decoder)
            tl.store(HIST + t * H * DK * DV + sl, S)
        if STORE_O:
            o = tl.sum(S * q[:, None], axis=0)
            tl.store(O + row * DV + dv, o)
    if FINAL:
        tl.store(HIST + sl, S)


def gdn_fused(q, k, v, g, beta, S, final=None, tau=None, eps=1e-6, nsteps=None, hist=None):
    """q, k [T, H, dk]; v [T, H, dv]; g, beta [T, H] (fp32, contiguous); S [H, dk, dv] fp32 state before the block.
      final None:               a verify  -> o [T, H, dv] fp32, no state written;
      final, nsteps [1] long:   a commit  -> the state after the first nsteps tokens (read on the card) into final;
      final, no nsteps:         a step    -> o, and the state after all T tokens into final (may be S itself);
      hist [>= T, H, dk, dv]:   a verify that keeps the state after every token (the batch decoder: a count per slot).
    The same arithmetic in the same order in every mode, so a committed state is the one the verify read out (exact
    speculative rollback without a state per token)."""
    T, H, DK = q.shape
    DV = v.shape[-1]
    BV = GDN_BV if DV % GDN_BV == 0 else DV
    commit = final is not None and nsteps is not None
    store_o = not commit
    o = torch.empty(T, H, DV, dtype=torch.float32, device=q.device) if store_o else q
    _gdn_fused[(H, DV // BV)](q, k, v, g, beta, S, final if final is not None else (hist if hist is not None else o), o, T, H,
                              nsteps if commit else o,
                              DK ** -0.5, 2.0 * tau if tau else 1.0, eps,
                              DK=DK, DV=DV, BV=BV, ROUND=bool(tau), FINAL=final is not None, STORE_O=store_o,
                              DYN_T=commit, PER_TOKEN=hist is not None, num_warps=GDN_WARPS,
                              enable_fp_fusion=False)   # min + j*step as mul then add: equals the torch decode of
    #                                                     the stored state, so a token after a commit sees the same state
    return o if store_o else None


# ---- the layer's inputs to the recurrence, in three launches (the eager torch code took ~25 small kernels) ----------
# conv window + depthwise causal conv + SiLU, split into q / k (repeated over the value heads) / v; the gate g and beta.
# Rounded where the torch code rounds (conv and SiLU outputs in the cache dtype, beta in the projection dtype), so the
# recurrence sees the same inputs. B sequences (slots) of T tokens; outputs time-major: row t * B + b.
@triton.jit
def _prep_qkv(mx, conv, wt, bias, gq, gk, gv, B, T, N, s_mb, s_mt, s_cb, s_cc, KD, HV, DK, R, per_t,
              KW: tl.constexpr, HAS_B: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < T * B * per_t
    row = e // per_t                                               # t * B + b
    t = row // B
    bb = row % B
    j = e % per_t
    nq = HV * DK
    isq = j < nq
    isk = (j >= nq) & (j < 2 * nq)
    jq = tl.where(isk, j - nq, j)
    cqk = (jq // DK // R) * DK + jq % DK
    c = tl.where(isq, cqk, tl.where(isk, KD + cqk, 2 * KD + (j - 2 * nq)))
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    if HAS_B:
        acc += tl.load(bias + c, mask=ok, other=0.0).to(tl.float32)
    for i in tl.static_range(KW):
        p = N + t - (KW - 1) + i                                   # position in the window [conv state | new tokens]
        old = p < N
        x0 = tl.load(conv + bb * s_cb + c * s_cc + p, mask=ok & old, other=0.0)
        x1 = tl.load(mx + bb * s_mb + (p - N) * s_mt + c, mask=ok & (p >= N), other=0.0).to(conv.dtype.element_ty)
        acc += tl.load(wt + c * KW + i, mask=ok, other=0.0).to(tl.float32) * tl.where(old, x0, x1).to(tl.float32)
    y = acc.to(conv.dtype.element_ty).to(tl.float32)
    y = (y * tl.sigmoid(y)).to(conv.dtype.element_ty).to(tl.float32)
    tl.store(gq + row * nq + jq, y, mask=ok & isq)
    tl.store(gk + row * nq + jq, y, mask=ok & isk)
    tl.store(gv + row * (per_t - 2 * nq) + (j - 2 * nq), y, mask=ok & (j >= 2 * nq))


@triton.jit
def _prep_window(mx, conv, dst, T, C, N, SHIFT, LD, s_mb, s_mt, s_cb, s_cc, s_db, s_dc, BL: tl.constexpr):
    # one program per (sequence, channel): the whole window is read before anything is written, so dst may be conv
    # itself (shifted in place)
    pid = tl.program_id(0)
    bb = pid // C
    c = pid % C
    p = tl.arange(0, BL) + SHIFT
    ok = p < N + T
    old = p < N
    x0 = tl.load(conv + bb * s_cb + c * s_cc + p, mask=ok & old, other=0.0)
    x1 = tl.load(mx + bb * s_mb + (p - N) * s_mt + c, mask=ok & (p >= N), other=0.0).to(conv.dtype.element_ty)
    w = tl.where(old, x0, x1)
    tl.debug_barrier()
    tl.store(dst + bb * s_db + c * s_dc + (p - SHIFT), w.to(dst.dtype.element_ty), mask=ok & (p - SHIFT < LD))


@triton.jit
def _prep_gate(a, b, alog, dtb, gg, gb, B, T, HV, s_ab, s_at, s_bb, s_bt, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < T * B * HV
    t = e // (B * HV)
    bb = (e // HV) % B
    h = e % HV
    x = tl.load(a + bb * s_ab + t * s_at + h, mask=ok, other=0.0).to(tl.float32) \
        + tl.load(dtb + h, mask=ok, other=0.0).to(tl.float32)
    sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))           # softplus, torch's threshold 20
    tl.store(gg + e, -tl.exp(tl.load(alog + h, mask=ok, other=0.0).to(tl.float32)) * sp, mask=ok)
    bv = tl.load(b + bb * s_bb + t * s_bt + h, mask=ok, other=0.0)
    tl.store(gb + e, tl.sigmoid(bv.to(tl.float32)).to(bv.dtype).to(tl.float32), mask=ok)


def gdn_prep(mixed, conv, dst, weight, bias, a, b, A_log, dt_bias, q, k, v, g, beta, key_dim: int, r: int,
             shift: int = 0):
    """B sequences of T new tokens through one layer's inputs. mixed [B, T, C] (in_proj_qkv); conv [B, C, n] the conv
    state; dst [B, C, n + T - shift] <- the window [conv | mixed] from position `shift` (dst may be conv itself, shift
    T: the state after the T tokens); weight [C, 1, n + 1]; a, b [B, T, Hv]. Writes, row t * B + b: q, k [T*B, Hv, dk]
    (k heads repeated r times), v [T*B, Hv, dv], g, beta [T*B, Hv] fp32 (gdn_fused's inputs; any view of that many
    contiguous rows)."""
    Bn, T, C = mixed.shape
    n, KW = conv.shape[-1], weight.shape[-1]
    DK = q.shape[-1]
    Hv = q.numel() // (T * Bn * DK)
    per_t = 2 * Hv * DK + v.numel() // (T * Bn)
    BLK = 256
    _prep_qkv[(triton.cdiv(T * Bn * per_t, BLK),)](mixed, conv, weight, bias if bias is not None else weight, q, k, v,
                                                    Bn, T, n, mixed.stride(0), mixed.stride(1), conv.stride(0),
                                                    conv.stride(1), key_dim, Hv, DK, r, per_t,
                                                    KW=KW, HAS_B=bias is not None, BLOCK=BLK)
    _prep_window[(Bn * C,)](mixed, conv, dst, T, C, n, shift, n + T - shift, mixed.stride(0), mixed.stride(1),
                            conv.stride(0), conv.stride(1), dst.stride(0), dst.stride(1),
                            BL=triton.next_power_of_2(n + T))
    _prep_gate[(triton.cdiv(T * Bn * Hv, BLK),)](a, b, A_log, dt_bias, g, beta, Bn, T, Hv, a.stride(0), a.stride(1),
                                                  b.stride(0), b.stride(1), BLOCK=BLK)


@triton.jit
def _conv_keep(hn, conv, keep, C, N, s_hn, s_cv, BLOCK: tl.constexpr):
    e = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = e < C * N
    c = e // N
    i = e % N
    kept = tl.load(keep)
    tl.store(conv + c * s_cv + i, tl.load(hn + c * s_hn + kept + i, mask=ok, other=0.0), mask=ok)


def conv_keep(hn, conv, keep):
    """conv [C, n] <- hn[:, keep : keep + n]: the conv state after the first `keep` tokens of the window (keep: a
    one-element int64 tensor on the card, read there)."""
    C, n = conv.shape
    _conv_keep[(triton.cdiv(C * n, 256),)](hn, conv, keep, C, n, hn.stride(0), conv.stride(0), BLOCK=256)
