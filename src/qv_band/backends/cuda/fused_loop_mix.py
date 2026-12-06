"""Layer kind "loop.cross_mix" in Triton: a looped model's cross-pass mix (layers/loop_mix.py, the reference) in TWO
launches instead of about ten (norm, two matmuls, three elementwise ops, casts).

  _down  one program per (row, 32 outputs of r): the row's RMS, then t = (m * rsqrt(mean(m^2) + eps) * w) @ A^T
  _up    one program per (row, BLOCK_H outputs): out = x * (1 + dk) + g * (t @ B^T)

fp32 accumulation like the reference; the sums run in another order, so values differ in the last bits (the
engine's rule for kernels: checked by output, not bit for bit). Written for Looped Qwen3.8-27B (H 5120, r 128); any H, r.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

MAX_ROWS = 64                # decode / verify rows (the dev GPU H 5120 r 128: 1 row 28 vs 63 us, 8 rows 50 vs 89 us)


@triton.jit
def _down(m_ptr, w_ptr, a_ptr, t_ptr, H, R, eps, BLOCK_H: tl.constexpr, BLOCK_R: tl.constexpr):
    row, jb = tl.program_id(0), tl.program_id(1)
    hs = tl.arange(0, BLOCK_H)
    ss = tl.zeros([BLOCK_H], dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        mk = h0 + hs < H
        v = tl.load(m_ptr + row * H + h0 + hs, mask=mk, other=0.0).to(tl.float32)
        ss += v * v
    inv = 1.0 / tl.sqrt(tl.sum(ss, 0) / H + eps)
    js = jb * BLOCK_R + tl.arange(0, BLOCK_R)
    jm = js < R
    acc = tl.zeros([BLOCK_R], dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        mk = h0 + hs < H
        u = tl.load(m_ptr + row * H + h0 + hs, mask=mk, other=0.0).to(tl.float32) * inv \
            * tl.load(w_ptr + h0 + hs, mask=mk, other=0.0)
        a = tl.load(a_ptr + js[:, None] * H + h0 + hs[None, :], mask=jm[:, None] & mk[None, :], other=0.0)
        acc += tl.sum(a * u[None, :], 1)
    tl.store(t_ptr + row * R + js, acc, mask=jm)


@triton.jit
def _up(x_ptr, t_ptr, b_ptr, g_ptr, dk_ptr, o_ptr, H, R: tl.constexpr, BLOCK_H: tl.constexpr):
    row, hb = tl.program_id(0), tl.program_id(1)
    hs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = hs < H
    rs = tl.arange(0, R)
    t = tl.load(t_ptr + row * R + rs)
    b = tl.load(b_ptr + hs[:, None] * R + rs[None, :], mask=hm[:, None], other=0.0)
    delta = tl.sum(b * t[None, :], 1)
    x = tl.load(x_ptr + row * H + hs, mask=hm, other=0.0).to(tl.float32)
    out = x + tl.load(dk_ptr + hs, mask=hm, other=0.0) * x + tl.load(g_ptr + hs, mask=hm, other=0.0) * delta
    tl.store(o_ptr + row * H + hs, out.to(o_ptr.dtype.element_ty), mask=hm)


def cross_mix(x, m, w, a, b, g, dk, eps: float = 1e-5):
    """layers/loop_mix.cross_mix: x, m [..., H] (fp16 / bf16 / fp32); w, g, dk [H], a [r, H], b [H, r] fp32."""
    H, R = x.shape[-1], a.shape[0]
    n = x.numel() // H
    if R & (R - 1) or n > MAX_ROWS:
        # r not a power of two, or a prompt chunk (many rows: cuBLAS is faster there, the dev GPU 300 rows 0.56 vs 0.90 ms)
        from qv_band.layers.loop_mix import cross_mix as ref
        return ref(x, m, w, a, b, g, dk, eps)
    xs, ms = x.reshape(-1, H).contiguous(), m.reshape(-1, H).contiguous()
    t = torch.empty(n, R, dtype=torch.float32, device=x.device)
    out = torch.empty_like(xs)
    _down[(n, triton.cdiv(R, 32))](ms, w, a, t, H, R, eps, BLOCK_H=512, BLOCK_R=32)
    _up[(n, triton.cdiv(H, 128))](xs, t, b, g, dk, out, H, R=R, BLOCK_H=128)
    return out.view(x.shape)
