"""Triton kernels of layers/gated_residual.py (and the grouped norms of layers/ngram_embedding.py): the n-stream hidden
state is n x hidden wide, so its element-wise steps dominate a long prompt when each is a separate pass (Qwen4-35B-A3B:
~1.5 s of a 3.2 s 4096-token chunk before these kernels). Each kernel is one read / one write, fp32 inside.

  grouped_rms(x, w1, group, eps)   RMSNorm over groups of `group` channels, times w1 (= 1 + weight, fp32)
  mix_mean(u, hn, n)               mean over the n streams of sigmoid(u) * hn      -> [T, H]
  add_inject(h, y, inj)            h + inj[:, s] * y on every stream s              -> [T, n*H]
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _grouped_rms_w(x_ptr, w_ptr, y_ptr, G, NG, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)                       # token t, group g = row % NG
    g = row % NG
    c = tl.arange(0, BLOCK)
    m = c < G
    x = tl.load(x_ptr + row * G + c, mask=m, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, 0) / G + eps)
    w = tl.load(w_ptr + g * G + c, mask=m, other=0.0)
    tl.store(y_ptr + row * G + c, (x * r * w).to(y_ptr.dtype.element_ty), mask=m)


def grouped_rms(x, w1, group, eps):
    shp = x.shape
    C = shp[-1]
    xs = x.reshape(-1, C).contiguous()
    T = xs.shape[0]
    y = torch.empty_like(xs)
    if T:
        NG = C // group
        _grouped_rms_w[(T * NG,)](xs, w1.contiguous(), y, group, NG, eps, BLOCK=triton.next_power_of_2(group),
                                   num_warps=8)
    return y.view(shp)


@triton.jit
def _mix_mean(u_ptr, h_ptr, o_ptr, H, N: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < H
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for s in tl.static_range(N):
        off = t * N * H + s * H + c
        u = tl.load(u_ptr + off, mask=m, other=0.0).to(tl.float32)
        hv = tl.load(h_ptr + off, mask=m, other=0.0).to(tl.float32)
        acc += hv / (1.0 + tl.exp(-u))
    tl.store(o_ptr + t * H + c, (acc / N).to(o_ptr.dtype.element_ty), mask=m)


def mix_mean(u, hn, n):
    T, C = u.shape
    H = C // n
    out = torch.empty(T, H, dtype=hn.dtype, device=hn.device)
    if T:
        BLOCK = 1024
        _mix_mean[(T, triton.cdiv(H, BLOCK))](u.contiguous(), hn.contiguous(), out, H, N=n, BLOCK=BLOCK, num_warps=4)
    return out


@triton.jit
def _add_inject(h_ptr, y_ptr, i_ptr, o_ptr, H, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)                       # token t, stream s
    t, s = row // N, row % N
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = c < H
    w = tl.load(i_ptr + t * N + s).to(tl.float32)
    hv = tl.load(h_ptr + row * H + c, mask=m, other=0.0).to(tl.float32)
    yv = tl.load(y_ptr + t * H + c, mask=m, other=0.0).to(tl.float32)
    tl.store(o_ptr + row * H + c, (hv + w * yv).to(o_ptr.dtype.element_ty), mask=m)


def add_inject(h, y, inj):
    T, C = h.shape
    n = inj.shape[-1]
    H = C // n
    out = torch.empty_like(h)
    if T:
        BLOCK = 1024
        _add_inject[(T * n, triton.cdiv(H, BLOCK))](h.contiguous(), y.contiguous(), inj.contiguous(), out, H, N=n,
                                                    BLOCK=BLOCK, num_warps=4)
    return out
