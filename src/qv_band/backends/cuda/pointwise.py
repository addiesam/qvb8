"""Triton kernels of CudaBackend's RMSNorm, gated RMSNorm and SwiGLU."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from qv_band.backends import device as qdev


@triton.jit
def _rmsnorm_k(X, W, Y, n_rows, N, eps, BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_N)
    m = (rows[:, None] < n_rows) & (cols[None, :] < N)
    off = rows[:, None] * N + cols[None, :]
    x = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / N + eps)
    w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    y = x * inv[:, None] * (1.0 + w)[None, :]            # (x * rsqrt) * (1 + w), as eager
    tl.store(Y + off, y.to(Y.dtype.element_ty), mask=m)


@triton.jit
def _rmsnorm_gated_k(X, Z, W, Y, n_rows, N, eps, BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr,
                     ROUND_B: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_N)
    m = (rows[:, None] < n_rows) & (cols[None, :] < N)
    off = rows[:, None] * N + cols[None, :]
    x = tl.load(X + off, mask=m, other=0.0).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / N + eps)
    a = (x * inv[:, None]).to(Y.dtype.element_ty).to(tl.float32)     # hidden.to(input_dtype)
    w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)
    b = w[None, :] * a
    if ROUND_B:                                                      # weight in the input dtype: bf16 * bf16 -> bf16
        b = b.to(Y.dtype.element_ty).to(tl.float32)
    z = tl.load(Z + off, mask=m, other=0.0).to(tl.float32)
    y = b * (z / (1.0 + tl.exp(-z)))
    tl.store(Y + off, y.to(Y.dtype.element_ty), mask=m)


@triton.jit
def _swiglu_k(G, U, Y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    g = tl.load(G + i, mask=m, other=0.0).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(Y.dtype.element_ty).to(tl.float32)   # silu() returns the input dtype
    u = tl.load(U + i, mask=m, other=0.0).to(tl.float32)
    tl.store(Y + i, (s * u).to(Y.dtype.element_ty), mask=m)


def _tile(N: int) -> tuple[int, int, int]:
    bn = triton.next_power_of_2(N)
    br = max(1, 8192 // bn)
    return bn, br, (4 if bn * br <= 8192 else 8)


def rmsnorm_zero_centered(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    N = x.shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    y = torch.empty_like(x2)
    if y.numel() == 0:                 # a zero-size grid is a launch error
        return y.reshape(x.shape)
    bn, br, nw = _tile(N)
    with qdev.device_ctx(x2.device):   # triton launches on the CURRENT card: a layer on another card must set it
        _rmsnorm_k[(triton.cdiv(x2.shape[0], br),)](x2, weight, y, x2.shape[0], N, eps,
                                                    BLOCK_N=bn, BLOCK_R=br, num_warps=nw)
    return y.reshape(x.shape)


def rmsnorm_gated(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    N = x.shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    z2 = gate.reshape(-1, N).contiguous()
    y = torch.empty_like(x2)
    if y.numel() == 0:
        return y.reshape(x.shape)
    bn, br, nw = _tile(N)
    with qdev.device_ctx(x2.device):
        _rmsnorm_gated_k[(triton.cdiv(x2.shape[0], br),)](
            x2, z2, weight, y, x2.shape[0], N, eps, BLOCK_N=bn, BLOCK_R=br,
            ROUND_B=(weight.dtype == x.dtype), num_warps=nw)
    return y.reshape(x.shape)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g, u = gate.contiguous(), up.contiguous()
    y = torch.empty_like(g)
    n = g.numel()
    if n == 0:
        return y
    with qdev.device_ctx(g.device):
        _swiglu_k[(triton.cdiv(n, 4096),)](g, u, y, n, BLOCK=4096, num_warps=8)
    return y
