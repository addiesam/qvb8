"""Triton kernels of the diffusion models: RMSNorm, complex RoPE, SiLU gating, and GEGLU (Sonic's UNet).
ai_engine/pipelines/common/fused_pointwise.py lists the modules that use them."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from qv_band.backends import device as qdev


@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, y_ptr, N, eps,
                    BLOCK: tl.constexpr, HAS_W: tl.constexpr,
                    ROUND_BF16: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    y = x * tl.rsqrt(var + eps)
    # Reference: (x * rsqrt) is fp32, then narrowed to the weight dtype,
    # then multiplied by the weight (rounded to that dtype again).
    if ROUND_BF16:
        y = y.to(tl.bfloat16).to(tl.float32)
    if HAS_W:
        w = tl.load(w_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    tl.store(y_ptr + row * N + offs, y.to(y_ptr.dtype.element_ty), mask=mask)

@triton.jit
def _rope_kernel(x_ptr, fr_ptr, y_ptr, S, H, D2, BLOCK: tl.constexpr):
    # one program per (batch, seq, head); fr is the real view of the complex
    # freqs: (B, S, D2, 2) fp32 holding (cos, sin) pairs.
    pid = tl.program_id(0)
    h = pid % H
    bs = pid // H
    b = bs // S
    s = bs % S
    offs = tl.arange(0, BLOCK)
    m = offs < D2
    base = pid * (2 * D2)
    x0 = tl.load(x_ptr + base + 2 * offs, mask=m, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + base + 2 * offs + 1, mask=m, other=0.0).to(tl.float32)
    fbase = (b * S + s) * (2 * D2)
    c = tl.load(fr_ptr + fbase + 2 * offs, mask=m, other=0.0)
    sn = tl.load(fr_ptr + fbase + 2 * offs + 1, mask=m, other=0.0)
    tl.store(y_ptr + base + 2 * offs, (x0 * c - x1 * sn).to(y_ptr.dtype.element_ty), mask=m)
    tl.store(y_ptr + base + 2 * offs + 1, (x0 * sn + x1 * c).to(y_ptr.dtype.element_ty), mask=m)

@triton.jit
def _silu_mul_kernel(a_ptr, b_ptr, y_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    a = tl.load(a_ptr + i, mask=m, other=0.0).to(tl.float32)
    bb = tl.load(b_ptr + i, mask=m, other=0.0).to(tl.float32)
    s = a * tl.sigmoid(a)
    # Reference rounds silu(a) to the activation dtype before the multiply.
    s = s.to(y_ptr.dtype.element_ty).to(tl.float32)
    tl.store(y_ptr + i, (s * bb).to(y_ptr.dtype.element_ty), mask=m)


@triton.jit
def _geglu_kernel(x_ptr, y_ptr, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    base = row.to(tl.int64) * 2 * N
    a = tl.load(x_ptr + base + offs, mask=m, other=0.0).to(tl.float32)
    g = tl.load(x_ptr + base + N + offs, mask=m, other=0.0).to(tl.float32)
    ge = 0.5 * g * (1.0 + tl.erf(g * 0.7071067811865476))
    # Reference: F.gelu(gate) is a tensor in the activation dtype, THEN multiplied.
    ge = ge.to(y_ptr.dtype.element_ty).to(tl.float32)
    tl.store(y_ptr + row.to(tl.int64) * N + offs, (a * ge).to(y_ptr.dtype.element_ty), mask=m)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """diffusers RMSNorm.forward in one pass. Output dtype follows the weight
    (as the reference does when the weight is half precision)."""
    N = x.shape[-1]
    x2 = x.contiguous().view(-1, N)
    half_w = weight is not None and weight.dtype in (torch.float16, torch.bfloat16)
    out_dtype = weight.dtype if weight is not None else x.dtype
    y = torch.empty(x2.shape, dtype=out_dtype, device=x.device)
    if y.numel() == 0:                   # a zero-size grid is a launch error
        return y.view(x.shape)
    with qdev.device_ctx(x.device):      # triton launches on the CURRENT card: a block on a second card must set it
        _rmsnorm_kernel[(x2.shape[0],)](
            x2, weight if weight is not None else x2, y, N, eps,
            BLOCK=triton.next_power_of_2(N), HAS_W=weight is not None,
            ROUND_BF16=bool(half_w and weight.dtype == torch.bfloat16))
    return y.view(x.shape)


def rope(x: torch.Tensor, freqs_real: torch.Tensor) -> torch.Tensor:
    """x: (B, S, H, D) any float dtype; freqs_real: (B, S, D/2, 2) fp32.
    Equivalent to the complex multiply in ZSingleStreamAttnProcessor."""
    B, S, H, D = x.shape
    x = x.contiguous()
    fr = freqs_real.contiguous()
    y = torch.empty_like(x)
    if y.numel() == 0:
        return y
    with qdev.device_ctx(x.device):
        _rope_kernel[(B * S * H,)](x, fr, y, S, H, D // 2, BLOCK=triton.next_power_of_2(D // 2))
    return y


def silu_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a.contiguous()
    b = b.contiguous()
    y = torch.empty_like(a)
    n = a.numel()
    if n == 0:
        return y
    with qdev.device_ctx(a.device):
        _silu_mul_kernel[(triton.cdiv(n, 1024),)](a, b, y, n, BLOCK=1024)
    return y


def geglu(x: torch.Tensor) -> torch.Tensor:
    """x (..., 2N) -> (..., N): its first half * gelu(its second half)."""
    N = x.shape[-1] // 2
    x2 = x.contiguous().view(-1, 2 * N)
    y = torch.empty((x2.shape[0], N), dtype=x.dtype, device=x.device)
    if y.numel():
        with qdev.device_ctx(x.device):
            _geglu_kernel[(x2.shape[0], triton.cdiv(N, 1024))](x2, y, N, BLOCK=1024)
    return y.view(*x.shape[:-1], N)
