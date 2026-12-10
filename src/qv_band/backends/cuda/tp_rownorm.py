"""Row-deterministic RMSNorms for Qwen3.5 / Qwen3.8 (Triton): one program per row, one fixed reduction order, so a
row's result is bit-identical whether it is normalised alone (decode, T=1) or in a block (DFlash verify, T=8).
torch's reduction picks its strategy from the tensor shape: on the 27B, layer 1's input norm differed in the last
bits between a 1-row and an 8-row call, which moved a near-tie and broke "speculative output == plain output".

Same math as transformers' Qwen3_5RMSNorm ((x * rsqrt(mean(x^2) + eps)) * (1 + w), fp32, cast back) and
Qwen3_5RMSNormGated (normalise in fp32, cast, * w in the input dtype, * silu(gate) in fp32, cast back).
`install(model)` swaps the forward of every such module of the model.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_kernel(X, W, G, Y, N, eps, stride, PLUS_ONE: tl.constexpr, GATED: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    msk = offs < N
    x = tl.load(X + row * stride + offs, mask=msk, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    xn = x * (1.0 / tl.sqrt(var + eps))
    w = tl.load(W + offs, mask=msk, other=0.0).to(tl.float32)
    if GATED:
        y = xn.to(tl.float16).to(tl.float32)
        y = (w * y).to(tl.float16).to(tl.float32)
        g = tl.load(G + row * stride + offs, mask=msk, other=0.0).to(tl.float32)
        y = y * (g / (1.0 + tl.exp(-g)))
    elif PLUS_ONE:
        y = xn * (1.0 + w)
    else:
        y = xn * w
    tl.store(Y + row * stride + offs, y.to(tl.float16), mask=msk)


@triton.jit
def _add_rms_kernel(X, R, S, Y, W, N, eps, PLUS_ONE: tl.constexpr, BLOCK: tl.constexpr):
    # s = x + r rounded to x's dtype (what `h = h + o` stores), then the RMSNorm of s: one launch for both
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    msk = offs < N
    s = (tl.load(X + row * N + offs, mask=msk, other=0.0).to(tl.float32)
         + tl.load(R + row * N + offs, mask=msk, other=0.0).to(tl.float32)).to(S.dtype.element_ty)
    tl.store(S + row * N + offs, s, mask=msk)
    x = s.to(tl.float32)
    xn = x * (1.0 / tl.sqrt(tl.sum(x * x, axis=0) / N + eps))
    w = tl.load(W + offs, mask=msk, other=0.0).to(tl.float32)
    y = xn * (1.0 + w) if PLUS_ONE else xn * w
    tl.store(Y + row * N + offs, y.to(Y.dtype.element_ty), mask=msk)


def add_norm(h, r, norm):
    """(h + r, norm(h + r)) in one launch for a norm module install() swapped (its _qv_rms); any other module: the
    add, then the module."""
    spec = getattr(norm, "_qv_rms", None)
    if spec is None:
        h = h + r
        return h, norm(h)
    w, eps, plus_one = spec
    N = h.shape[-1]
    x2, r2 = h.reshape(-1, N).contiguous(), r.reshape(-1, N).contiguous()
    s, y = torch.empty_like(x2), torch.empty_like(x2)
    _add_rms_kernel[(x2.shape[0],)](x2, r2, s, y, w, N, float(eps), PLUS_ONE=plus_one,
                                    BLOCK=triton.next_power_of_2(N), num_warps=4 if N <= 1024 else 8)
    return s.view(h.shape), y.view(h.shape)


def rms_rows(x, w, eps, plus_one=True, gate=None):
    shape = x.shape
    N = shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    y = torch.empty_like(x2)
    g2 = gate.reshape(-1, N).contiguous() if gate is not None else x2
    _rms_kernel[(x2.shape[0],)](x2, w, g2, y, N, eps, N, PLUS_ONE=plus_one, GATED=gate is not None,
                                BLOCK=triton.next_power_of_2(N), num_warps=4 if N <= 1024 else 8)
    return y.reshape(shape)


def install(model, norm=(), gated=()) -> int:
    """The row-deterministic RMSNorm on every module of the classes the model's family adapter names (norm_classes)."""
    norm, gated = tuple(norm), tuple(gated)
    n = 0
    for m in model.modules():
        if isinstance(m, norm):
            m.forward = (lambda mm: lambda x: rms_rows(x, mm.weight, mm.eps, True))(m)
            m._qv_rms = (m.weight, m.eps, True)                  # add_norm fuses the residual add into it
            n += 1
        elif isinstance(m, gated):
            m.forward = (lambda mm: lambda x, gate: rms_rows(x, mm.weight, mm.variance_epsilon, False,
                                                             gate.to(x.dtype)))(m)
            n += 1
    return n
