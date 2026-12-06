"""Layer kind "loop.cross_mix": a looped model's per-pass mix of the residual with the previous pass's state
(models/looped_qwen: CrossPassMixer), in torch -- the reference and the fallback of every backend.

    out = x + dk * x + g * ((rmsnorm(m) * w) @ A^T) @ B^T        fp32 maths, out in x's dtype
    rmsnorm(m) = m * rsqrt(mean(m^2) + eps)

x, m [..., H]; w, dk, g [H]; A [r, H]; B [H, r] (fp32). backends/cuda/fused_loop_mix.py does the same in two launches.
"""
from __future__ import annotations

import torch


def cross_mix(x, m, w, a, b, g, dk, eps: float = 1e-5):
    mf, xf = m.float(), x.float()
    u = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps) * w
    return (xf + dk * xf + g * ((u @ a.t()) @ b.t())).to(x.dtype)
