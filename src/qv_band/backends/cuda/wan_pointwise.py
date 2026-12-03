"""Triton kernels of the Wan2.2-S2V DiT: LayerNorm with per-segment modulation, the gated residual, and RMSNorm with
RoPE. Each is one pass over the data. ai_engine/pipelines/models/wan_s2v/wan_s2v_fast.py lists the modules that use
them and says why they exist.

Rounding follows the reference where it matters. LayerNorm and modulation are fp32 and rounded to bf16 once (what the
next linear's input is). The gated residual is fp32, whatever x was (only the first block gets bf16). RMSNorm normalises in fp32, rounds to the input dtype and multiplies
by the fp32 weight; RoPE is fp32 (Wan: float64) and rounded once to bf16."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from qv_band.backends import device as qdev


@triton.jit
def _ln_mod_kernel(x_ptr, shift_ptr, scale_ptr, y_ptr, L, C, seg_idx, eps, BLOCK: tl.constexpr):
    # One row = one token.
    row = tl.program_id(0)
    b = row // L
    seg = ((row % L) >= seg_idx).to(tl.int32)
    offs = tl.arange(0, BLOCK)
    m = offs < C
    x = tl.load(x_ptr + row.to(tl.int64) * C + offs, mask=m, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / C
    xc = tl.where(m, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / C
    y = xc * tl.rsqrt(var + eps)
    e_off = (b * 2 + seg) * C + offs
    sh = tl.load(shift_ptr + e_off, mask=m, other=0.0)
    sc = tl.load(scale_ptr + e_off, mask=m, other=0.0)
    y = y * (1.0 + sc) + sh
    tl.store(y_ptr + row.to(tl.int64) * C + offs, y.to(tl.bfloat16), mask=m)


@triton.jit
def _gate_res_kernel(x_ptr, y_ptr, g_ptr, o_ptr, L, C, seg_idx, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    b = row // L
    seg = ((row % L) >= seg_idx).to(tl.int32)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < C
    base = row.to(tl.int64) * C + offs
    x = tl.load(x_ptr + base, mask=m, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + base, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + (b * 2 + seg) * C + offs, mask=m, other=0.0)
    tl.store(o_ptr + base, x + y * g, mask=m)


@triton.jit
def _rms_rope_kernel(x_ptr, w_ptr, cos_ptr, sin_ptr, y_ptr, S, C2, D2, eps, ROUND_BF16: tl.constexpr, BLOCK: tl.constexpr):
    # One row = one token's full q (or k) vector of C = 2*C2 values, read as interleaved (real, imag) pairs. RMS over
    # all C, then RoPE per pair with the token's angle for pair index (k mod D2): the same angles for every head.
    row = tl.program_id(0)
    s = row % S
    b = row // S
    k = tl.arange(0, BLOCK)
    m = k < C2
    base = row.to(tl.int64) * (2 * C2)
    xr = tl.load(x_ptr + base + 2 * k, mask=m, other=0.0).to(tl.float32)
    xi = tl.load(x_ptr + base + 2 * k + 1, mask=m, other=0.0).to(tl.float32)
    ms = (tl.sum(xr * xr, axis=0) + tl.sum(xi * xi, axis=0)) / (2 * C2)
    r = tl.rsqrt(ms + eps)
    yr = xr * r
    yi = xi * r
    if ROUND_BF16:                    # WanRMSNorm: .type_as(x) before * weight
        yr = yr.to(tl.bfloat16).to(tl.float32)
        yi = yi.to(tl.bfloat16).to(tl.float32)
    yr = yr * tl.load(w_ptr + 2 * k, mask=m, other=1.0)
    yi = yi * tl.load(w_ptr + 2 * k + 1, mask=m, other=1.0)
    j = k % D2
    cs_off = (b * S + s).to(tl.int64) * D2 + j
    c = tl.load(cos_ptr + cs_off, mask=m, other=1.0)
    sn = tl.load(sin_ptr + cs_off, mask=m, other=0.0)
    tl.store(y_ptr + base + 2 * k, (yr * c - yi * sn).to(tl.bfloat16), mask=m)
    tl.store(y_ptr + base + 2 * k + 1, (yr * sn + yi * c).to(tl.bfloat16), mask=m)


def segment_layernorm(x, eps, shift, scale, seg_idx):
    B, L, C = x.shape
    x = x.contiguous()
    y = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    if y.numel():
        with qdev.device_ctx(x.device):
            _ln_mod_kernel[(B * L,)](x, shift.float().contiguous(), scale.float().contiguous(), y, L, C, int(seg_idx),
                                     float(eps), BLOCK=triton.next_power_of_2(C), num_warps=8)
    return y


def segment_residual(x, y, gate, seg_idx):
    B, L, C = x.shape
    x, y = x.contiguous(), y.contiguous()
    o = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    if o.numel():
        with qdev.device_ctx(x.device):
            _gate_res_kernel[(B * L, triton.cdiv(C, 2048))](x, y, gate.float().contiguous(), o, L, C, int(seg_idx),
                                                            BLOCK=2048)
    return o


_ROUND_BF16 = {torch.bfloat16: True, torch.float16: False, torch.float32: False}


def rms_rope(x, weight, eps, cos, sin):
    B, S, C = x.shape
    x = x.contiguous()
    y = torch.empty((B, S, C), dtype=torch.bfloat16, device=x.device)
    if y.numel():
        with qdev.device_ctx(x.device):
            _rms_rope_kernel[(B * S,)](x, weight.float().contiguous(), cos, sin, y, S, C // 2, cos.shape[-1], float(eps),
                                       ROUND_BF16=_ROUND_BF16[x.dtype], BLOCK=triton.next_power_of_2(C // 2), num_warps=8)
    return y
