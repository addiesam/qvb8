"""Gated residual streams ("hyper-connections"): the hidden state is n streams wide (n x hidden) between blocks.

A block reads the streams through a low-rank gate and writes its output back to every stream with one weight per
stream:

    hn      = RMSNorm_grouped(h) * (1 + w)                     groups of `hidden` (one per stream)
    m       = sigmoid(up(silu(down(hn) / n)))                  [n * hidden]
    x       = mean_s(m_s * hn_s)                               the block's input [hidden]
    inj     = 2 * sigmoid(inject(hn) / n)                      [n]   (absent on the final mixer)
    h'      = h + inj_s * block(x)                             every stream s

The final mixer (no inject) reduces the n streams to the one vector the head reads. The maths follows the
reference op for op in the model dtype (norm in fp32), so a step matches it bit for bit where the kernels do.
Used by: models/qwen4. Weights: dense (small: 2 x n*hidden x rank per block).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from qv_band.layers.bind import kernels

KERNELS = ("gated_residual.grouped_rms", "gated_residual.mix_mean", "gated_residual.add_inject", "gated_residual.gate_post")


def fused(dtype):
    """The hardware's one-pass kernels of the n-stream steps (Backend.named_kernels), chosen once per dtype."""
    return kernels("gated residual", KERNELS, dtype)


def grouped_rms(x: torch.Tensor, w1: torch.Tensor, group: int, eps: float) -> torch.Tensor:
    """RMSNorm over groups of `group` channels, times w1 (= 1 + weight, fp32); result in x.dtype (fp32 inside)."""
    return fused(x.dtype).grouped_rms(x, w1, group, eps)


class GatedResidual:
    """One gated-residual site (before a block, or the final mixer). W: run/pack_weights.Weights."""

    def __init__(self, W, prefix: str, streams: int, hidden: int, eps: float, inject: bool = True):
        self.n, self.H, self.eps = int(streams), int(hidden), float(eps)
        self.w1 = 1.0 + W.dense(prefix + "hc_norm.weight", torch.float32)
        # dense: thin matrices (rank x n*hidden) run faster as dense GEMMs than as qvb8 GEMVs (measured: +27 us per
        # call packed), and they are small
        down = W.dense(prefix + "input_mix_weight_down.weight")
        self.up = W.dense(prefix + "input_mix_weight_up.weight")
        self.inject = bool(inject)
        # down and inject both read hn: ONE matrix [rank + n, n*H], with the reference's "/ n" folded into it (exact for
        # n a power of two: the GEMM's rounding commutes with it)
        self.r = down.shape[0]
        dj = torch.cat([down, W.dense(prefix + "block_inject_weight.weight")]) if inject else down
        self.dj = (dj.float() / self.n).to(dj.dtype)

    def mix(self, h: torch.Tensor):
        """h [T, n*H] -> (x [T, H], inj [T, n] or None)."""
        n, H = self.n, self.H
        k = fused(h.dtype)
        hn = k.grouped_rms(h, self.w1, H, self.eps)
        a, inj = k.gate_post(F.linear(hn, self.dj), self.r)                    # silu(down hn / n), 2 sigmoid(inject hn / n)
        x = k.mix_mean(F.linear(a, self.up), hn, n)                            # mean_s sigmoid(u_s) * hn_s
        return x, (inj if self.inject else None)

    @staticmethod
    def add(h: torch.Tensor, y: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        """h [T, n*H] + inj_s * y [T, H] on every stream s."""
        return fused(h.dtype).add_inject(h, y.to(h.dtype), inj)

    def nbytes(self) -> int:
        ts = [self.w1, self.dj, self.up]
        return sum(t.numel() * t.element_size() for t in ts)
