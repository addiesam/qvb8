"""Tensor-parallel linears (Megatron / SGLang style).

One model, N GPUs, every GPU working on the SAME token at the same time. A block's
first projections are split by OUTPUT rows (column-parallel: each GPU owns its heads
or its part of the MLP, no communication); its last projection is split by INPUT
columns (row-parallel: each GPU makes a partial sum, then ONE all-reduce). Two
collectives per transformer layer instead of one gather after every linear (the
design removed on issued ~500 collectives per decode step).

Both splits are exact for QVB8 because the certificate is per weight:

  * a row of a pack carries its own min_s, tau_s, bit width and bit offset, so a set
    of rows is a slice of the per-row vectors plus their bits;
  * a column range of a row is a fixed-width bit range of that row (its ids all have
    the row's width), so it is re-packed once at load. The values are unchanged:
    every restored weight is still within tau of the original.

The local pieces are ordinary QVBandLinearV8 modules, so every kernel path (GEMV,
register-blocked sm_70, tensor-core mma, CUDA graphs) runs unchanged on each GPU.

parallel/share.py cuts the shares (qvb8, qvb8r and dense) and wraps them in these classes.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from qv_band.parallel.group import TPGroup


class ColumnParallelLinear(nn.Module):
    """This GPU's output rows of a linear. Without gather the output stays split (the next
    layer is head- or MLP-local); with gather it is concatenated over the GPUs (lm_head)."""

    def __init__(self, local: nn.Module, tp: TPGroup, full_out: int, gather: bool = False):
        super().__init__()
        self.local, self.tp, self.gather = local, tp, gather
        self.in_features = local.in_features
        self.out_features = full_out if gather else local.out_features
        self.full_out_features = full_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.local(x)
        return self.tp.all_gather_last(y, self.out_features) if self.gather else y


class RowParallelLinear(nn.Module):
    """This GPU's input columns of a linear: a partial sum, completed by one all-reduce.
    The bias is added once, after the reduce, on every GPU (so every GPU ends with the
    same, full output)."""

    def __init__(self, local: nn.Module, tp: TPGroup, full_in: int, bias=None):
        super().__init__()
        self.local, self.tp = local, tp
        self.in_features, self.local_in_features = full_in, local.in_features
        self.out_features = local.out_features
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.tp.all_reduce(self.local(x))
        return y if self.bias is None else y + self.bias.to(y.dtype)
