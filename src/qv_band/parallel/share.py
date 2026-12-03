"""One rank's share of one linear: THE place where a loaded linear is cut, for every model and every kind of TP.

    cut(lin, device, rows=[(a, b), ...] | cols=(a, b))    the bare share
    column(lin, rows, tp, device, gather=False)           output rows, ready to run
    row(lin, cols, tp, device)                            input columns: partial sums, one all-reduce, then the bias

lin: a qvb8 or qvb8r linear, nn.Linear, or a dense weight (a tensor). cut() also takes another module that multiplies
with its `weight`, such as a dense LoRA matrix. A weight file that is not loaded yet is cut by
run/weight_load.load_weight. How much each rank takes is in parallel/group.py. MoE experts are not cut: each
rank takes whole experts (run/expert_parallel.py)."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from qv_band.formats.qvb8.cut import row_ranges, slice_cols, slice_rows
from qv_band.formats.qvb8.module import QVBandLinearV8
from qv_band.formats.qvb8r.module import QVBandLinearV8R
from qv_band.parallel.linear import ColumnParallelLinear, RowParallelLinear
from qv_band.parallel.threads import xcopy


class DenseShare(nn.Module):
    """Rows or columns of a dense weight."""

    def __init__(self, weight: torch.Tensor, bias=None):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)
        self.out_features, self.in_features = weight.shape

    def forward(self, x):
        return nn.functional.linear(x, self.weight.to(x.dtype), None if self.bias is None else self.bias.to(x.dtype))


def _size(lin) -> tuple[int, int]:
    return tuple(lin.shape) if isinstance(lin, torch.Tensor) else (lin.out_features, lin.in_features)


def _take(t: torch.Tensor, ranges) -> torch.Tensor:
    return torch.cat([t[a:b] for a, b in ranges])


def cut(lin, device, rows=None, cols=None):
    """The rows (with their bias) or the columns (without a bias: it is added once, after the all-reduce)."""
    if (rows is None) == (cols is None):
        raise ValueError("give rows or cols")
    if isinstance(lin, QVBandLinearV8R):
        from qv_band.formats.qvb8r.tp_slice import slice_qvb8r
        if not getattr(lin, "path", None) and lin.min_s.device.type != "cuda":       # no file to cut: its tables are decoded on a card
            lin = copy.deepcopy(lin).to(device)
        out, why = slice_qvb8r(lin, rows=rows, cols=cols, device=device)
        if out is None:
            raise RuntimeError(f"a qvb8r linear of {_size(lin)} cannot be cut: {why}")
        return out
    if isinstance(lin, QVBandLinearV8):
        return slice_rows(lin, rows, device) if rows is not None else slice_cols(lin, cols[0], cols[1], device)
    if isinstance(lin, (nn.Linear, torch.Tensor)):
        w, b = (lin, None) if isinstance(lin, torch.Tensor) else (lin.weight, lin.bias)
        if cols is not None:
            return DenseShare(xcopy(w.detach()[:, cols[0]:cols[1]].contiguous(), device))
        return DenseShare(xcopy(_take(w.detach(), rows), device), None if b is None else xcopy(_take(b.detach(), rows), device))
    w = getattr(lin, "weight", None)
    if isinstance(w, torch.Tensor) and w.dim() == 2 and getattr(lin, "bias", None) is None:
        # its class says how it computes (a dense LoRA matrix: in fp32), so the share is the same class
        part = _take(w.detach(), rows) if rows is not None else w.detach()[:, cols[0]:cols[1]].contiguous()
        share = copy.copy(lin)
        share._parameters, share._buffers, share._modules = dict(lin._parameters), dict(lin._buffers), dict(lin._modules)
        share._parameters["weight"] = nn.Parameter(xcopy(part, device), requires_grad=False)
        return share
    raise TypeError(f"cannot cut a {type(lin).__name__} (qvb8, qvb8r or dense)")


def column(lin, rows, tp, device, gather: bool = False):
    """This rank's output rows. gather: the outputs of all ranks, put together. A dense share without gather is a plain
    module with its weight, as models expect of a dense layer."""
    rows, out = row_ranges(rows), _size(lin)[0]
    if rows == [(0, out)] and isinstance(lin, nn.Module):          # the whole linear: nothing to cut
        share = lin.to(device)
    else:
        share = cut(lin, device, rows=rows)
    if isinstance(share, (DenseShare, nn.Linear)) and not gather:
        return share
    return ColumnParallelLinear(share, tp, out, gather)


def row(lin, cols, tp, device):
    """This rank's input columns. The bias is the same on every rank and is added after the all-reduce."""
    cols, full = tuple(cols), _size(lin)[1]
    b = getattr(lin, "bias", None)
    b = None if b is None else xcopy(b.detach(), device)
    if cols == (0, full) and isinstance(lin, (QVBandLinearV8, QVBandLinearV8R)):
        share = lin.to(device)
        share.bias = None
    else:
        share = cut(lin, device, cols=cols)
        share.bias = None
    return RowParallelLinear(share, tp, full, b)
