"""Pack reader by checkpoint name, shared by every model that runs its own forward (engine/adapter.BatchTarget):
the dense bundle (model.safetensors) first, else the certified qvb8 restore; packed linears stay packed (QVBandLinearV8),
loaded together after one start check (load_linears)."""
from __future__ import annotations

import json
import os
from typing import NamedTuple

import torch
import torch.nn.functional as F
from safetensors import safe_open

from qv_band.backends import device as qdev


class Later(NamedTuple):
    """A packed linear (or its TP share) that Weights.load_linears() will load."""
    key: str
    path: str
    rows: tuple | None
    cols: tuple | None


class Weights:
    """Pack reader by checkpoint name: dense bundle first, else the certified qvb8 restore. later: linear() only notes a
    packed linear, so that load_linears() can check all of them before it loads the first one."""

    def __init__(self, pack, device, dtype=torch.bfloat16, later=False):
        self.pack, self.device, self.dt, self.later = pack, device, dtype, later
        self.mani = json.load(open(os.path.join(pack, "manifest.json")))["tensors"]
        self.bundle = safe_open(os.path.join(pack, "model.safetensors"), "pt", device=str(device))
        self.bkeys = set(self.bundle.keys())

    def dense(self, k, dtype=None, rows=None, cols=None):
        """The tensor by name in `dtype` (default: the model's); rows / cols = (a, b): only that range of dim 0 / 1."""
        dtype = dtype or self.dt
        if k in self.bkeys:
            w = self.bundle.get_tensor(k)
        else:
            _load_ext = qdev.HW.qvb8_kernels
            from qv_band.formats.qvb8.module import QVBandLinearV8
            path = os.path.join(self.pack, self.mani[k]["pack"])
            if path.endswith(".qvb8r"):                           # its ids as a QVB8 table (lossless)
                from qv_band.formats.qvb8r.to_qvb8 import load_linear_any
                lin = load_linear_any(path, self.device).to(self.device)
            else:
                lin = QVBandLinearV8.from_packfile(path, device=self.device)
            if dtype == torch.bfloat16:      # certified bf16 restore: the fp32 band value rounded once
                w = _load_ext().decode_bf16(lin.ids, lin.min_s, lin.nbits, lin.bit_off, lin.in_features,
                                            lin.tau_s, lin.esc_idx_bf16, lin.esc_vals_bf16)
            else:                            # fp32 band value (fp16: rounded once below)
                from qv_band.common.formats import get_format
                w = get_format("qvb8").decoder(lin).float()
        if rows is not None:
            w = w[rows[0]:rows[1]]
        if cols is not None:
            w = w[:, cols[0]:cols[1]]
        return w.to(dtype).contiguous()

    def linear(self, k, rows=None, cols=None):
        """Matmul module: the qvb8 linear itself (never densified); rows / cols = (a, b): a TP share of it
        (only the bits of those rows / columns)."""
        if k in self.mani and self.mani[k].get("format") != "qvbq":
            x = Later(k, os.path.join(self.pack, self.mani[k]["pack"]), rows, cols)
            return x if self.later else self._load(x)
        w = self.dense(k, rows=rows, cols=cols)
        return lambda x: F.linear(x.to(w.dtype), w)

    def _load(self, x: Later):
        from qv_band.run.weight_load import load_weight           # the loader of every model: whole or a share
        return load_weight(x.path, rows=x.rows, cols=x.cols, device=self.device)

    def load_linears(self, holders, tp, others: dict) -> None:
        """The start check of every linear that is an attribute of `holders`, then load them, several at once. others:
        {what: bytes} that this card will hold too."""
        from types import SimpleNamespace

        from qv_band.parallel.check import check_ranks, share_of
        from qv_band.parallel.weights import _in_features, _out_features
        from qv_band.run.start_plan import check_shares
        from qv_band.run.weight_load import load_parallel
        todo = [(h, n, x) for h in holders for n, x in vars(h).items() if isinstance(x, Later)]
        tp = tp or SimpleNamespace(rank=0, world=1)
        # one tensor may be cut into several ranges on one card (e.g. the q, k, v rows of a fused projection): its
        # shares are checked and counted together
        cut: dict = {}
        for _, _, x in todo:
            if x.rows or x.cols:
                cut.setdefault(x.key, []).append(x)
        kind = lambda x: "row" if x.cols else "col"
        ranges = lambda xs: [x.cols or x.rows for x in xs]
        check_ranks(tp, {k: share_of(os.path.basename(xs[0].path), _out_features(xs[0].path), _in_features(xs[0].path),
                                     kind(xs[0]), ranges(xs) if len(xs) > 1 else (xs[0].cols or xs[0].rows))
                         for k, xs in cut.items()})
        check_shares(os.path.basename(os.path.normpath(self.pack)),
                     {x.key: (x.path, kind(x), ranges(cut[x.key]) if x.key in cut else None) for _, _, x in todo},
                     self.dt, self.device, tp, others=others)
        for (h, n, _), lin in zip(todo, load_parallel(lambda t: self._load(t[2]), todo)):
            setattr(h, n, lin)
