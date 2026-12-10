"""The SYCL kernels that read qvb8 weights (Intel GPU): linear, dense decode, embedding rows."""
from __future__ import annotations

import functools
import os

import torch

from qv_band.core import Kernel, KernelKey, KernelTable, OpSpec, PlanError, WeightInfo

DTYPES = ("fp16", "bf16", "fp32")


def ext():
    from qv_band.common.jit_ext import load_sycl_ext
    return load_sycl_ext("qvb8_sycl", [os.path.join(os.path.dirname(__file__), "qvb8_sycl.sycl")])


def linear(mod, x: torch.Tensor) -> torch.Tensor:
    """Up to 40 rows: GEMV passes, the weight decoded in registers. More: blocks of output rows decoded to fp16 and
    multiplied, one temporary buffer reused. The kernel itself takes the split, so this is one entry for every row
    count. Its result is x's dtype (few rows, no escapes) or fp32; the cast below is a no-op for the first."""
    shape, out_dtype = x.shape, x.dtype
    with torch.autocast("xpu", enabled=False):       # the many-row path uses torch.matmul, which autocast would change
        y = ext().forward(x.reshape(-1, shape[-1]).contiguous(), mod.ids, mod.min_s, mod.nbits, mod.bit_off,
                          mod.in_features, mod.tau_s, mod.esc_idx, mod.esc_vals)
    if mod.bias is not None:
        y += mod.bias.to(y.dtype)
    return y.to(out_dtype).reshape(*shape[:-1], mod.out_features)


def embedding_rows(mod, rows: torch.Tensor) -> torch.Tensor:
    return ext().decode_rows(rows.to(torch.int64).contiguous(), mod.ids, mod.min_s, mod.nbits, mod.bit_off,
                             mod.embedding_dim, mod.tau_s)


def _has_fp16(spec, info):
    return "the pack has no fp16 escape table (escape_tables.json), and this kernel restores fp16" \
        if info.facts["missing"] else None


def kernels(hardware: str) -> list[Kernel]:
    return [Kernel(KernelKey("linear", "qvb8", hardware, dt), "sycl", linear, supports=_has_fp16) for dt in DTYPES]


@functools.lru_cache(maxsize=None)
def _choose(hardware: str, missing: bool):
    table, problems, fn = KernelTable(kernels(hardware)), [], None
    for dt in DTYPES:
        key = KernelKey("linear", "qvb8", hardware, dt)
        got, used, why = table.choose(OpSpec("qvb8 linear", "linear", dt, dt, (), "w"), key,
                                      WeightInfo("w", "qvb8", (), 0, {"missing": missing}), 1)
        problems += why
        fn = used[0].run if used else fn
    if problems:
        raise PlanError(problems)
    return fn


def bind(mod, hardware: str):
    return _choose(hardware, mod.fp16_table_missing)
