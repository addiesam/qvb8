"""The SYCL kernels that read qvb8r weights (Intel GPU): linear, dense decode, embedding rows."""
from __future__ import annotations

import functools
import os

import torch

from qv_band.core import Kernel, KernelKey, KernelTable, OpSpec, PlanError, WeightInfo

DTYPES = ("fp16", "bf16", "fp32")
GEMV_ROWS = 24         # measured: a pass of up to 8 rows takes 1/4 of `chunked`'s time, so three passes are still faster


def ext():
    from qv_band.common.jit_ext import load_sycl_ext
    return load_sycl_ext("qvb8r_sycl", [os.path.join(os.path.dirname(__file__), "qvb8r_sycl.sycl")])


def gemv(mod, x2):
    """Up to GEMV_ROWS rows, in passes of up to 8: the weight is decoded in registers (fp32), and the escapes are
    corrected afterwards."""
    xf = x2.float().contiguous()
    y = ext().gemv(xf, *mod._core(mod.blocks8))
    ext().fix_escapes(xf, mod.esc_uq, mod.esc_ptr, mod.esc_c, mod.esc_delta, y)
    return y


def chunked(mod, x2):
    """More rows: one chunk of output rows at a time is decoded to fp16 (the certified restore, escapes exact) and
    multiplied with fp32 accumulation, as the qvb8 kernel does. The chunks are the module's (Backend.qvb8r_chunk_mb)."""
    xf = x2.float().clamp(-65504, 65504)
    y = xf.new_empty(x2.shape[0], mod.out_features)
    with torch.autocast("xpu", enabled=False):       # it would change the product
        for (t0, nt), (_, _, base, rows, o0, o1, e0, e1) in zip(mod._spans, mod.chunks):
            W = ext().decode_tiles(*mod._core(mod.blocks8), mod.in_features, 0, t0, nt, base, rows)
            if e1 > e0:
                W.view(-1).index_copy_(0, mod.chunk_eflat[e0:e1], mod.chunk_evals[e0:e1].half())
            y.index_copy_(1, mod.chunk_orows[o0:o1], torch.matmul(xf, W.float().t()))      # not y[:, rows]: see _take_rows
    return y


def embedding_rows(mod, rows: torch.Tensor) -> torch.Tensor:
    return ext().embed_rows(rows, *mod._tables(), mod.embedding_dim)


def _has_fp16(spec, info):
    return "the pack has no fp16 escape table (escape_tables.json), and these kernels use it" \
        if info.facts["missing"] else None


def kernels(hardware: str) -> list[Kernel]:
    """Both kernels read fp32 and return it, so they serve every dtype."""
    return [Kernel(KernelKey("linear", "qvb8r", hardware, dt), fn.__name__, fn, rows, supports=_has_fp16)
            for dt in DTYPES for fn, rows in ((gemv, (1, GEMV_ROWS)), (chunked, (GEMV_ROWS + 1, None)))]


def facts_of(mod) -> dict:
    """What kernel selection needs to know: a loaded linear, or only its header (run/start_plan.py)."""
    return dict(cert=mod.bf16_certified, gemm=mod.bf16_gemm, missing=mod.fp16_table_missing)


@functools.lru_cache(maxsize=None)
def _functions(hardware: str, missing: bool) -> tuple:
    table, problems, out = KernelTable(kernels(hardware)), [], None
    for dt in DTYPES:
        key = KernelKey("linear", "qvb8r", hardware, dt)
        got, _, why = table.choose(OpSpec("qvb8r linear", "linear", dt, dt, (), "w"), key,
                                   WeightInfo("w", "qvb8r", (), 0, dict(missing=missing)), GEMV_ROWS + 1)
        problems += why
        out = out if why else table.functions(key, got, GEMV_ROWS + 1)
    if problems:
        raise PlanError(problems)
    return out


def _forward(functions: tuple):
    last = len(functions) - 1

    def forward(mod, x):
        x2 = x.reshape(-1, x.shape[-1])
        y = functions[min(x2.shape[0], last)](mod, x2) if x2.shape[0] else x2.new_empty(0, mod.out_features)
        if mod.bias is not None:
            y = y + mod.bias.to(y.dtype)
        return y.to(x.dtype).reshape(*x.shape[:-1], mod.out_features)
    return forward


def _note_tiles(mod) -> None:
    """The tiles of each of the module's chunks: read from the card once, here, and not at every call."""
    b = mod.blocks8.tolist()                         # (class, first tile, tiles) of every block, in tile order
    mod.__dict__["_spans"] = [(b[b0][1], b[b0 + nb - 1][1] + b[b0 + nb - 1][2] - b[b0][1])
                              for b0, nb, *_ in mod.chunks]


def bind(mod, hardware: str):
    _note_tiles(mod)
    return _forward(_functions(hardware, mod.fp16_table_missing))


def use_plan(mod, binding):
    _note_tiles(mod)
    return _forward(binding.functions["fp16"][:GEMV_ROWS + 2])
