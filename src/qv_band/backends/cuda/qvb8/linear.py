"""The CUDA kernels of a qvb8 linear. kernels() lists them with the row counts they take; core/kernels.py chooses.

    layer.plan[x.dtype][rows] -> kernel(mod, x, out_dtype)

bind() asks the table once per layer and dtype, with the facts of that weight (its certificates, bf16_gemm, whether
the mma or WMMA kernel can read it). Layers with the same facts share one table. A forward does one lookup.

Until the model adapters list their ops (project_plan.md, step F4), a layer gets a table for every dtype. A layer with
a run_dtype computes fp32 inputs in that dtype, with that dtype's kernels.

Highest priority first (measured; see the notes at the kernels):
  sm_80+      8..48 mma, 49..96 mma in passes
  before      5..16 WMMA, 17..128 WMMA in passes; QVB8_RB=1: 2..16 register-blocked GEMV; 9..16 GEMV in two passes
  both        9+ decode once and one GEMM in x's own dtype (fp16, or bf16 with bf16_gemm); the general kernel
"""
from __future__ import annotations

import functools
import os

import torch
import torch.nn.functional as F

from qv_band.backends.cuda.qvb8 import ext, row_order, wmma
from qv_band.core import Kernel, KernelKey, KernelTable, OpSpec, PlanError, WeightInfo

# Largest row count sent to ext.mma_multi. Clamped to the kernel's own limit (48 = 6 token groups of 8): a larger
# value would make the launcher's TORCH_CHECK fail at run time.
MMA_MAX = max(8, min(48, int(os.environ.get("QV_MMA_MAX_M", "48"))))
RB = os.environ.get("QVB8_RB", "0") == "1"      # register-blocked GEMV before sm_80 (opt-in)
ROWS = 256                                      # every choice is the same from here on: the last kernel has no limit
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def _finish(mod, y, out_dtype):
    if mod.bias is not None:
        y = y + mod.bias.to(y.dtype)
    return y.to(out_dtype)


def _product(x, W, bias):
    """F.linear in the dtype of x and W. An autocast that the caller has switched on would change it."""
    with torch.autocast("cuda", enabled=False):
        return F.linear(x, W, bias)


def _passes(x, most):
    """x in equal passes of at most `most` rows. A row's result does not depend on which rows share its pass."""
    M = x.shape[0]
    step = -(-M // -(-M // most))
    return [x[i:i + step].contiguous() for i in range(0, M, step)]


# -- kernels: fn(mod, x (M, P) contiguous, out_dtype) -> (M, Q) -------------------------------------------------------
def general(mod, x, out_dtype):
    """ext.forward: GEMV up to 8 rows, above that decode once (fp16) and a GEMM with an fp32 result. It takes any
    dtype: a bf16 x is read directly (no fp32 copy), an fp16 one is not widened."""
    code = 0 if mod.bias is not None else 1 if out_dtype == torch.bfloat16 else 2 if out_dtype == torch.float16 else 0   # a bias is added in fp32 first
    y = ext().forward_out(x, mod.ids, mod.min_s, mod.nbits, mod.bit_off, mod.in_features, mod.tau_s,
                          mod.esc_idx, mod.esc_vals, code)
    if mod.bias is not None:
        b = mod.bias.to(y.dtype)
        # y is a fresh kernel output, so an fp16 result takes the bias in place (no extra allocation and pass)
        y = y.add_(b) if y.dtype == torch.float16 else y + b
    return y.to(out_dtype)


def decode_fp16(mod, x, out_dtype):
    """fp16 x (Sonic's UNet): the certified fp16 weight and one fp16 GEMM with the bias inside it, like a dense fp16
    nn.Linear. The general kernel's fp32 result, bias pass and cast cost ~40% of a Sonic UNet step."""
    W = ext().decode(mod.ids, mod.min_s, mod.nbits, mod.bit_off, mod.in_features, mod.tau_s,
                     mod.esc_idx, mod.esc_vals)
    return _product(x, W, None if mod.bias is None else mod.bias.to(torch.float16))


def decode_bf16(mod, x, out_dtype):
    """bf16 x, a bf16-certified pack and bf16_gemm: the model's own precision end to end. The band value is rounded
    once to bf16. (Qwen-Image-Edit: the casts around the general kernel's GEMM were ~22% of the GPU time.)"""
    W = ext().decode_bf16(mod.ids, mod.min_s, mod.nbits, mod.bit_off, mod.in_features, mod.tau_s,
                          mod.esc_idx_bf16, mod.esc_vals_bf16)
    return _product(x, W, None if mod.bias is None else mod.bias.to(torch.bfloat16))


def _mma(mod, x, bf16, ei, ev, starts):
    return ext().mma_multi(x, mod.ids, mod.min_s, mod.nbits, mod.bit_off, mod.in_features, mod.tau_s, ei, ev,
                           mod._mma_perm, mod._mma_tile, bf16, starts, mod._mma_general)


def mma_fp16(mod, x, out_dtype):
    """Tensor cores, each weight decoded once for all rows and rounded once to fp16; x is saturated to fp16."""
    return _finish(mod, _mma(mod, x, False, mod.esc_idx, mod.esc_vals, mod._mma_starts), out_dtype)


def mma_bf16(mod, x, out_dtype):
    """The same with bf16 weights and the bf16 escape table (a bf16-certified pack)."""
    return _finish(mod, _mma(mod, x, True, mod.esc_idx_bf16, mod.esc_vals_bf16, mod._mma_starts_bf16), out_dtype)


# 49..96 rows as equal mma passes (a verify of 4-6 requests, a short prefill tail). Ripple-65B, all 641 linears, the dev GPU:
# 64 rows 1545 -> ~900 ms, 96 rows 1589 -> ~1090 ms against decoding the whole matrix (~3x the traffic of the ids).
def mma_fp16_passes(mod, x, out_dtype):
    return torch.cat([mma_fp16(mod, p, out_dtype) for p in _passes(x, MMA_MAX)])


def mma_bf16_passes(mod, x, out_dtype):
    return torch.cat([mma_bf16(mod, p, out_dtype) for p in _passes(x, MMA_MAX)])


def gemv_passes(mod, x, out_dtype):
    """Before sm_80, 9..16 rows (a speculative verify): GEMV passes of 8. ext.forward would decode the WHOLE matrix
    every step: 1.3 GB for a 27B lm_head shard, and slower than reading the packed ids twice."""
    e = ext()
    y = torch.cat([e.forward(x[i:i + 8].contiguous(), mod.ids, mod.min_s, mod.nbits, mod.bit_off, mod.in_features,
                             mod.tau_s, mod.esc_idx, mod.esc_vals) for i in range(0, x.shape[0], 8)])
    return _finish(mod, y, out_dtype)


def rb_gemv(mod, x, out_dtype):
    """QVB8_RB=1: several same-width rows per warp, 2..8 rows of x per pass; a single one stays on the GEMV (faster).
    1.05-1.6x at kernel level, no end-to-end gain measured on the pipelined V100 pair."""
    e, args = ext(), (mod.ids, mod.min_s, mod.nbits, mod.bit_off, mod.in_features, mod.tau_s, mod.esc_idx, mod.esc_vals)
    parts = [x[i:i + 8].contiguous() for i in range(0, x.shape[0], 8)]
    y = torch.cat([e.gemv_rb(p, *args, mod._rb_perm, mod._rb_tile) if p.shape[0] > 1 else e.forward(p, *args)
                   for p in parts])
    return _finish(mod, y, out_dtype)


def wmma_passes(mod, x, out_dtype):
    return torch.cat([wmma.run(mod, p, out_dtype) for p in _passes(x, 16)])


def no_fp16(mod, x, out_dtype):
    """An fp16+bf16 pack loaded without escape_tables.json has no fp16 escapes: it may only run in bf16."""
    from qv_band.formats.qvb8.escape_split import fp16_missing_error
    raise fp16_missing_error(getattr(mod, "_where", "QVBandLinearV8"))


# -- what each card offers --------------------------------------------------------------------------------------------
def _need(**want):
    """supports(): every named fact of the weight must have this value."""
    def check(spec, info):
        off = [f"{k} is {info.facts[k]}" for k, v in want.items() if info.facts[k] != v]
        return ", ".join(off) or None
    return check


def _not_exact_bf16(spec, info):
    f = info.facts
    return "the exact bf16 path is used" if spec.dtype == "bf16" and f["cert"] and f["gemm"] else None


def _rb_fits(spec, info):
    return None if info.facts["rb"] else "rb is False"


def _rb_fits_wide(spec, info):
    return _rb_fits(spec, info) or _not_exact_bf16(spec, info)


def _wmma_fits(spec, info):
    f = info.facts
    if not f["wmma"] or f["missing"]:
        return "the WMMA kernel cannot read this weight"
    return "a bf16-certified pack keeps its exact bf16 path" if spec.dtype == "bf16" and f["cert"] else None


def kernels(hardware: str, mma: bool) -> list[Kernel]:
    """Every kernel of a qvb8 linear for one card generation. mma: sm_80 and newer."""
    out = []
    for dt in DTYPES:
        key = KernelKey("linear", "qvb8", hardware, dt)

        def add(name, run, rows, priority, supports=None):
            out.append(Kernel(key, name, run, rows, priority, *([supports] if supports else [])))
        add("general", general, (1, None), 0)
        if dt == "fp16":
            add("no_fp16", no_fp16, (1, None), 90, _need(missing=True))
            add("decode_fp16", decode_fp16, (9, None), 10)
        if dt == "bf16":
            add("decode_bf16", decode_bf16, (9, None), 10, _need(cert=True, gemm=True))
        if mma:
            # With fp32 x a bf16-certified pack keeps the general kernel: the fp16 mode saturates x to fp16. With fp16
            # x it takes the fp16 mode, because its fp16 certificate holds on its own.
            want = dict(mma=True) if dt == "fp16" else dict(mma=True, cert=False)
            add("mma_fp16", mma_fp16, (8, MMA_MAX), 20, _need(**want))
            add("mma_fp16_passes", mma_fp16_passes, (MMA_MAX + 1, 2 * MMA_MAX), 20, _need(**want))
            if dt == "bf16":
                add("mma_bf16", mma_bf16, (8, MMA_MAX), 20, _need(mma=True, cert=True))
                add("mma_bf16_passes", mma_bf16_passes, (MMA_MAX + 1, 2 * MMA_MAX), 20, _need(mma=True, cert=True))
            continue
        add("gemv_passes", gemv_passes, (9, 16), 20, _not_exact_bf16)
        add("rb_gemv", rb_gemv, (2, 8), 30, _rb_fits)
        add("rb_gemv_wide", rb_gemv, (9, 16), 30, _rb_fits_wide)
        lo, hi = wmma.MIN_M, wmma.MAX_M
        if lo <= min(hi, 16):
            add("wmma", wmma.run, (lo, min(hi, 16)), 40, _wmma_fits)
        if hi > 16:
            add("wmma_passes", wmma_passes, (max(lo, 17), hi), 40, _wmma_fits)
    return out


# -- bind -------------------------------------------------------------------------------------------------------------
def _in(run_dtype, fn, mod, x, out_dtype):
    """An fp32 input of a linear with a run_dtype: computed and returned in that dtype (swap/run_dtype.py)."""
    return fn(mod, x.to(run_dtype), run_dtype)


@functools.lru_cache(maxsize=None)
def _table(hardware: str, mma: bool) -> KernelTable:
    return KernelTable(kernels(hardware, mma))


@functools.lru_cache(maxsize=None)
def choices(hardware: str, mma_card: bool, facts: tuple) -> dict:
    """{dtype name: row choices} for a weight with these facts; every problem raises PlanError."""
    table, out, problems = _table(hardware, mma_card), {}, []
    for dt in DTYPES:
        key = KernelKey("linear", "qvb8", hardware, dt)
        got, used, why = table.choose(OpSpec("qvb8 linear", "linear", dt, dt, (), "w"), key,
                                      WeightInfo("w", "qvb8", (), 0, dict(facts)), ROWS)
        problems += why
        if got and next(k for k in used if k.name == got[-1].kernel).rows[1] is not None:
            problems.append(f"{key}: {got[-1].kernel} has a row limit, so {ROWS} rows and more have no kernel")
        out[dt] = got
    if problems:
        raise PlanError(problems)
    return out


@functools.lru_cache(maxsize=None)
def _functions(hardware: str, mma_card: bool, facts: tuple, run_dtype) -> dict:
    table, out = _table(hardware, mma_card), {}
    for dt, got in choices(hardware, mma_card, facts).items():
        out[DTYPES[dt]] = table.functions(KernelKey("linear", "qvb8", hardware, dt), got, ROWS)
    out[torch.float64] = out[torch.float32]
    return with_run_dtype(out, run_dtype)


def with_run_dtype(tables: dict, run_dtype) -> dict:
    """The tables of a linear that computes and returns fp32 inputs in run_dtype (None: as they are)."""
    if run_dtype is None:
        return tables
    return {**tables, torch.float32: (None, *(functools.partial(_in, run_dtype, f) for f in tables[run_dtype][1:]))}
    # index 0 is never used


def facts_of(mod, mma_card: bool, use_wmma: bool = True) -> dict:
    """What kernel selection needs to know about a weight: a loaded linear, or only its header (run/start_plan.py)."""
    return dict(cert=mod.bf16_certified, gemm=mod.bf16_gemm, missing=mod.fp16_table_missing,
                mma=mma_card and row_order.mma_fits(mod),
                rb=RB and not mma_card and mod.in_features % 8 == 0 and row_order.aligned(mod),
                wmma=not mma_card and use_wmma and wmma.usable(mod))


def bind(mod, hardware: str, mma_card: bool, use_wmma: bool = True):
    """Give mod its tables (and the extra data its kernels need) and return its forward. use_wmma=False: tests."""
    facts = facts_of(mod, mma_card, use_wmma)
    return attach(mod, facts, _functions(hardware, mma_card, tuple(sorted(facts.items())), mod.run_dtype))


def attach(mod, facts, tables):
    """Give mod these tables and the extra data that their kernels need. Returns its forward."""
    if facts["mma"]:
        row_order.attach(mod)
    if facts["rb"] and "_rb_perm" not in mod._buffers:
        for name, t in zip(("_rb_perm", "_rb_tile"), row_order.sorted_tiles(mod.nbits)):
            mod.register_buffer(name, t, persistent=False)
    mod.__dict__["_plan"] = tables
    return forward


def forward(mod, x: torch.Tensor) -> torch.Tensor:
    shape, dtype = x.shape, x.dtype
    x2 = x.reshape(-1, shape[-1]).to(mod.ids.device).contiguous()
    return mod._plan[dtype][min(x2.shape[0], ROWS)](mod, x2, dtype).reshape(*shape[:-1], mod.out_features)
