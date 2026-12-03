"""Every kernel of a qvb8r linear on CUDA, and how one is chosen for each dtype and row count when it is bound.

  1 gemv, 2..8 multi, 9..16 tensor cores, 17+ decode fp16 chunks and multiply
  17..48 on cards with qvb8r_split: tensor-core passes
  bf16 input, certified pack, bf16_gemm: 9+ decode bf16 chunks and multiply (the bias is part of that product)
"""
from __future__ import annotations

import functools

import torch
import torch.nn.functional as F

from qv_band.backends.cuda.qvb8r import ext
from qv_band.core import Kernel, KernelKey, KernelTable, OpSpec, PlanError, WeightInfo

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
ROWS = 49                                      # the last entry of a table: this many rows and more
_FP16_HEADROOM = 16.0     # fallback below: scale X down by this (a power of two: exact) so an fp16 product cannot overflow


def _product(x, W, bias=None):
    """F.linear in the dtype of x and W. An autocast that the caller has switched on would change it."""
    with torch.autocast("cuda", enabled=False):
        return F.linear(x, W, bias)


def _mm_f32(xh: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """(M, P) fp16 @ (n, P)^T fp16 -> fp32 (fp32 accumulate AND fp32 result). F.linear would round the result to fp16,
    where a value past 65504 becomes inf. torch >= 2.8 returns fp32 straight from the GEMM; older torch gets the same
    sum through an exact power-of-two down-scale of X (the result is then rounded to fp16 at 1/16 of the size)."""
    try:
        with torch.autocast("cuda", enabled=False):
            return torch.mm(xh, W.t(), out_dtype=torch.float32)
    except TypeError:
        return _product(xh / _FP16_HEADROOM, W).float() * _FP16_HEADROOM


def escapes(mod, xf, y, delta):
    y = y.contiguous(); ext().fix_escapes(xf, mod.esc_uq, mod.esc_ptr, mod.esc_c, delta, y); return y


def gemv(mod, x2):
    xf = x2.float().contiguous()
    y = ext().gemv(xf.view(-1), *mod._core(mod.blocks8))
    return escapes(mod, xf, y.view(1, -1), mod.esc_delta)


def multi(mod, x2):
    # The kernel reads X transposed (P, MB): one vector load gives a lane all MB rows of its column. Reading (M, P)
    # in place (no copy) measured 2.6x slower on a V100 (MB scalar loads per symbol): keep the copy.
    xf = x2.float().contiguous()
    xk = x2.contiguous() if x2.dtype == torch.bfloat16 else xf
    return escapes(mod, xf, ext().multi(xk, *mod._core(mod.blocks8)), mod.esc_delta)


def tc(mod, x2):
    xf = x2.float().contiguous()
    xh = xf.clamp(-65504, 65504).half().contiguous()                     # saturating fp16, as QVB8's mma path
    y = ext().tc(xh, *mod._core(mod.blocks16), mod.T)
    return escapes(mod, xf, y, mod.esc_delta16)


def chunked_bf16(mod, x2):
    """bf16 GEMM, the bias fused into it (one rounding, as QVB8's cuBLASLt epilogue): the result already holds the bias."""
    y = torch.empty(x2.shape[0], mod.out_features, device=x2.device, dtype=torch.bfloat16)
    bias = None if mod.bias is None else mod.bias.to(torch.bfloat16)
    if len(mod.chunks_bf16) == 1 and x2.shape[0] >= mod.in_features:
        # ONE chunk and more rows of X than columns of W (image / video token counts): put the decoded WEIGHT rows back in
        # output order (a contiguous Q x P row copy) and let the GEMM write y directly, as _chunked does. The y[:, orows]
        # below is a strided column scatter of the whole M x Q result -- Qwen-Image-Edit 1 MP: 0.9 s of index_put per
        # call, 11%. Same values: each output element is the same row . column product plus the same bias.
        # decoded straight into output row order (row_base -1, as dense()): no row copy after it
        W = whole(mod, torch.bfloat16)
        return _product(x2, W, bias)
    for b0, nb, base, rows, o0, o1, e0, e1 in mod.chunks_bf16:
        W = ext().decode(*mod._core(mod.blocks8), mod.in_features, 1, b0, nb, base, rows)
        if e1 > e0:
            W.view(-1)[mod.chunk_eflat_bf16[e0:e1]] = mod.chunk_evals_bf16[e0:e1].to(torch.bfloat16)
        y[:, mod.chunk_orows[o0:o1]] = _product(x2, W, None if bias is None else bias[mod.chunk_orows[o0:o1]])
    return y


def chunked(mod, x2):
    # fp16 weight x saturating fp16 X, fp32 accumulate: QVB8's M > 8 precision (a bf16 weight would carry 3
    # fewer mantissa bits)
    # cast then clamp == clamp in fp32 then cast (|x| > 65504 becomes 65504 or inf, both clamp to 65504),
    # without a full fp32 copy of X (34 MB for a 512-token MLP down_proj input)
    xh = x2.half()
    xh = xh.clamp(-65504, 65504) if xh is x2 else xh.clamp_(-65504, 65504)   # fp16 in: .half() is x2 itself, never clamp the caller's tensor in place
    y = torch.empty(x2.shape[0], mod.out_features, device=x2.device, dtype=x2.dtype)
    # fp32 or bf16 activation: the product is accumulated AND returned in fp32, then rounded ONCE to the activation dtype
    # (QVB8's path; an fp16-output GEMM would round twice, and a value past 65504 becomes inf: an fp32 STREAM -- a network
    # trained in bf16 on a GPU without bf16, e.g. MiniMax-H3 on a V100 -- would turn NaN). An fp16 activation: F.linear.
    wide = x2.dtype in (torch.float32, torch.bfloat16)
    if len(mod.chunks) == 1 and x2.dtype != torch.bfloat16:
        Wo = whole(mod, torch.float16)
        return _mm_f32(xh, Wo).to(x2.dtype) if wide else _product(xh, Wo)
    for b0, nb, base, rows, o0, o1, e0, e1 in mod.chunks:
        W = ext().decode(*mod._core(mod.blocks8), mod.in_features, 0, b0, nb, base, rows)
        if e1 > e0:
            W.view(-1)[mod.chunk_eflat[e0:e1]] = mod.chunk_evals[e0:e1].half()
        y[:, mod.chunk_orows[o0:o1]] = _mm_f32(xh, W).to(x2.dtype) if wide else _product(xh, W)
    return y


def whole(mod, dtype):
    """The whole weight (Q, P) fp16 / bf16 in output row order, escapes applied: the decode writes each row at its
    own index (row_base -1); the escape tables of that order (esc_flat*) are the ones dense() uses."""
    W = ext().decode(*mod._core(mod.blocks8), mod.in_features, 0 if dtype == torch.float16 else 1,
                           0, mod.blocks8.shape[0], -1, 0)
    ef, ev = (mod.esc_flat_bf16, mod.esc_val_bf16) if dtype == torch.bfloat16 else (mod.esc_flat, mod.esc_val)
    if ef.numel():
        W.view(-1)[ef] = ev.to(W.dtype)
    return W


def tc_passes(mod, x2):
    """17..48 rows (a verify step of 2-3 requests): equal passes of up to 16 rows, instead of decoding the whole matrix
    for one GEMM. Ripple-65B qvb8r 2.5e-3, all linears, the dev GPU: 32 rows 2276 -> 1207 ms, 48 rows 2292 -> 1809 ms; at 64
    rows the GEMM is level again. A row's result does not depend on its pass. Measured on sm_121 only."""
    M = x2.shape[0]
    step = -(-M // -(-M // 16))
    return torch.cat([_PASS[min(M - i, step)](mod, x2[i:i + step]) for i in range(0, M, step)])


_PASS = (None, gemv) + (multi,) * 7 + (tc,) * 8


def no_fp16(mod, x2):
    from qv_band.formats.qvb8.escape_split import fp16_missing_error
    raise fp16_missing_error(mod._where)


def _with_bias(fn):
    @functools.wraps(fn)
    def run(mod, x2):
        y = fn(mod, x2)
        return y if mod.bias is None else y + mod.bias.to(y.dtype)
    return run


def _empty(mod, x2):
    return x2.new_empty(0, mod.out_features)


def kernels(hardware: str, split: bool) -> list[Kernel]:
    out = []
    for dt in DTYPES:
        key = KernelKey("linear", "qvb8r", hardware, dt)
        for fn, rows in ((gemv, (1, 1)), (multi, (2, 8)), (tc, (9, 16)), (chunked, (17, None))):
            out.append(Kernel(key, fn.__name__, _with_bias(fn), rows, 10))
        if split:
            out.append(Kernel(key, "tc_passes", _with_bias(tc_passes), (17, 48), 20))
    out.append(Kernel(KernelKey("linear", "qvb8r", hardware, "bf16"), "chunked_bf16", chunked_bf16, (9, None), 30,
                      lambda spec, info: None if info.facts["cert"] and info.facts["gemm"] else "no exact bf16 product"))
    out.append(Kernel(KernelKey("linear", "qvb8r", hardware, "fp16"), "no_fp16", no_fp16, (1, None), 90,
                      lambda spec, info: None if info.facts["missing"] else "the pack has its fp16 table"))
    return out


@functools.lru_cache(maxsize=None)
def tables(hardware: str, split: bool, cert: bool, gemm: bool, missing: bool, run_dtype) -> dict:
    """{input dtype: (the dtype it is computed and returned in, functions by row count)}"""
    table, out, problems = KernelTable(kernels(hardware, split)), {}, []
    info = WeightInfo("w", "qvb8r", (), 0, dict(cert=cert, gemm=gemm, missing=missing))
    for name, dt in DTYPES.items():
        key = KernelKey("linear", "qvb8r", hardware, name)
        got, _, why = table.choose(OpSpec("qvb8r linear", "linear", name, name, (), "w"), key, info, ROWS)
        problems += why
        if not why:
            out[dt] = (dt, (_empty, *table.functions(key, got, ROWS)[1:]))
    if problems:
        raise PlanError(problems)
    out[torch.float64] = (torch.float64, out[torch.float32][1])
    if run_dtype is not None:
        out[torch.float32] = out[run_dtype]
    return out


def facts_of(mod) -> dict:
    """What kernel selection needs to know: a loaded linear, or only its header (run/start_plan.py)."""
    return dict(cert=mod.bf16_certified, gemm=mod.bf16_gemm, missing=mod.fp16_table_missing)


def use_plan(mod, binding):
    """The functions of the execution plan. Rows 0 (an empty input) need no kernel."""
    out = {dt: (dt, (_empty, *binding.functions[name][1:])) for name, dt in DTYPES.items()}
    out[torch.float64] = (torch.float64, out[torch.float32][1])
    if mod.run_dtype is not None:
        out[torch.float32] = out[mod.run_dtype]
    mod.__dict__["_plan"] = out
    return forward


def bind(mod, hardware: str, split: bool):
    mod.__dict__["_plan"] = tables(hardware, split, mod.bf16_certified, mod.bf16_gemm, mod.fp16_table_missing,
                                   mod.run_dtype)
    return forward


def forward(mod, x):
    dtype, functions = mod._plan[x.dtype]
    x2 = x.reshape(-1, x.shape[-1]).to(mod.words.device).to(dtype)
    return functions[min(x2.shape[0], ROWS)](mod, x2).to(dtype).reshape(*x.shape[:-1], mod.out_features)
