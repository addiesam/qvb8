"""Hardware NVFP4 (FP4 x FP4) expert matmul for the Blackwell tensor cores.

The qvbq pack already stores every expert in NVFP4 layout: e2m1 codes two per byte
(``q`` [E, N, K/2]), an e4m3 scale per 16 k for each row (``s`` [E, N, K/16], GN=1,
GK=16) and an optional fp32 per-row global factor (``f`` [E, N]). The Triton kernel in
``triton_mm.py`` decodes those codes to bf16 and runs a bf16 x bf16 ``tl.dot``; this
module instead feeds the codes straight to the FP4 tensor cores, so the matmul itself
runs at FP4 rate:

    y[pair, n] = f[e, n] * sum_k  x4[pair, k] * w4[e, n, k]

The activation is quantised to NVFP4 on the fly (per-16 e4m3 block scale, nearest e2m1
code). Two grouped paths, chosen ONCE at start from the device compute capability
(never a runtime fallback):

  * CC (9, 0) / (10, 0) -- Hopper / Blackwell datacenter: ``aten::_scaled_grouped_mm_v2``
    with the BlockWise1x16 recipe: activations stacked [M, K/2] sorted by expert,
    weights [E, K/2, N] (the pack's [E, N, K/2] transposed -- a byte keeps its two
    k-codes, only row/column order moves), ``offs`` [E] = each expert's ending row.
  * any other CC with FP4 cores (the dev GPU = sm_121): torch refuses grouped scaled mm
    outside CC 9.0/10.0, so one single FP4 matmul per expert (same operands, scales
    swizzled per group). Same result, E kernel launches instead of one.

STATUS -- GPU-verified on the dev GPU (sm_121) with poc_fp4_gpu.py:
  * single FP4 matmul (F.scaled_mm / _scaled_mm_v2, BlockWise1x16 + SWIZZLE_32_4_4)
    runs and is numerically exact: fp32 out rel err 8e-8, bf16 out rel err 3e-3
    (= bf16 rounding) against a dequantised reference.
  * scale_a layout is [M, K/16], scale_b layout is [N, K/16] (the op's size check
    rejects [K/16, N]); both are flattened into the SWIZZLE_32_4_4 blocked layout,
    and the swizzle args are REQUIRED (empty lists -> "swizzle_a must have 1 value").
  * the kernel ignores the sign bit of the e4m3 scales; quantize_nvfp4 only ever
    produces positive scales (amax/6), so this cannot bite in practice.
  * _scaled_grouped_mm(_v2) refuses sm_121 ("only supported on ... CC = [9.0, 10.0]"),
    hence the per-expert path above.
WIRED: QVBQExperts picks fp4_matmul for its many-pair path when
QV_QVBQ_FP4=1 (kernels.matmul_kernel_for, decided at layer build; tests/
test_qvbq_fp4_experts.py). Measured on the dev GPU (shared card), layer 0's real 256-expert
stack: prefill chunk 4096 tokens 76.6 ms vs the Triton kernel's 93.1 ms (~1.2x);
T=512 63.8 vs 10.6 ms (the per-expert loop's launch overhead at ~16 rows/expert);
~14% rel err vs the Triton kernel on random data (activation quantisation).
NOT yet verified: accuracy on a real model, and the grouped-v2 path (no CC 9.0/10.0
card here). Opt-in through QV_QVBQ_FP4=1 so the default path is untouched.
"""
from __future__ import annotations

import os

import torch

# nearest-e2m1 magnitude grid {0,.5,1,1.5,2,3,4,6}: the midpoints between consecutive
# values. bucketize(mag, midpoints) -> 0..7 is the e2m1 magnitude index.
_E2M1_MIDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_BLOCKWISE_1X16 = 2                       # int(F.ScalingType.BlockWise1x16): one e4m3 scale per 16 k
_SWIZZLE_32_4_4 = 1                       # int(F.SwizzleType.SWIZZLE_32_4_4): blocked scale layout

_FP4_ENV = os.environ.get("QV_QVBQ_FP4", "0") == "1"


def fp4_supported() -> bool:
    """This card has NVFP4 tensor cores AND the run asked for them (QV_QVBQ_FP4=1)."""
    from qv_band.backends import device as qdev
    return bool(getattr(qdev.HW, "qvbq_fp4", False)) and _FP4_ENV


def quantize_nvfp4(x: torch.Tensor, GK: int = 16):
    """NVFP4-quantise activations. ``x`` [M, K] (any float dtype) ->
    ``(x4 [M, K/2] float4_e2m1fn_x2, x_scale [M, K/GK] float8_e4m3fn)``.

    Per GK consecutive k: the e4m3 block scale is amax/6 (6 = the largest e2m1 value),
    each element takes the nearest e2m1 code of x/scale. Two codes per byte, the even k
    in the low nibble -- the pack's own layout, so ``dense()`` decodes it back.
    """
    M, K = x.shape
    if K % GK:
        raise ValueError(f"quantize_nvfp4: K={K} not a multiple of GK={GK}")
    xf = x.float().reshape(M, K // GK, GK)
    amax = xf.abs().amax(dim=-1, keepdim=True)                    # [M, K/GK, 1]
    scale = (amax / 6.0).to(torch.float8_e4m3fn)                  # e4m3 block scale
    v = xf / scale.float()
    mag_idx = torch.bucketize(v.abs(), _E2M1_MIDS_tensor(x.device))   # 0..7
    code = ((v < 0).to(torch.uint8) << 3) | mag_idx.to(torch.uint8)   # 0..15 (sign | magnitude)
    code = code.reshape(M, K)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)   # [M, K/2]
    return packed.view(torch.float4_e2m1fn_x2), scale.reshape(M, K // GK)


_MIDS_CACHE: dict = {}


def _E2M1_MIDS_tensor(device):
    t = _MIDS_CACHE.get(device)
    if t is None:
        t = _MIDS_CACHE[device] = torch.tensor(_E2M1_MIDS, device=device, dtype=torch.float32)
    return t


def prepare_fp4_weight(w):
    """An QVBQWeight (e2m1, e4m3 per-16, GN=1, GK=16) -> grouped-matmul operands.

    Returns ``(mat_b [E, K/2, N] float4_e2m1fn_x2, scale_b float8_e4m3fn,
    f [E, N] fp32 or None)``. Done once when the module is built, not per call.

    The layouts follow the grouped mode decided at start (fp4_grouped_mode):
      * per_expert (the dev GPU sm_121): mat_b is a COLUMN-MAJOR VIEW of the pack's
        [E, N, K/2] (``q.view(fp4).transpose(1, 2)``, no copy) and scale_b stays
        [E, N, K/16]. GPU-verified: the single-matmul kernel needs mat_b
        column-major [K/2, N]; a row-major one fails with
        CUBLAS_STATUS_NOT_SUPPORTED.
      * grouped_v2 (CC 9.0/10.0): mat_b [E, K/2, N] contiguous transpose (the
        pack's [E, N, K/2] transposed -- a byte keeps its two k-codes, only
        row/column order moves) and scale_b [E, K/16, N].
    """
    if w.code_name != "e2m1" or w.scale_name != "e4m3" or w.GN != 1 or w.GK != 16:
        raise ValueError(f"prepare_fp4_weight: expected NVFP4 (e2m1 + e4m3 per-16, GN=1 GK=16), "
                         f"got code={w.code_name} scale={w.scale_name} GN={w.GN} GK={w.GK}")
    if fp4_grouped_mode() == "per_expert":
        mat_b = w.q.view(torch.float4_e2m1fn_x2).transpose(1, 2)      # [E, K/2, N] col-major view
        scale_b = w.s.view(torch.float8_e4m3fn)                       # [E, N, K/16]
    else:
        mat_b = w.q.transpose(1, 2).contiguous().view(torch.float4_e2m1fn_x2)     # [E, K/2, N]
        scale_b = w.s.transpose(1, 2).contiguous().view(torch.float8_e4m3fn)      # [E, K/16, N]
    return mat_b, scale_b, w.f


def _ceil_div(a, b):
    return (a + b - 1) // b


def _to_blocked(x):
    """[H, W] e4m3 scales -> flattened SWIZZLE_32_4_4 blocked layout (cuBLAS D-block
    scaling factors layout, same as torch.testing._internal.common_quantized.to_blocked).
    Pads rows to a multiple of 128 and cols to a multiple of 4 with zeros."""
    rows, cols = x.shape
    nrb, ncb = _ceil_div(rows, 128), _ceil_div(cols, 4)
    pr, pc = nrb * 128, ncb * 4
    if (rows, cols) != (pr, pc):
        p = torch.zeros((pr, pc), device=x.device, dtype=x.dtype)
        p[:rows, :cols] = x
        x = p
    blocks = x.view(nrb, 128, ncb, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


_GROUPED_V2_CC = ((9, 0), (10, 0))         # torch only allows grouped scaled mm on these
_grouped_mode: str | None = None          # decided once, at first use (start-up)


def fp4_grouped_mode() -> str:
    """``"grouped_v2"`` on CC 9.0/10.0, else ``"per_expert"`` (the dev GPU sm_121). Decided
    once from the device capability -- a start-up kernel choice, never a runtime
    fallback (rules.md: no automatic switching)."""
    global _grouped_mode
    if _grouped_mode is None:
        cc = tuple(torch.cuda.get_device_capability())
        _grouped_mode = "grouped_v2" if cc in _GROUPED_V2_CC else "per_expert"
    return _grouped_mode


def fp4_grouped_mm(x4, x_scale, mat_b, scale_b, offs, *, out_dtype=torch.bfloat16):
    """``y [M, N]``: grouped FP4 x FP4 matmul, BlockWise1x16 on both sides.

    ``x4`` [M, K/2], ``x_scale`` [M, K/16] (activations, rows sorted by expert);
    ``offs`` [E] int32 = each expert's ending row (group g owns rows offs[g-1]:offs[g]).
    ``mat_b``/``scale_b`` are what ``prepare_fp4_weight`` returned for the mode
    decided at start: per_expert -> mat_b [E, K/2, N] column-major view of the pack's
    [E, N, K/2], scale_b [E, N, K/16]; grouped_v2 -> mat_b [E, K/2, N] contiguous,
    scale_b [E, K/16, N].
    """
    if fp4_grouped_mode() == "grouped_v2":
        # swizzle args are required for BlockWise1x16 (GPU-verified on sm_121; the
        # grouped op itself only runs on CC 9.0/10.0).
        return torch.ops.aten._scaled_grouped_mm_v2(
            x4, mat_b, [x_scale], [_BLOCKWISE_1X16], [_SWIZZLE_32_4_4],
            [scale_b], [_BLOCKWISE_1X16], [_SWIZZLE_32_4_4],
            offs, None, out_dtype, [], False)
    # per-expert single FP4 matmuls (the dev GPU sm_121: grouped scaled mm is refused there).
    # Single-matmul layouts (GPU-verified): mat_a [m, K/2], mat_b COLUMN-MAJOR [K/2, N]
    # (prepare_fp4_weight hands over exactly that view), scale_a [m, K/16] and
    # scale_b [N, K/16], both flattened into the blocked swizzle layout.
    import torch.nn.functional as F
    sw = F.SwizzleType.SWIZZLE_32_4_4
    outs = []
    start = 0
    offs_list = offs.tolist()
    for g in range(mat_b.shape[0]):
        end = offs_list[g]
        if end > start:
            outs.append(F.scaled_mm(
                x4[start:end], mat_b[g],
                _to_blocked(x_scale[start:end]), F.ScalingType.BlockWise1x16,
                _to_blocked(scale_b[g]), F.ScalingType.BlockWise1x16,
                swizzle_a=sw, swizzle_b=sw, output_dtype=out_dtype))
        start = end
    if not outs:
        return torch.empty((0, mat_b.shape[2]), device=x4.device, dtype=out_dtype)
    return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]


def _fp4_mat_b(w):
    """mat_b for the per-expert hardware path: a COLUMN-MAJOR view of the pack's
    [E, N, K/2] -- zero copy, and always current (QVBQHostExperts rewrites its cache
    slots in place; a view follows, a cached copy would go stale)."""
    return w.q.view(torch.float4_e2m1fn_x2).transpose(1, 2)              # [E, K/2, N]


def fp4_matmul(x, w, sorted_ids, blk_expert, n_pairs, topk, *, weights=None,
               x_is_pairs=False, block_m=16, out_dtype=torch.bfloat16):
    """Drop-in for triton_mm.qvbq_matmul over NVFP4 weights -- the hardware FP4 path.

    Same contract: y[pair, N] = x[row] @ W[e].T with W = codes * e4m3 per-16 scales *
    f[e, n], times weights[pair] when given. The difference: the FP4 tensor cores need
    BOTH operands in FP4, so x is quantised to NVFP4 on the fly (quantize_nvfp4) -- the
    result differs from the Triton kernel by the activation quantisation error only
    (the weight side is the same codes, applied exactly). One single matmul per touched
    expert (the verified the dev GPU path); ONE host sync per call (the touched experts), so
    not CUDA-graph capturable -- QVBQExperts only picks this kernel for the many-pair
    path; decode (few pairs, and graph capture) stays on the per-pair kernel."""
    import torch.nn.functional as F
    y = torch.empty(n_pairs, w.N, dtype=out_dtype, device=x.device)
    if n_pairs == 0:
        return y
    mat_b = _fp4_mat_b(w)
    s = w.s.view(torch.float8_e4m3fn)                                    # [E, N, K/16]
    be = blk_expert.long()
    sid = sorted_ids.view(-1, block_m)
    valid = sid < n_pairs
    touched = torch.unique(be[be >= 0]).tolist()                         # the one host sync
    x4, xs = quantize_nvfp4(x)                                           # [T, K/2], [T, K/16]
    # float4/e4m3 have no index_cuda: gather through uint8 views (1 byte each), view back
    x4b, xsb = x4.view(torch.uint8), xs.view(torch.uint8)
    sw = F.SwizzleType.SWIZZLE_32_4_4
    div = 1 if x_is_pairs else topk
    for e in touched:
        rows = sid[(be == e).unsqueeze(1) & valid].long()               # this expert's pairs
        tok = rows // div
        ye = F.scaled_mm(x4b[tok].view(torch.float4_e2m1fn_x2), mat_b[e],
                         _to_blocked(xsb[tok].view(torch.float8_e4m3fn)), F.ScalingType.BlockWise1x16,
                         _to_blocked(s[e]), F.ScalingType.BlockWise1x16,
                         swizzle_a=sw, swizzle_b=sw, output_dtype=torch.float32)
        if w.f is not None:
            ye = ye * w.f[e].float()[None, :]
        if weights is not None:
            ye = ye * weights[rows].float()[:, None]
        y[rows] = ye.to(out_dtype)
    return y


def fp4_matmul_for(*ws):
    """The hardware FP4 matmul for these weights, or None -- decided once, when the
    layer is built (rules.md: a start-up kernel choice, never a runtime fallback).
    Only when every weight is an NVFP4 recipe on the card (e2m1 codes, e4m3 per-16
    scales, GN=1, GK=16, CUDA-resident), the card has NVFP4 cores and the run asked
    for them (QV_QVBQ_FP4=1), and this card's grouped mode is the verified per-expert
    one (the dev GPU sm_121; the grouped-v2 path is not wired until verified end to end)."""
    if not fp4_supported() or fp4_grouped_mode() != "per_expert":
        return None
    for w in ws:
        if not (w.code_name == "e2m1" and w.scale_name == "e4m3" and w.GN == 1
                and w.GK == 16 and w.K % 2 == 0 and w.q.is_cuda):
            return None
    return fp4_matmul