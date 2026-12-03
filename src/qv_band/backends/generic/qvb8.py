"""qvb8 linear in plain torch: runs on ANY torch device, weight kept packed.

    W[q, c] = restore(fma(id[q, c], tau_s[q], min_s[q]))     id: nbits[q] bits, LSB first, at bit bit_off[q] + c*nbits[q]
    escapes (flat q*P + c, exact fp32 value) replace the band value, rounded once to the restore dtype

restore = fp16 (the certified restore of every pack), or bf16 with the bf16 escape table when the pack is certified
for bf16 (`bf16_certified`) and the activation is bf16 -- the same rule as the CUDA module.

Memory: the pack stays as it is. Rows are processed in blocks of about QV_GENERIC_BLOCK elements (default 4 M); each
block's ids are unpacked into a scratch buffer, restored, multiplied into its slice of Y and freed. Peak extra memory
is about 40 bytes per block element (index arithmetic) -- ~160 MB at the default, independent of the model size.

fma: the band value is computed in fp64 where the device has it (cpu / cuda / xpu): id (<= 2^16) times an fp32 tau is
exact in fp64 and the sum with an fp32 min is exact or within 2^-53 relative, so rounding to fp32 matches the kernels'
single-rounded fmaf except in astronomically rare double-rounding ties. Devices without fp64 (npu, mps) use fp32
mul+add (two roundings; the difference stays far inside tau and is covered by the conformance test's report).
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F



BLOCK = int(os.environ.get("QV_GENERIC_BLOCK", str(4 << 20)))
_FP64 = ("cpu", "cuda", "xpu")


def _restore_dtype(mod, x_dtype):
    if x_dtype == torch.bfloat16 and getattr(mod, "bf16_certified", False):
        return torch.bfloat16, mod.esc_idx_bf16, mod.esc_vals_bf16
    if getattr(mod, "fp16_table_missing", False):
        raise RuntimeError(f"{getattr(mod, '_where', 'qvb8 linear')}: fp16+bf16 pack loaded without escape_tables.json "
                           f"-- only a bf16 run is certified")
    return torch.float16, mod.esc_idx, mod.esc_vals


def unpack_rows(ids_u8: torch.Tensor, nbits: torch.Tensor, bit_off: torch.Tensor, r0: int, r1: int, P: int):
    """Integer ids (r1-r0, P) int32 of rows r0..r1, read from the packed byte stream (fields up to 25 bits)."""
    nb = nbits[r0:r1].to(torch.int64).unsqueeze(1)                          # (R, 1)
    col = torch.arange(P, device=ids_u8.device, dtype=torch.int64).unsqueeze(0)
    pos = bit_off[r0:r1].unsqueeze(1) + col * nb                            # first bit of each field
    byte = pos >> 3
    last = ids_u8.numel() - 1
    word = torch.zeros_like(pos)
    for k in range(4):                                                      # 4 little-endian bytes cover shift + 25 bits
        word |= ids_u8.take((byte + k).clamp_(max=last)).to(torch.int64) << (8 * k)
    return ((word >> (pos & 7)) & ((1 << nb) - 1)).to(torch.int32)


def restore_rows(mod, r0: int, r1: int, dtype, esc_idx, esc_vals) -> torch.Tensor:
    """Restored weight rows r0..r1 in `dtype`, escapes applied."""
    P = mod.in_features
    idx = unpack_rows(mod.ids, mod.nbits, mod.bit_off, r0, r1, P)
    if mod.ids.device.type in _FP64:
        w = (idx.to(torch.float64) * mod.tau_s[r0:r1, None].to(torch.float64)
             + mod.min_s[r0:r1, None].to(torch.float64)).to(torch.float32)
    else:
        w = torch.addcmul(mod.min_s[r0:r1, None], idx.to(torch.float32), mod.tau_s[r0:r1, None])
    del idx
    W = w.to(dtype)
    del w
    if esc_idx is not None and esc_idx.numel():
        lo, hi = r0 * P, r1 * P
        a = int(torch.searchsorted(esc_idx, torch.tensor(lo, device=esc_idx.device)))
        b = int(torch.searchsorted(esc_idx, torch.tensor(hi, device=esc_idx.device)))
        if b > a:
            W.view(-1).index_copy_(0, esc_idx[a:b] - lo, esc_vals[a:b].to(dtype))
    return W


def restore_all(mod, dtype=torch.float16) -> torch.Tensor:
    """The whole dense weight (Q, P) -- for verification, conversion and the CPU's restore-once linear. bf16 and fp32: the
    full escape list (exact values; bf16's table); fp16: the fp16 table."""
    esc = (mod.esc_idx_bf16, mod.esc_vals_bf16) if dtype in (torch.bfloat16, torch.float32) else (mod.esc_idx, mod.esc_vals)
    return torch.cat([restore_rows(mod, r0, min(r0 + 4096, mod.out_features), dtype, *esc)
                      for r0 in range(0, mod.out_features, 4096)])



def qvb8_linear_generic(mod, x: torch.Tensor) -> torch.Tensor:
    shape, out_dtype = x.shape, x.dtype
    dev = mod.ids.device
    x2 = x.reshape(-1, shape[-1]).to(dev)
    rdt, ei, ev = _restore_dtype(mod, x2.dtype)
    # compute dtype: the activation's own half type when it matches the restore (no copy of X); fp32 otherwise and on
    # CPU (fp16 matmul there is slow, and restore -> fp32 is exact)
    cdt = rdt if (x2.dtype == rdt and dev.type != "cpu") else torch.float32
    xc = x2.to(cdt)
    Q, P = mod.out_features, mod.in_features
    y = torch.empty((x2.shape[0], Q), dtype=cdt, device=dev)
    rows = max(1, BLOCK // max(1, P))
    for r0 in range(0, Q, rows):
        r1 = min(Q, r0 + rows)
        W = restore_rows(mod, r0, r1, rdt, ei, ev)
        y[:, r0:r1] = F.linear(xc, W.to(cdt))
        del W
    if mod.bias is not None:
        y += mod.bias.to(cdt)
    return y.to(out_dtype).reshape(*shape[:-1], Q)
