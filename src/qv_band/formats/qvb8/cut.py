"""Cut a QVB8 linear: some of its output rows, or a range of its input columns. Both are exact, and no id is decoded:

  * a row carries its own min_s, tau_s, bit width and bit offset, so a set of rows is a slice of the per-row vectors
    plus their bits;
  * the ids of a row all have its width, so a column range is one bit range of every row.

The result is an ordinary QVBandLinearV8, so every kernel runs on it unchanged."""
from __future__ import annotations

import numpy as np
import torch

from qv_band.formats.qvb8.module import QVBandLinearV8


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def _fields(lin: QVBandLinearV8) -> dict:
    """The pack fields of a loaded linear, on the CPU, as numpy."""
    same = lin.esc_idx_bf16 is lin.esc_idx
    return dict(
        Q=lin.out_features, P=lin.in_features,
        min_s=_np(lin.min_s), tau_s=_np(lin.tau_s), nbits=_np(lin.nbits).astype(np.uint8),
        bit_off=_np(lin.bit_off).astype(np.int64), buf=_np(lin.ids),
        esc=(_np(lin.esc_idx), _np(lin.esc_vals)),
        esc_bf16=None if same else (_np(lin.esc_idx_bf16), _np(lin.esc_vals_bf16)),
        bias=None if lin.bias is None else lin.bias.detach().cpu(),
    )


def _build(f: dict, *, Q: int, P: int, min_s, tau_s, nbits, bit_off, buf, esc, esc_bf16,
           bias, src: QVBandLinearV8, device) -> QVBandLinearV8:
    dev = torch.device(device)
    m = QVBandLinearV8(
        min_s=torch.from_numpy(np.ascontiguousarray(min_s, np.float32)).to(dev),
        nbits=torch.from_numpy(np.ascontiguousarray(nbits, np.uint8)).to(dev),
        bit_off=torch.from_numpy(np.ascontiguousarray(bit_off, np.int64)).to(dev),
        ids=torch.from_numpy(np.ascontiguousarray(buf, np.uint8)).to(dev),
        Q=Q, P=P,
        tau_s=torch.from_numpy(np.ascontiguousarray(tau_s, np.float32)).to(dev),
        esc_idx=torch.from_numpy(np.ascontiguousarray(esc[0], np.int64)).to(dev),
        esc_vals=torch.from_numpy(np.ascontiguousarray(esc[1], np.float32)).to(dev),
        bias=None if bias is None else bias.to(dev),
        esc_idx_bf16=None if esc_bf16 is None else torch.from_numpy(np.ascontiguousarray(esc_bf16[0], np.int64)).to(dev),
        esc_vals_bf16=None if esc_bf16 is None else torch.from_numpy(np.ascontiguousarray(esc_bf16[1], np.float32)).to(dev),
    )
    m.bf16_certified = src.bf16_certified
    m.fp16_table_missing = src.fp16_table_missing
    m.run_dtype = src.run_dtype
    m._where = getattr(src, "_where", "QVBandLinearV8")
    return m


def row_ranges(rows) -> list[tuple[int, int]]:
    """rows as a list of [a, b) ranges: an int pair, a list of pairs, or an index array."""
    if isinstance(rows, tuple) and len(rows) == 2 and all(isinstance(v, (int, np.integer)) for v in rows):
        return [(int(rows[0]), int(rows[1]))]
    if isinstance(rows, list) and rows and isinstance(rows[0], tuple):
        return [(int(a), int(b)) for a, b in rows]
    idx = np.asarray(rows, np.int64)
    if idx.size == 0:
        return []
    brk = np.nonzero(np.diff(idx) != 1)[0]
    starts = np.r_[idx[0], idx[brk + 1]]
    ends = np.r_[idx[brk] + 1, idx[-1] + 1]
    return list(zip(starts.tolist(), ends.tolist()))


def _esc_rows(esc, ranges, P):
    """Escapes of the selected rows, renumbered to the new row order."""
    idx, vals = esc
    out_i, out_v, base = [], [], 0
    for a, b in ranges:
        keep = (idx >= a * P) & (idx < b * P)
        out_i.append(idx[keep] - a * P + base * P)
        out_v.append(vals[keep])
        base += b - a
    if not out_i:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    return np.concatenate(out_i), np.concatenate(out_v)


def _copy_spans(buf: np.ndarray, start_bits: np.ndarray, n_bits: np.ndarray):
    """Copy one bit span per row as whole bytes, back to back (no decoding). The new bit
    offset keeps each span's position inside its first byte: the kernels read ids from
    any bit offset, so nothing is shifted. Returns (new buffer, new bit offsets)."""
    start_bits = start_bits.astype(np.int64)
    lo = start_bits >> 3
    hi = (start_bits + n_bits.astype(np.int64) + 7) >> 3
    lens = hi - lo
    base = np.zeros(lens.size, np.int64)
    np.cumsum(lens[:-1], out=base[1:])
    total = int(lens.sum())
    src = np.repeat(lo - base, lens) + np.arange(total, dtype=np.int64)
    out = np.zeros(total + 8, np.uint8)                  # +8: kernels may read a word past the end
    out[:total] = buf[src]
    return out, (base << 3) + (start_bits & 7)


def slice_rows(lin: QVBandLinearV8, rows, device=None) -> QVBandLinearV8:
    """A linear holding only output rows `rows` (a range (a, b), a list of ranges, or an
    index array), with ONLY those rows' bits: the memory really is split.

    Each kept row's bits are copied as whole bytes; its bit offset keeps the sub-byte phase.
    Several ranges (a fused projection's interleaved share, e.g. q|k|v) work the same way."""
    f = _fields(lin)
    P = f["P"]
    ranges = row_ranges(rows)
    sel = np.concatenate([np.arange(a, b) for a, b in ranges]) if ranges else np.zeros(0, np.int64)
    nb = f["nbits"][sel]
    buf, bit_off = _copy_spans(f["buf"], f["bit_off"][sel], nb.astype(np.int64) * P)
    bias = None if f["bias"] is None else f["bias"][torch.from_numpy(sel)]
    return _build(f, Q=int(sel.size), P=P, min_s=f["min_s"][sel], tau_s=f["tau_s"][sel], nbits=nb,
                  bit_off=bit_off, buf=buf, esc=_esc_rows(f["esc"], ranges, P),
                  esc_bf16=None if f["esc_bf16"] is None else _esc_rows(f["esc_bf16"], ranges, P),
                  bias=bias, src=lin, device=device or lin.ids.device)


def _esc_cols(esc, c0, c1, P):
    idx, vals = esc
    r, c = idx // P, idx % P
    keep = (c >= c0) & (c < c1)
    return r[keep] * (c1 - c0) + (c[keep] - c0), vals[keep]


def slice_cols(lin: QVBandLinearV8, c0: int, c1: int, device=None) -> QVBandLinearV8:
    """A linear holding input columns [c0, c1) of every row (no bias: the caller adds it
    once, after the all-reduce). Each row's ids are fixed-width, so the columns are one
    bit range per row, copied as whole bytes (no decoding, no re-packing)."""
    f = _fields(lin)
    Q, P = f["Q"], f["P"]
    if not (0 <= c0 < c1 <= P):
        raise ValueError(f"column slice [{c0}, {c1}) out of range for P={P}")
    Pl = c1 - c0
    nb = f["nbits"].astype(np.int64)
    buf, bit_off = _copy_spans(f["buf"], f["bit_off"] + c0 * nb, Pl * nb)
    return _build(f, Q=Q, P=Pl, min_s=f["min_s"], tau_s=f["tau_s"], nbits=f["nbits"],
                  bit_off=bit_off, buf=buf, esc=_esc_cols(f["esc"], c0, c1, P),
                  esc_bf16=None if f["esc_bf16"] is None else _esc_cols(f["esc_bf16"], c0, c1, P),
                  bias=None, src=lin, device=device or lin.ids.device)
