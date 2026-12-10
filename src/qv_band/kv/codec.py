"""qvb8 KV-cache codec (production): per-channel affine, certified.

Per-channel affine KV codec: fixed bits per element, one (min_s, tau_s) per
channel (head_dim column) of a (seq, head_dim) segment.

    id    = round((x - min_c) / step_c),   step_c = (max_c - min_c) / (2**B - 1)
    recon = min_c + id * step_c            (== min_s[c] + id * tau_s[c])

WHY. The fixed-tau codec (kv_band.py) spends bits on the SPAN of the whole
tensor, and a K/V tensor's span is set by a few outlier channels that are large
at every token. Taking min/max per CHANNEL removes that between-channel range, so
the same bit width resolves each channel at its own scale. Measured on the 27B
(16k ctx, attention-output relative error vs fp16; scratchpad kv_eq9.py):

    bits   per-token absmax (int8-style)   per-channel min/max
      4            0.0999                       0.0165
      5            0.0461                       0.0082
      6            0.0224                       0.0040
      8            0.0055                       0.0010

and the production fixed-tau codec was 0.0965 at ~5.2 bits (tau 0.25) and 0.205
at ~4.3 bits (tau 0.5). min/max cover every value, so there is NO escape channel.

Same decode form as the weight format (`min_s + id * tau_s`, one FMA); the
certified per-element error bound is tau_s[c] / 2 (+ fp32 rounding).

Interface matches what BandedKVLayer needs from a banded tensor (see BandedKV).

This REPLACED the old fixed-tau codec (the old kv_band.py, archived under
backup/kv_channel_20261002/removed/): one min per segment/head, bits set by the whole
span, an escape channel for out-of-range values. Defaults: tau 0.1, 6-bit floor.
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import math
import os
from dataclasses import dataclass, field

import torch

_STEP_FLOOR = 1e-12

KV_DEFAULT_TAU = 0.2
# Bit-width FLOOR; heads rise above it when the certificate needs more bits.
KV_BITS_FLOOR = 6


def _pack_dev(ids: torch.Tensor, bits: int) -> torch.Tensor:
    """LSB-first bit-contiguous pack of flat int ids (< 2**bits) -> uint8 (same
    layout as kv_band._pack_bits). Fields never overlap, so index_add == OR."""
    # host copies (--kv-host) are unpacked / packed with torch: where the data is, not which hardware this is
    return (qdev.HW.kv_pack if ids.device.type == qdev.KIND else pack_torch)(ids, bits)


def pack_torch(ids: torch.Tensor, bits: int) -> torch.Tensor:
    n = ids.numel()
    pos = torch.arange(n, device=ids.device, dtype=torch.int64) * bits
    byi, sh = pos >> 3, pos & 7
    v = ids.to(torch.int64) << sh
    nbytes = (n * bits + 7) // 8
    out = torch.zeros(nbytes + 4, device=ids.device, dtype=torch.int64)
    for j in range((bits + 7) // 8 + 1):
        out.index_add_(0, byi + j, (v >> (8 * j)) & 255)
    return out[:nbytes].to(torch.uint8)


def _unpack_dev(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    return (qdev.HW.kv_unpack if packed.device.type == qdev.KIND else unpack_torch)(packed, bits, n)


def unpack_torch(packed: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    pad = torch.cat([packed, packed.new_zeros(4)])
    pos = torch.arange(n, device=packed.device, dtype=torch.int64) * bits
    byi, sh = pos >> 3, pos & 7
    acc = pad.take(byi).to(torch.int64)          # take, not pad[byi]: indexing crashes torch on an Intel iGPU
    for j in range(1, (bits + 7) // 8 + 1):
        acc |= pad.take(byi + j).to(torch.int64) << (8 * j)
    return (acc >> sh) & ((1 << bits) - 1)


class _Dir:
    """Shim so code that reads `bk.direction.<x>` (unband_kv_4d, metrics) works."""
    def __init__(self, owner):
        self._o = owner
    shape = property(lambda s: s._o.orig_shape)
    outlier_count = property(lambda s: 0)
    outlier_ratio = property(lambda s: 0.0)
    n_bits = property(lambda s: s._o.bits)

    def decode_all_torch(self, device, dtype=torch.float32):
        return self._o.decode_all_torch(device, dtype)


@dataclass(eq=False)
class BandedKV:
    packed: torch.Tensor            # uint8, bits*seq*head_dim bits, row-major
    min_s: torch.Tensor             # (head_dim,) fp32
    tau_s: torch.Tensor             # (head_dim,) fp32 step per channel
    bits: int
    orig_shape: tuple               # (seq, head_dim)
    orig_dtype: torch.dtype
    tau: float                      # nominal request (unused by the codec; API parity)
    direction: _Dir = field(init=False)

    def __post_init__(self):
        self.direction = _Dir(self)

    def nbytes(self) -> int:
        return int(self.packed.numel() + 4 * (self.min_s.numel() + self.tau_s.numel()))

    outlier_count = property(lambda s: 0)
    outlier_ratio = property(lambda s: 0.0)

    @property
    def max_error(self) -> float:
        return float(self.tau_s.max()) * 0.5

    def decode_all_torch(self, device, dtype=torch.float32) -> torch.Tensor:
        seq, hd = self.orig_shape
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:          # "cuda" = the current card (pipeline: the layer's)
            dev = torch.device("cuda", qdev.current_device())
        # a segment in host RAM (--kv-host) is read through a temporary device copy: it STAYS on the host
        packed, min_s, tau_s = self.packed, self.min_s, self.tau_s
        if packed.device != dev:
            packed = packed.to(dev, non_blocking=packed.is_pinned())
            min_s, tau_s = min_s.to(dev), tau_s.to(dev)
        if dev.type == "cuda" and 1 <= self.bits <= 16:
            return qdev.HW.kv_dequant(packed, self.bits, seq * hd, min_s, tau_s, hd, dtype).reshape(seq, hd)
        ids = _unpack_dev(packed, self.bits, seq * hd).reshape(seq, hd)
        return (min_s + ids.to(torch.float32) * tau_s).to(dtype)

    def truncate(self, n_rows: int) -> "BandedKV":
        """First `n_rows` tokens as a new segment, with NO re-quantisation.

        ids are stored row-major and bit-contiguous, so the first n_rows*head_dim
        ids are a byte prefix of `packed`. min_s/tau_s are shared, so every kept
        element decodes to exactly the value it did before and the certificate
        (|err| <= tau against the ORIGINAL values) still holds. Re-banding the
        decoded rows instead would quantise a quantised value: error up to ~2*tau.
        """
        seq, hd = self.orig_shape
        if not 0 < n_rows <= seq:
            raise ValueError(f"truncate({n_rows}) outside 1..{seq}")
        if n_rows == seq:
            return self
        nbytes = (n_rows * hd * self.bits + 7) // 8
        return BandedKV(
            packed=self.packed[:nbytes].clone(), min_s=self.min_s, tau_s=self.tau_s,
            bits=self.bits, orig_shape=(n_rows, hd), orig_dtype=self.orig_dtype,
            tau=self.tau)

    def take_rows(self, rows: torch.Tensor) -> "BandedKV":
        """Keep only the given token rows (ascending indices), WITHOUT re-quantising:
        the ids are unpacked, row-selected and repacked at the same bit width with
        the same per-channel min_s/tau_s, so every kept element decodes to exactly
        the value it did before and the certificate against the originals holds."""
        seq, hd = self.orig_shape
        rows = rows.to(torch.int64)
        if rows.numel() == 0 or int(rows.min()) < 0 or int(rows.max()) >= seq:
            raise ValueError(f"take_rows indices must lie in 0..{seq - 1} and be non-empty")
        if rows.numel() == seq and bool((rows == torch.arange(seq, device=rows.device)).all()):
            return self
        dev = self.packed.device
        ids = _unpack_dev(self.packed, self.bits, seq * hd).reshape(seq, hd)
        kept = ids[rows.to(dev)]
        return BandedKV(
            packed=_pack_dev(kept.reshape(-1), self.bits), min_s=self.min_s,
            tau_s=self.tau_s, bits=self.bits, orig_shape=(int(rows.numel()), hd),
            orig_dtype=self.orig_dtype, tau=self.tau)

    def decode_all(self) -> torch.Tensor:
        return self.decode_all_torch("cpu", torch.float32)

    def decode_row(self, row_idx: int) -> torch.Tensor:
        return self.decode_all()[row_idx]

    def fallback_tensor(self):
        return self.decode_all().numpy()


MAX_BITS = 16


class KVCertificateError(ValueError):
    """tau is below what this codec + storage dtype can certify for a tensor."""


def band_kv_heads(t: torch.Tensor, orig_dtype: torch.dtype, bits: int,
                       tau: float = 0.0, certify: bool = True) -> list:
    """(heads, seq, head_dim) tensor -> one BandedKV per head. Works on
    whatever device `t` is on; no host copy of the tensor.

    CERTIFIED (certify=True and tau > 0): every element satisfies
    |orig_dtype(recon) - x| <= tau, the same contract as the fixed-tau codec, but
    VERIFIED on the real decode instead of derived from a margin: the encoder
    evaluates the exact fp32 expression the decoder uses (min_s + id*tau_s), casts
    it to orig_dtype, and measures the worst error. `bits` is the FLOOR: each head
    is raised (up to 16) until that measured error is <= tau. Because x is itself
    an orig_dtype value, a fine enough grid reproduces it exactly, so huge
    magnitudes (where one bf16 ulp > 2*tau) simply reach error 0 at more bits
    rather than being refused. Per-channel ranges never exceed the tensor span, so
    this needs no more bits than the fixed-tau codec. No escapes.
    Raises KVCertificateError if even 16 bits cannot meet tau.
    certify=False (or tau<=0) = fixed `bits`, bound is only step/2 per channel.
    """
    h, s, d = t.shape
    x = t.detach().to(torch.float32)
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    mn = x.amin(1, keepdim=True)                       # (h,1,d)
    mx = x.amax(1, keepdim=True)
    rng = (mx - mn)
    do_cert = certify and tau > 0
    if do_cert:
        worst = rng.amax((1, 2)).cpu().tolist()        # per head, one sync
        # starting guess: smallest B whose step/2 <= tau; verified below
        need = [max(bits, math.ceil(math.log2(w / (2.0 * tau) + 1.0))) if w > 0 else bits
                for w in worst]
    else:
        need = [bits] * h
    # Verify ALL heads at once (one GPU->CPU sync per round, not per head per
    # bit): per-head bit widths live in a (h,1,1) tensor; heads that fail their
    # measured error get +1 bit and the round repeats. Usually 1-2 rounds.
    bvec = [min(max(v, bits), MAX_BITS) for v in need]
    while True:
        from qv_band.common.xfer import h2d_small
        Lt = h2d_small(torch.tensor([float((1 << b) - 1) for b in bvec]), x.device).view(h, 1, 1)
        step = (rng / Lt).clamp_min(_STEP_FLOOR)
        ids = torch.round((x - mn) / step).clamp_(min=0)
        ids = torch.minimum(ids, Lt)
        if not do_cert:
            break
        recon = (mn + ids * step).to(orig_dtype).to(torch.float32)   # decoder's math
        errs = (recon - x).abs().amax((1, 2)).cpu().tolist()          # one sync per round
        bad = [i for i in range(h) if errs[i] > tau]
        if not bad:
            break
        if any(bvec[i] >= MAX_BITS for i in bad):
            i = next(i for i in bad if bvec[i] >= MAX_BITS)
            raise KVCertificateError(
                f"head {i}: {MAX_BITS}-bit per-channel error {errs[i]:.4g} > tau={tau:g}")
        for i in bad:
            bvec[i] += 1
    out = []
    for i in range(h):
        out.append(BandedKV(
            packed=_pack_dev(ids[i].to(torch.int64).reshape(-1), bvec[i]),
            min_s=mn[i, 0].contiguous(), tau_s=step[i, 0].contiguous(), bits=bvec[i],
            orig_shape=(s, d), orig_dtype=orig_dtype, tau=tau))
    return out


def unband_kv_4d(banded: list, batch: int, heads: int,
                 device: torch.device | str = "cpu") -> torch.Tensor:
    """Rebuild the (batch, heads, seq, head_dim) tensor from one BandedKV per head."""
    if not banded:
        return torch.empty(batch, heads, 0, 0, device=device)
    seq, dim = banded[0].orig_shape
    dev = torch.device(device)
    dt = banded[0].orig_dtype
    mats = [bk.decode_all_torch(dev, dt) for bk in banded]       # fp32 -> dt happens once, in the decode
    return torch.stack(mats, dim=0).reshape(batch, heads, seq, dim)


# ---------------------------------------------------------------------------------------------------------------
# The static qvb8 KV store (engine/static_decode.StaticQKV, kv/block_qkv.BlockQKV, kv/pages.py): blocks of B tokens,
# per (block, head) ONE bit width b, the smallest in KV_WIDTHS (>= the floor) for which every element decodes within
# tau: (min + id * step) cast to the cache dtype, the check band_kv_heads makes. Always certified: 16 bits are enough
# for any bf16 / fp16 block at tau >= its own rounding (a block 16 bits cannot certify raises KVCertificateError).
# The block's ids are ONE stream, LSB-first, element i = r * D + d at bit i * b (the layout of pack_torch); the stream
# is b * B * D / 8 bytes = b pages of B * D / 8 bytes (kv/pages.py).
# ---------------------------------------------------------------------------------------------------------------
KV_WIDTHS = tuple(range(6, 17))


def _enc_width(x, rng, mn, b):
    levels = float((1 << b) - 1)
    step = rng / levels
    ids = torch.round((x - mn.unsqueeze(-2)) / step.clamp_min(_STEP_FLOOR).unsqueeze(-2)).clamp_(0, levels)
    ids = torch.where((rng > 0).unsqueeze(-2), ids, torch.zeros_like(ids))
    return ids, step


def need_bits_lower(rng: torch.Tensor, tau: float) -> torch.Tensor:
    """The smallest width whose step / 2 <= tau for the widest channel (rng [..., D]) -> int [...]; the rounding of
    the cast can still need one more (encode_blocks checks)."""
    w = rng.amax(-1).clamp_min(0)
    return torch.ceil(torch.log2(w / (2.0 * tau) + 1.0)).to(torch.int32)


def encode_blocks(x: torch.Tensor, tau: float, floor: int, dtype: torch.dtype):
    """x [..., B, D] (any float) -> (bits uint8 [...], mn [..., D], step [..., D] fp32, ids int32 [..., B, D], 0).
    Per block: the smallest width in KV_WIDTHS (>= floor) whose decode `(mn + id * step).to(dtype)` is within tau of
    every element. tau <= 0: always 16 bits. (The last value stays for callers that counted uncertified blocks.)
    x is first rounded to `dtype` (the value the cache holds): then 16 bits always certify any tau >= 0 (the decode is
    within step / 2 of a representable x, and the cast rounds it back to x when step / 2 < half its ulp)."""
    xf = torch.nan_to_num(x.to(dtype).float(), nan=0.0, posinf=0.0, neginf=0.0)
    mn = xf.amin(-2)
    rng = xf.amax(-2) - mn
    lead = xf.shape[:-2]
    if tau <= 0:
        ids, step = _enc_width(xf, rng, mn, 16)
        return torch.full(lead, 16, dtype=torch.uint8, device=x.device), mn, step, ids.to(torch.int32), 0
    lo = need_bits_lower(rng, tau).clamp(min=max(floor, KV_WIDTHS[0]), max=KV_WIDTHS[-1])
    bits = torch.zeros(lead, dtype=torch.uint8, device=x.device)
    best_ids = torch.zeros_like(xf)
    best_step = torch.zeros_like(rng)
    done = torch.zeros(lead, dtype=torch.bool, device=x.device)
    for b in KV_WIDTHS:
        try_ = (~done) & (lo <= b)
        if not bool(try_.any()):
            if bool(done.all()):
                break
            continue
        ids, step = _enc_width(xf, rng, mn, b)
        rec = (mn.unsqueeze(-2) + ids * step.unsqueeze(-2)).to(dtype).float()
        ok = try_ & ((rec - xf).abs().amax((-2, -1)) <= tau)
        bits = torch.where(ok, torch.full_like(bits, b), bits)
        best_step = torch.where(ok.unsqueeze(-1), step, best_step)
        best_ids = torch.where(ok.view(*ok.shape, 1, 1), ids, best_ids)
        done |= ok
        if bool(done.all()):
            break
    if not bool(done.all()):
        raise KVCertificateError(f"{int((~done).sum())} KV blocks: 16 bits cannot meet tau {tau} (tau below the cache dtype's own rounding)")
    return bits, mn, best_step, best_ids.to(torch.int32), 0


def pack_block_ids(ids: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """ids int [..., B, D], bits uint8 [...] -> uint8 [..., 2 * B * D]: each block's stream (b * B * D / 8 bytes
    that count, LSB-first), zero after it."""
    lead = ids.shape[:-2]
    n = ids.shape[-2] * ids.shape[-1]
    flat = ids.reshape(-1, n).to(torch.int64)
    bf = bits.reshape(-1)
    out = torch.zeros(flat.shape[0], 2 * n, dtype=torch.uint8, device=ids.device)
    for b in torch.unique(bf).tolist():
        sel = (bf == b).nonzero().flatten()
        out[sel, : n * b // 8] = _pack_rows(flat[sel], b)
    return out.view(*lead, 2 * n)


def _pack_rows(rows: torch.Tensor, b: int) -> torch.Tensor:
    """rows int64 [R, n] (< 2**b, n * b % 8 == 0) -> uint8 [R, n * b / 8], each row LSB-first on its own."""
    R, n = rows.shape
    nbytes = n * b // 8
    pos = torch.arange(n, device=rows.device, dtype=torch.int64) * b
    byte, sh = pos >> 3, pos & 7
    out = torch.zeros(R, nbytes + 3, dtype=torch.int64, device=rows.device)
    v = rows << sh
    for j in range(3):
        out.scatter_add_(1, (byte + j).expand(R, n), (v >> (8 * j)) & 255)   # fields never overlap: add == OR
    return out[:, :nbytes].to(torch.uint8)


def unpack_block_ids(stream: torch.Tensor, bits: torch.Tensor, B: int, D: int) -> torch.Tensor:
    """stream uint8 [..., >= b * B * D / 8], bits uint8 [...] -> ids int32 [..., B, D]."""
    lead = stream.shape[:-1]
    n = B * D
    st = stream.reshape(-1, stream.shape[-1]).to(torch.int64)
    bf = bits.reshape(-1)
    out = torch.zeros(st.shape[0], n, dtype=torch.int64, device=stream.device)
    for b in torch.unique(bf).tolist():
        sel = (bf == b).nonzero().flatten()
        s = torch.nn.functional.pad(st[sel, : n * b // 8], (0, 3))
        pos = torch.arange(n, device=stream.device, dtype=torch.int64) * b
        byte, sh = pos >> 3, pos & 7
        w = s[:, byte] | (s[:, byte + 1] << 8) | (s[:, byte + 2] << 16)
        out[sel] = (w >> sh) & ((1 << b) - 1)
    return out.to(torch.int32).view(*lead, B, D)


def decode_blocks(streams: torch.Tensor, bits: torch.Tensor, mn: torch.Tensor, step: torch.Tensor, B: int, D: int, dtype):
    """streams uint8 [H, nb, >= b * B * D / 8], bits uint8 [H, nb], mn / step fp32 [H, nb, D] -> [H, nb * B, D] in
    `dtype`: min + id * step, the decoder's own expression."""
    H, nb = streams.shape[0], streams.shape[1]
    ids = unpack_block_ids(streams, bits, B, D).float()
    x = ids * step.unsqueeze(2) + mn.unsqueeze(2)
    return x.reshape(H, nb * B, D).to(dtype)
