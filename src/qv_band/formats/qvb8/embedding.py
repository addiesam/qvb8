"""nn.Embedding backed by a QVB8 per-row virtual-band pack.

An embedding lookup is `W[token_id]`, so unlike the GEMV there is no
reduction: decoding row r is just

    value[c] = min_s[r] + id[r][c] * tau_s

for that one row. That makes this far simpler than the linear kernel --
and worth having rather than streaming the tensor dense, because
embed_tokens is 248320 x 5120: 0.97 GiB packed against 2.37 GiB in bf16.
Excluding it would hand back more than the whole codec saves.

"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class QVBandEmbeddingV8(nn.Module):
    """Embedding whose rows are decoded on demand from a QVB8 pack."""

    def _apply(self, fn, recurse=True):
        # model.to(torch.bfloat16) must not round min_s / tau_s to bf16 (see apply_keeping_fp32_metadata)
        from .module import apply_keeping_fp32_metadata
        out = apply_keeping_fp32_metadata(self, fn, recurse)
        self._bind()
        return out

    def __init__(self, *, min_s, nbits, bit_off, ids, Q, P, tau_s,
                 esc_idx, esc_vals, out_dtype=torch.bfloat16):
        super().__init__()
        self.num_embeddings = int(Q)
        self.embedding_dim = int(P)
        self.register_buffer("tau_s", tau_s, persistent=False)
        self._out_dtype = out_dtype
        self.register_buffer("min_s", min_s, persistent=False)
        self.register_buffer("nbits", nbits, persistent=False)
        self.register_buffer("bit_off", bit_off, persistent=False)
        self.register_buffer("ids", ids, persistent=False)
        # Escapes are held as a dense (position -> value) map only for the
        # rows that have any; embeddings on this model have none, and the
        # lookup stays a plain gather when the map is empty.
        self.register_buffer("esc_idx", esc_idx, persistent=False)
        self.register_buffer("esc_vals", esc_vals, persistent=False)
        self._bind()

    @classmethod
    def from_packfile(cls, path: str, *, out_dtype=torch.bfloat16,
                      tau: float | None = None, device: str = "cuda",
                      blob: bytes | None = None):
        if blob is None:
            with open(path, "rb") as fh:
                blob = fh.read()
        if blob[:4] == b"QVBD":
            from qv_band.formats.qvb8.pack_container import calc_method_of, _CALC_TABLE
            if calc_method_of(blob) == _CALC_TABLE:
                raise NotImplementedError(
                    "qvb8 embedding pack is a table (calc_method=1) pack -- only "
                    "the formula has an embedding reader; stream this tensor "
                    "dense instead.")
            from qv_band.formats.qvb8.pack_container import unpack_formula
            from qv_band.formats.qvb8.escape_split import fp16_list_for
            d = unpack_formula(blob, skip_bit_decode=True, fp16_list=fp16_list_for(path), where=str(path),
                               view=not isinstance(blob, (bytes, bytearray)))      # a mapped file stays mapped
            min_s, tau_s, nb, bit_off, buf = (
                d["min_s"], d["tau_s"], d["nbits"], d["bit_off"], d["buf"])
            Q, P = d["Q"], d["P"]
            # The output dtype is fixed here, so one table is kept: the bf16 table for bf16 output, else the fp16 one
            # (formats/qvb8/escape_split.py).
            # bf16 output: the bf16 table. fp16 output: the fp16 table, from escape_tables.json (none -> error).
            # fp32 output: the full list (exact values; no rounding of the weight).
            if out_dtype == torch.float16:
                if d["esc_idx_fp16"] is None:
                    from qv_band.formats.qvb8.escape_split import fp16_missing_error
                    raise fp16_missing_error(str(path))
                esc_idx, esc_vals = d["esc_idx_fp16"], d["esc_vals_fp16"]
            else:
                esc_idx, esc_vals = d["esc_idx"], d["esc_vals"]
        else:
            from qv_band.formats.qvb8.decode import unpack_tensor
            (min_s, tau_s, nb, bit_off, buf, Q, P, _tau,
             esc_idx, esc_vals) = unpack_tensor(blob)
        dev = torch.device(device)
        return cls(
            min_s=torch.from_numpy(min_s).to(dev),
            nbits=torch.from_numpy(nb.astype(np.uint8)).to(dev),
            bit_off=torch.from_numpy(bit_off.astype(np.int64)).to(dev),
            ids=torch.from_numpy(buf).to(dev),
            Q=Q, P=P, tau_s=torch.from_numpy(tau_s).to(dev),
            esc_idx=torch.from_numpy(esc_idx.astype(np.int64)).to(dev),
            esc_vals=torch.from_numpy(esc_vals.astype(np.float32)).to(dev),
            out_dtype=out_dtype)

    def _decode_rows(self, rows: torch.Tensor) -> torch.Tensor:
        return self._rows(self, rows)

    def _bind(self):
        """The row decode of the hardware the table is on (built, moved): backends.open(device).bind_embedding."""
        from qv_band.backends import open as open_backend
        if self._buffers.get("ids") is not None:
            dev = self.__dict__.get("_run_on") or self.ids.device
            self.__dict__["_rows"] = open_backend(dev).bind_embedding(self)
        if "_esc_max" not in self.__dict__:          # once, when the table is built
            n = self.esc_idx.numel()
            if n:
                o = torch.argsort(self.esc_idx, stable=True)
                self.esc_idx, self.esc_vals = self.esc_idx.index_select(0, o), self.esc_vals.index_select(0, o)
                n = int(torch.bincount(self.esc_idx // self.embedding_dim).max())
            self.__dict__["_esc_max"] = n
            self.__dict__["_put"] = type(self)._escapes_put if n else type(self)._escapes_none

    def _rows_torch(self, rows: torch.Tensor) -> torch.Tensor:
        """Decode the given row indices to (n, P) fp32, on device.

        Rows may have DIFFERENT widths, so the bit positions are built per
        row from its own nbits and bit_off rather than from a global
        stride. A field spans at most 3 bytes, so 4 byte-gathers and one
        shift/mask lift it whatever its width -- the same trick the CUDA
        kernel uses, expressed in torch so this needs no second kernel.
        """
        dev = self.ids.device
        n = rows.numel()
        P = self.embedding_dim
        rows = rows.to(torch.int64)
        at = lambda t: t.index_select(0, rows).view(n, 1)   # not t[rows]: indexing crashes torch on an Intel iGPU
        nb = at(self.nbits).to(torch.int64)                  # (n, 1)
        base = at(self.bit_off)              # (n, 1)
        cols = torch.arange(P, device=dev, dtype=torch.int64).view(1, P)
        bit = base + cols * nb                            # (n, P)
        byi = bit >> 3
        sh = bit & 7
        acc = self.ids.take(byi).to(torch.int64)
        for k in range(1, 4):
            acc |= self.ids.take(byi + k).to(torch.int64) << (8 * k)
        ids = (acc >> sh) & ((torch.ones_like(nb) << nb) - 1)
        # tau_s is per row, like min_s: index it by the SAME rows and
        # broadcast over columns. Treating it as a scalar here left the
        # whole (Q,) array in the expression and blew up on the first
        # embedding lookup.
        return at(self.min_s) + ids.to(torch.float32) * at(self.tau_s)

    def _escapes_none(self, out, rows):
        return out

    def _escapes_put(self, out, rows):
        """Write the exact values of the escaped weights of `rows` into out (n, P). A fixed number of slots per row
        (the most escapes any row has, counted when the table was built): no host read, no data-dependent size. An
        unused slot writes to a spare last column."""
        n, P = out.shape
        start = rows * P
        first = torch.searchsorted(self.esc_idx, start).view(n, 1)
        end = torch.searchsorted(self.esc_idx, start + P).view(n, 1)
        slot = first + torch.arange(self._esc_max, device=out.device)
        used = slot < end
        slot = slot.clamp(max=self.esc_idx.numel() - 1)
        col = torch.where(used, self.esc_idx.take(slot) - start.view(n, 1), P)
        wide = torch.nn.functional.pad(out, (0, 1))
        # esc_vals may have been cast with the model (.to(bf16)); scatter needs one dtype
        return wide.scatter_(1, col, self.esc_vals.take(slot).to(out.dtype))[:, :P]

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        dev_in = input.device                 # table may live in host RAM
        flat = input.reshape(-1).to(self.ids.device, torch.int64)
        out = self._put(self, self._rows(self, flat), flat)
        return out.to(self._out_dtype).reshape(*input.shape, self.embedding_dim).to(dev_in)

    @property
    def weight(self):
        """Dense (Q, P) view, for callers that need the whole table."""
        rows = torch.arange(self.num_embeddings, device=self.ids.device)
        out = self._decode_rows(rows)
        out.view(-1).index_copy_(0, self.esc_idx, self.esc_vals.to(out.dtype))
        return out.to(self._out_dtype)
