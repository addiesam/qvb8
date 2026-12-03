"""The extra data of the mma kernel. It is built once, when a linear is bound, and registered as buffers of the weight's
module, so it moves with the weight (also when the weight only visits the card). A forward always has it.

  _mma_perm, _mma_tile           the rows sorted by bit width, and the width of each tile of 16 rows (0 = mixed): a
                                 tile with one width of 4..8 bits takes the fast path, any other width still works
  _mma_starts, _mma_starts_bf16  for each escape table: where each escaped row starts in the sorted list, then the
                                 count. The escapes are corrected after the main pass, one warp per row
  _mma_general                   1 if a tile is outside the lean kernel's 4..12 bits (a plain int, not data on the card)

About 4.25 bytes per row, plus 8 bytes per escaped row.
"""
from __future__ import annotations

import numpy as np
import torch

NAMES = ("_mma_perm", "_mma_tile", "_mma_starts", "_mma_starts_bf16")


def aligned(mod) -> bool:
    """The kernels read the ids as 4-byte words. Host memory may be unaligned, but that says nothing about the copy on
    the card, which is a new allocation: only a weight that is already there is checked."""
    return mod.ids.device.type != "cuda" or mod.ids.data_ptr() % 4 == 0


def mma_fits(mod) -> bool:
    """The mma kernel reads this weight exactly: P a multiple of 128, 1..14 bits per row (14 = the widest the format
    certifies), aligned ids."""
    if mod.in_features % 128 or not mod.nbits.numel() or not aligned(mod):
        return False
    if "_mma_bits" not in mod.__dict__:                        # the widths never change
        nb = mod.nbits.cpu()
        mod.__dict__["_mma_bits"] = (int(nb.min()), int(nb.max()))
    lo, hi = mod.__dict__["_mma_bits"]
    return 1 <= lo and hi <= 14


def sorted_tiles(nbits: torch.Tensor):
    """(row order, width of each 16-row tile) for per-row bit widths, on their device."""
    nb = nbits.cpu().numpy()
    perm = np.argsort(nb, kind="stable").astype(np.int32)
    tiles = (nb.size + 15) // 16
    t = np.full(tiles * 16, -1, np.int16)
    t[:nb.size] = nb[perm]
    t = t.reshape(tiles, 16)
    tile = np.where((t == t[:, :1]).all(1), t[:, 0], 0).astype(np.int32)
    return torch.from_numpy(perm).to(nbits.device), torch.from_numpy(tile).to(nbits.device)


def _starts(esc_idx: torch.Tensor, P: int) -> torch.Tensor:
    n = esc_idx.numel()
    if not n:
        return torch.empty(0, dtype=torch.int64)
    rows = esc_idx.numpy() // P
    first = np.flatnonzero(np.concatenate(([True], rows[1:] != rows[:-1])))
    return torch.from_numpy(np.concatenate((first, [n])).astype(np.int64))


def attach(mod) -> None:
    """Build the data on the host and put it beside the ids. Nothing to do when the module has it already."""
    if "_mma_perm" in mod._buffers:
        return
    perm, tile = sorted_tiles(mod.nbits.cpu())
    mod.__dict__["_mma_general"] = int(((tile.numpy() < 4) | (tile.numpy() > 12)).any())
    starts = _starts(mod.esc_idx.cpu(), mod.in_features)
    same = mod.esc_idx_bf16 is mod.esc_idx
    data = (perm, tile, starts, starts if same else _starts(mod.esc_idx_bf16.cpu(), mod.in_features))
    put = {id(t): t.to(mod.ids.device) for t in data}          # one table: one tensor, as with the escapes
    for name, t in zip(NAMES, data):
        mod.register_buffer(name, put[id(t)], persistent=False)
