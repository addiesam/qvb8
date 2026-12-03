"""Split a DFlash drafter over the TP cards by the same ratio as the target.

Each draft layer: q/k/v by KV head (its query heads follow), gate/up by 128-wide blocks of rows; o_proj and
down_proj by the matching input columns with one all-reduce each (2 per layer, 10 for the 5-layer 27B drafter).
Replicated: fc + hidden_norm (they make the context feature every layer reads), norms, the dynamic causal convs
(they act on the full hidden vector), the candidate selector. The context K/V buffers keep only this card's KV
heads. The hidden vector after each all-reduce is the same on every card, so every card drafts the same block.

parallel/share.py cuts the linears (qvb8, qvb8r or dense).
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import torch

from qv_band.parallel.group import TPGroup, split_weighted
from qv_band.parallel.share import column, row


def _device(w):
    return w.device if isinstance(w, torch.Tensor) else w.min_s.device


def _col(w, rows, tp):
    """Output rows. A dense weight stays a tensor: the drafter multiplies with it itself."""
    if isinstance(w, torch.Tensor):
        return torch.cat([w[a:b] for a, b in rows], 0).contiguous()
    return column(w, rows, tp, str(_device(w)))


def _row(w, cols, tp):
    return row(w, cols, tp, str(_device(w)))


def split_drafter(d, tp: TPGroup, weights=None, intermediate_size: int | None = None):
    """Cut drafter `d` (DFlashDrafter) in place to this card's share; returns d."""
    if tp.world == 1:
        return d
    w = tuple(weights) if weights else (1,) * tp.world
    hd, nh, nkv = d.hd, d.n_heads, d.n_kv
    g = nh // nkv
    k0, k1 = split_weighted(nkv, w, tp.rank)
    q0, q1 = k0 * g, k1 * g
    inter = intermediate_size or _out_features(d.layers[0]["mlp.gate_proj"])
    m0, m1 = split_weighted(inter, w, tp.rank, unit=128)
    for L in d.layers:
        L["self_attn.q_proj"] = _col(L["self_attn.q_proj"], [(q0 * hd, q1 * hd)], tp)
        L["self_attn.k_proj"] = _col(L["self_attn.k_proj"], [(k0 * hd, k1 * hd)], tp)
        L["self_attn.v_proj"] = _col(L["self_attn.v_proj"], [(k0 * hd, k1 * hd)], tp)
        L["self_attn.o_proj"] = _row(L["self_attn.o_proj"], (q0 * hd, q1 * hd), tp)
        L["mlp.gate_proj"] = _col(L["mlp.gate_proj"], [(m0, m1)], tp)
        L["mlp.up_proj"] = _col(L["mlp.up_proj"], [(m0, m1)], tp)
        L["mlp.down_proj"] = _row(L["mlp.down_proj"], (m0, m1), tp)
    d.n_heads, d.n_kv = q1 - q0, k1 - k0
    d._reset_state()                                   # context K/V buffers with this card's KV heads only
    qdev.empty_cache()
    return d


def _out_features(w):
    return w.out_features if hasattr(w, "out_features") else w.shape[0]
