"""Indexer-selected sparse attention (Qwen Sparse Attention, "QSA"): each query reads at most `budget` past tokens.

INDEXER. A small MQA head (n_heads query heads, one shared key head, dim Di) scores the past in BLOCKS of `ratio`
tokens: a block's key is the mean of its tokens' raw index keys, RMS-normed (1 + w) and rotated at the block's first
position. score(block) = sum_h relu(q_h . k_block) / sqrt(Di) (fp32). A query at position p sees the complete blocks
before it (nb = (p + 1) // ratio) and the unfinished tail [nb * ratio, p]; it keeps the top budget / ratio blocks
(all of them while nb <= budget / ratio, i.e. plain causal attention) plus the tail.

STATE of one request and layer (IndexState): the complete blocks' keys (normed + rotated, the only thing the scores
read) and the raw keys of the unfinished block (< ratio tokens). The attention's own K/V are kept whole (the choice
is per query, so no token can ever be dropped) by the caller.

ATTENTION. Short context (every query keeps every block): one causal attention over the K/V. Longer: the selected
tokens of every query are GATHERED ([T, Hk, budget + ratio - 1, D]) and attended with a validity mask -- cost per
query fixed by the budget, whatever the context length. The maths follows the reference (eager softmax in fp32).
Used by: models/qwen4 (the main layers and the MTP layer).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from qv_band.backends import device as qdev


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def rope_partial(x, cos, sin):
    """x [..., T, (H,) D]: rotate the first cos.shape[-1] channels. cos/sin [T, R] broadcast over the head dim
    (pass them already unsqueezed for [T, H, D])."""
    r = cos.shape[-1]
    xr, xp = x[..., :r], x[..., r:]
    return torch.cat([xr * cos + rotate_half(xr) * sin, xp], dim=-1)


def rms1(x, w1, eps):
    """RMSNorm with (1 + w) precomputed as w1 (fp32); result in x.dtype."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w1).to(x.dtype)


class IndexState:
    """Indexer state of one request and layer: block keys [nb, Di] (normed + rotated) and the raw keys of the
    unfinished block [< ratio, Di]."""
    __slots__ = ("blocks", "raw")

    def __init__(self, blocks=None, raw=None):
        self.blocks, self.raw = blocks, raw

    def clone(self):
        return IndexState(self.blocks, None if self.raw is None else self.raw.clone())   # sealed blocks: shared

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.blocks, self.raw) if t is not None)


def _free_bytes(device) -> int:
    """What the card can still give: the driver's free plus the allocator's cached-but-unused blocks."""
    free = qdev.memory(device)[0]
    if torch.device(device).type == "cuda":
        free += max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    return int(free)


def tile_budget(device, cap: int = 256 << 20) -> int:
    """Bytes one temporary tile may take: `cap`, or a quarter of what the card can still give (a card with experts and
    weights filling it gets small tiles instead of an out-of-memory)."""
    try:
        return int(max(8 << 20, min(cap, _free_bytes(device) // 4)))
    except Exception:
        return cap


def dense_fits(device, n_tokens: int, heads: int, dim: int, es: int) -> bool:
    """Can the whole context be decoded densely at once (K and V: fp32 decode + fp16 + joined + the kernel's copy, ~8 bytes
    per element) in a third of what the card has left? Else the keys are read in tiles."""
    try:
        return n_tokens * heads * dim * 16 <= _free_bytes(device) // 3
    except Exception:
        return True


def selected_attention_keytiled(kv, q, sel, scale):
    """The selected-token attention of a prompt chunk over a context of ANY length: the KEYS in tiles (kv.dense_range), each
    query attends only to its selected tokens (a mask built from `sel`), partial results merged by an online softmax.
    The store is read once per chunk, in order (a host-resident one over PCIe); memory = one tile of keys + the scores
    of the chunk against it (tile_budget). q [T, H, D]; sel [T, S] (-1 = none) -> [T, H, D]."""
    T, H, D = q.shape
    Hk = kv.H
    g = H // Hk
    L = kv.n
    B = kv.BLOCK
    per_key = T * H * 4 * 3 + 2 * Hk * D * 4 * 2 + T                      # fp32 scores / exp / mask + the decoded K, V
    tile = max(B, (tile_budget(q.device) // per_key) // B * B)
    qq = q.view(T, Hk, g, D).permute(1, 2, 0, 3).reshape(Hk, g * T, D)    # [Hk, g*T, D]
    m_i = torch.full((Hk, g * T), float("-inf"), dtype=torch.float32, device=q.device)
    l_i = torch.zeros(Hk, g * T, dtype=torch.float32, device=q.device)
    acc = torch.zeros(Hk, g * T, D, dtype=torch.float32, device=q.device)
    for a in range(0, L, tile):
        b = min(L, a + tile)
        K, V = kv.dense_range(a, b)                                       # [Hk, n, D]
        n = b - a
        rel = sel - a
        ok = (rel >= 0) & (rel < n)
        mask = torch.zeros(T, n + 1, dtype=torch.bool, device=q.device)
        mask.scatter_(1, torch.where(ok, rel, n), True)
        mask = mask[:, :n].repeat(g, 1).view(1, g * T, n)                  # rows (g, t)
        s = torch.bmm(qq, K.transpose(1, 2)).float() * scale              # [Hk, g*T, n]
        s = s.masked_fill(~mask, float("-inf"))
        m_new = torch.maximum(m_i, s.amax(-1))
        m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
        p = torch.exp(s - m_safe.unsqueeze(-1))
        alpha = torch.exp(torch.where(torch.isfinite(m_i), m_i - m_safe, torch.full_like(m_i, float("-inf"))))
        l_i = l_i * alpha + p.sum(-1)
        acc = acc * alpha.unsqueeze(-1) + torch.bmm(p.to(V.dtype), V).float()
        m_i = m_new
    o = acc / l_i.clamp_min(1e-30).unsqueeze(-1)
    return o.view(Hk, g, T, D).permute(2, 0, 1, 3).reshape(T, H, D).to(q.dtype)


class SparseIndexer:
    SCORE_BYTES = 256 << 20                                               # one tile of block scores (fp32)

    def __init__(self, n_heads, head_dim, ratio, budget, eps, q_w1, k_w1):
        self.Hi, self.Di, self.ratio, self.eps = int(n_heads), int(head_dim), int(ratio), float(eps)
        self.top = int(budget) // int(ratio)
        self.span = int(budget) + int(ratio) - 1               # tokens one query can read at most
        self.q_w1, self.k_w1 = q_w1, k_w1

    def extend(self, st: IndexState, raw, pos0, cos_of):
        """Append raw keys [T, Di] at positions pos0.. ; seal every completed block. cos_of(positions) -> (cos, sin)."""
        r = self.ratio
        allraw = raw if st.raw is None or st.raw.shape[0] == 0 else torch.cat([st.raw, raw], 0)
        first = pos0 - (0 if st.raw is None else st.raw.shape[0])          # position of allraw[0] (a block start)
        nfull = allraw.shape[0] // r
        if nfull:
            grp = allraw[: nfull * r].view(nfull, r, self.Di)
            pooled = rms1(grp.float().mean(1).to(raw.dtype), self.k_w1, self.eps)
            starts = first + torch.arange(nfull, device=raw.device) * r
            cos, sin = cos_of(starts)
            keys = rope_partial(pooled, cos, sin)
            st.blocks = keys if st.blocks is None else torch.cat([st.blocks, keys], 0)
        st.raw = allraw[nfull * r:].clone()

    def select(self, st: IndexState, q, pos):
        """q [T, Hi, Di] (normed + rotated) at positions pos [T] (long, ascending, contiguous) after extend() ->
        token indices [T, span] (long, -1 = none), or None when every query keeps every block (plain causal)."""
        r, top = self.ratio, self.top
        nb_q = (pos + 1) // r                                             # complete blocks each query sees
        nb_max = int(nb_q[-1])
        if nb_max <= top:
            return None
        kb = st.blocks[:nb_max].float()                                   # [nb, Di]
        b = torch.arange(nb_max, device=q.device)
        k = min(top, nb_max)
        # queries in tiles: the scores of a tile are [t, Hi, nb] fp32 -- a whole 4096-token chunk at a 1M-token context
        # would be ~16 GB; a tile stays near SCORE_BYTES whatever the context (each query's choice is its own)
        tile = max(1, min(q.shape[0], tile_budget(q.device, self.SCORE_BYTES) // max(1, 4 * self.Hi * nb_max * 3)))
        sels, oks = [], []
        for a in range(0, q.shape[0], tile):
            e = min(q.shape[0], a + tile)
            sc = torch.relu(torch.einsum("thd,bd->thb", q[a:e].float(), kb)).sum(1) / math.sqrt(self.Di)   # [t, nb]
            sc = sc.masked_fill(b[None, :] >= nb_q[a:e, None], float("-inf"))
            sl = sc.topk(k, dim=-1).indices                               # [t, k]; -inf picks only where nb_q < k
            sels.append(sl)
            oks.append(torch.gather(sc, 1, sl) > float("-inf"))
        sel, ok = torch.cat(sels), torch.cat(oks)
        tok = (sel.unsqueeze(-1) * r + torch.arange(r, device=q.device)).view(sel.shape[0], -1)
        tok = torch.where(ok.repeat_interleave(r, 1), tok, -1)
        tail = nb_q[:, None] * r + torch.arange(r - 1, device=q.device)[None]   # unfinished block: < r tokens
        tail = torch.where(tail <= pos[:, None], tail, -1)
        out = torch.full((q.shape[0], self.span), -1, dtype=torch.long, device=q.device)
        out[:, : tok.shape[1]] = tok
        out[:, tok.shape[1]: tok.shape[1] + r - 1] = tail
        return out


def gathered_attention(q, k, v, idx, scale, chunk=64):
    """q [T, H, D]; k, v [Hk, L, D]; idx [T, S] token indices (-1 = none) -> [T, H, D]. Each query reads only its
    own S tokens (GQA: H / Hk query heads per key head). Softmax in fp32."""
    T, H, D = q.shape
    Hk = k.shape[0]
    g = H // Hk
    out = torch.empty_like(q)
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        ii = idx[a:b]
        valid = ii >= 0
        ic = ii.clamp_min(0)
        ks = k[:, ic]                                                       # [Hk, t, S, D]
        vs = v[:, ic]
        qq = q[a:b].view(b - a, Hk, g, D).permute(1, 0, 2, 3)              # [Hk, t, g, D]
        s = torch.einsum("htgd,htsd->htgs", qq, ks).float() * scale
        s = s.masked_fill(~valid[None, :, None, :], float("-inf"))
        p = torch.softmax(s, dim=-1).to(q.dtype)
        o = torch.einsum("htgs,htsd->htgd", p, vs)                         # [Hk, t, g, D]
        out[a:b] = o.permute(1, 0, 2, 3).reshape(b - a, H, D)
    return out


def attend_selected(q, Ks, Vs, idx, scale):
    """q [T, H, D]; Ks, Vs [T, P, Hk, D] each query's own gathered keys / values (any KV store's gather); idx [T, P]
    (-1 = none) -> [T, H, D]. Softmax in fp32."""
    T, H, D = q.shape
    Hk = Ks.shape[2]
    qq = q.view(T, Hk, H // Hk, D)
    s = torch.einsum("tkgd,tpkd->tkgp", qq, Ks).float() * scale
    s = s.masked_fill((idx < 0).view(T, 1, 1, -1), float("-inf"))
    return torch.einsum("tkgp,tpkd->tkgd", torch.softmax(s, -1).to(q.dtype), Vs).reshape(T, H, D)


def masked_attention(q, k, v, idx, scale, tile=1024, mask_bytes=256 << 20):
    """The same result as gathered_attention, on tensor cores: each query's selected tokens become a boolean mask over
    the whole K / V and one attention runs per tile of queries (GQA in the kernel). Cost O(T * L) multiply-adds but
    read once per tile, where the gather re-reads <= span keys per query (memory bound: the gather took 2.1 s of a
    4096-token chunk in a measurement). q [T, H, D]; k, v [Hk, L, D]; idx [T, S] (-1 = none) -> [T, H, D]."""
    T, H, D = q.shape
    L = k.shape[1]
    out = torch.empty_like(q)
    kk, vv = k.unsqueeze(0), v.unsqueeze(0)
    tile = max(1, min(tile, tile_budget(q.device, mask_bytes) // (L + 1)))                       # the mask [tile, L] stays near mask_bytes
    for a in range(0, T, tile):
        b = min(T, a + tile)
        ii = idx[a:b]
        m = torch.zeros(b - a, L + 1, dtype=torch.bool, device=q.device)
        m.scatter_(1, torch.where(ii >= 0, ii, L), True)                  # -1 -> the spare column L
        o = F.scaled_dot_product_attention(q[a:b].transpose(0, 1).unsqueeze(0), kk, vv,
                                           attn_mask=m[:, :L].view(1, 1, b - a, L), scale=scale, enable_gqa=True)
        out[a:b] = o[0].transpose(0, 1)
    return out


def causal_attention(q, k, v, scale):
    """q [T, H, D] (the LAST T positions of k / v [Hk, L, D]) -> [T, H, D]: plain causal attention."""
    T, H, D = q.shape
    L = k.shape[1]
    try:
        from flash_attn import flash_attn_func
        if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) and qdev.HW.flash_attention:   # sm80+; else SDPA below
            o = flash_attn_func(q.unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0),
                                softmax_scale=scale, causal=True)          # bottom-right aligned causal mask
            return o[0]
    except ImportError:
        pass
    if q.is_cuda and q.dtype == torch.float16 and not qdev.HW.flash_attention:      # V100: its own tensor-core kernel
        from qv_band import attention as _own
        kern = _own.own_kernels().get(D)
        if kern is not None and L >= _own.MIN_KEYS:
            o = kern(q.transpose(0, 1).unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), scale, True)
            return o[0].transpose(0, 1)
    g = H // k.shape[0]
    kk, vv = k.repeat_interleave(g, 0), v.repeat_interleave(g, 0)
    mask = torch.ones(T, L, dtype=torch.bool, device=q.device).tril(L - T)
    o = F.scaled_dot_product_attention(q.transpose(0, 1), kk, vv, attn_mask=mask, scale=scale)
    return o.transpose(0, 1)
