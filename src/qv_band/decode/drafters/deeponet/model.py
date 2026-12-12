"""DeepONet block drafter: the operator network.

    branch(u) : u = [RMS(fc(feat_{i-W+1..i})), embed(x_{i+1})] (+ optional far sensors)  -> b in R^d
    trunk(j)  : draft offset j = 1..K                                                     -> t_j in R^d
    out_j     = lm_head(norm(refine(mix(b * t_j) + b)))

`feat` = concatenated outputs of the target's `capture_layers` (DFlash2-style inputs). Embedding and lm_head are the
target's own (frozen); they are passed in for training and are absent at serving time (the engine drafter supplies
them). State-dict keys are stable: checkpoints from every training run so far load unchanged.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMS(nn.Module):
    def __init__(s, d, eps=1e-6):
        super().__init__(); s.w = nn.Parameter(torch.ones(d)); s.eps = eps

    def forward(s, x):
        xf = x.float(); xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + s.eps)
        return s.w * xf.to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(s, d, h):
        super().__init__()
        s.g = nn.Linear(d, h, bias=False); s.u = nn.Linear(d, h, bias=False); s.o = nn.Linear(h, d, bias=False)

    def forward(s, x):
        return s.o(F.silu(s.g(x)) * s.u(x))


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.n = RMS(d); s.m = SwiGLU(d, h)

    def forward(s, x):
        return x + s.m(s.n(x))


class DeepONetDrafter(nn.Module):
    def __init__(s, n_feat, H, embed_w=None, head_w=None, K=7, W=4, d=1024, hid=2048, n_branch=2, n_refine=2, n_far=0, row=None,
                 n_key=0, key_buckets=1 << 18, key_dim=16, n_table=0):
        """n_feat: width of one feature row (len(capture_layers) * H). embed_w (V,H) / head_w (H,V): frozen target tensors
        for training (kept out of the state dict); None when serving. n_far: optional far-sensor rows (zero-init input)."""
        super().__init__()
        s.K, s.W, s.H, s.n_far = K, W, H, n_far
        r = row or H                                     # per-row feature width (row < H: far fewer params, less overfit)
        s.fc = nn.Linear(n_feat, r, bias=False); s.hidden_norm = RMS(r)
        s.branch_in = nn.Linear(W * r + H, d, bias=False)
        if n_far:
            s.far_in = nn.Linear(n_far * r, d, bias=False); nn.init.zeros_(s.far_in.weight)
        s.n_key, s.key_buckets = n_key, key_buckets
        if n_key:                                        # the target's n-gram hash ids (Qwen4: 16 heads) of the last token's
            s.key_emb = nn.Embedding(n_key * key_buckets, key_dim)       # position -> a learned vector per (head, bucket)
            s.key_in = nn.Linear(n_key * key_dim, d, bias=False); nn.init.zeros_(s.key_in.weight)
            nn.init.normal_(s.key_emb.weight, std=0.02)
        s.n_table = n_table
        if n_table:                                      # table key: the target's own frozen rows for the last token
            s.tab_norm = RMS(n_table)                    # (a target adapter looks them up), zero-init input
            s.tab_in = nn.Linear(n_table, d, bias=False); nn.init.zeros_(s.tab_in.weight)
        s.branch = nn.Sequential(*[Block(d, hid) for _ in range(n_branch)])
        s.trunk = nn.Sequential(nn.Embedding(K, d), RMS(d), SwiGLU(d, hid), RMS(d))
        s.mix = nn.Linear(d, d, bias=False)
        s.refine = nn.Sequential(*[Block(d, hid) for _ in range(n_refine)])
        s.norm = RMS(d)
        # d == H (the 0.8B: 1024) needs no projection; a wider target (27B: H=5120) gets one back into its hidden space,
        # which the frozen head scores. Absent when d == H, so the earlier checkpoints load unchanged.
        s.out = nn.Linear(d, H, bias=False) if d != H else None
        if embed_w is not None:
            s.register_buffer("_E", embed_w, persistent=False); s.register_buffer("_Wh", head_w, persistent=False)

    def key_vec(s, codes):
        """codes (B, n_key) int hash ids -> (B, d): per head, bucket = id mod key_buckets (heads kept apart)."""
        idx = codes.long() % s.key_buckets + torch.arange(s.n_key, device=codes.device) * s.key_buckets
        return s.key_in(s.key_emb(idx).flatten(1))

    def hidden(s, feats, last_tok=None, emb=None, far=None, codes=None, trows=None):
        """feats (B, W, n_feat) rows ending at position i; last_tok (B,) or its embedding emb (B, H);
        far (B, n_far, n_feat) iff n_far.  ->  (B, K, H), the pre-head state for offsets 1..K."""
        B = feats.shape[0]
        c = s.hidden_norm(s.fc(feats)).reshape(B, -1)
        e = emb if emb is not None else F.embedding(last_tok, s._E)
        b0 = s.branch_in(torch.cat([c, e.to(c.dtype)], -1))
        if s.n_far:
            b0 = b0 + s.far_in(s.hidden_norm(s.fc(far)).reshape(B, -1))
        if s.n_key:
            if codes is None:
                raise ValueError("this drafter needs the target's n-gram hash ids (codes)")
            b0 = b0 + s.key_vec(codes).to(b0.dtype)
        if s.n_table:
            if trows is None:
                raise ValueError("this drafter needs the target's table rows (trows)")
            b0 = b0 + s.tab_in(s.tab_norm(trows.to(b0.dtype)))
        b = s.branch(b0)
        t = s.trunk(torch.arange(s.K, device=feats.device))
        z = s.mix(b[:, None, :] * t[None])                       # DeepONet product: branch x trunk
        z = s.norm(s.refine(z + b[:, None, :]))
        return z if s.out is None else s.out(z)

    def forward(s, feats, last_tok, far=None, codes=None, trows=None):
        return s.hidden(feats, last_tok, far=far, codes=codes, trows=trows) @ s._Wh.to(feats.dtype)
