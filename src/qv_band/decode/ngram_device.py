"""N-gram (prompt lookup) drafts on the card, fixed shapes: usable inside a CUDA graph (static decode slots).

The same rule as decode/ngram_draft.NGramDrafter (the host version): find the most recent earlier place where the last
`ctx` tokens (the newest one is the anchor, the token about to be fed) occurred, longest context first (ctx = 3, then
2), and propose the tokens that followed it. Every slot at once, one pass over its history buffer per context length.

    ngram_lookup(hist [S, C] long, n [S] long, anchor [S] long, K) -> (tokens [S, K] long, ok [S, K] bool)

hist[s, :n[s]] are slot s's tokens so far (the anchor is token n[s], not yet in hist). ok is a prefix per slot: the
continuation stops where the known tokens end.
"""
from __future__ import annotations

import torch


def _shift(hist, d, fill=-1):
    """hist with every row moved right by d (the first d columns = fill): column i holds hist[:, i - d]."""
    if d == 0:
        return hist
    pad = torch.full((hist.shape[0], d), fill, dtype=hist.dtype, device=hist.device)
    return torch.cat([pad, hist[:, : hist.shape[1] - d]], 1)


def ngram_lookup(hist, n, anchor, K, ctx=(3, 2)):
    S, C = hist.shape
    dev = hist.device
    col = torch.arange(C, device=dev).view(1, C)
    n = n.view(S, 1)
    best_end = torch.full((S,), -1, dtype=torch.long, device=dev)
    for g in ctx:                                          # longest context first; a shorter one only where it missed
        # suffix = hist[n-g+1 .. n-1] + anchor; a match ends at column i (hist[i-g+1 .. i] == suffix), i <= n - 2
        match = (col <= n - 2) & (col >= g - 1)
        for t in range(g):                                 # element t of the suffix sits g-1-t before its end
            if t == g - 1:
                want = anchor.view(S, 1)
            else:
                at = (n - (g - 1 - t)).clamp(min=0, max=C - 1)        # hist[n - (g-1-t)]: a known token
                want = hist.gather(1, at)
                match = match & (n - (g - 1 - t) >= 0)
            match = match & (_shift(hist, g - 1 - t) == want)
        end = torch.where(match, col, -1).amax(1)          # the most recent match
        best_end = torch.where(best_end >= 0, best_end, end)
    pos = best_end.view(S, 1) + 1 + torch.arange(K, device=dev).view(1, K)   # the continuation
    ok = (best_end.view(S, 1) >= 0) & (pos < n)
    tok = hist.gather(1, pos.clamp(min=0, max=C - 1))
    return tok, ok
