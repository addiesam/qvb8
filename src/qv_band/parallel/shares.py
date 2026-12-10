"""One canonical state for every card count (S5 of ai_engine/kv_cache_modeify.md): a prefix saved by a Tensor Parallel
server over N cards restores on M cards, on one card, or on another machine, and the reverse.

A model's export_state marks the pieces that Tensor Parallel splits with their GLOBAL place:

    part(t, axis, ranges, full)   t = this card's slices along `axis`, the global ranges [(start, end), ...] in t's order,
                                  of a dimension `full` long (several ranges: e.g. the q / k / v channels of a conv state)
    heads({global_index: subtree}) a piece per global head (qvb8 KV: each head's closed blocks in the wire format of
                                  kv/pages.py, whose pages differ in length per head, and its dense tail)

merge(shares) -> the canonical whole (every part assembled to its full size, the heads united; a piece two cards hold
alike, e.g. a KV head shared by two cards or a replicated state, is taken once). take(tree, axis, ranges) is what a card
cuts out of a canonical part on import; a single card takes everything. Unmarked leaves are the same on every card
(replicated states): merge keeps the first.
"""
from __future__ import annotations

import torch


def part(t: torch.Tensor, axis: int, ranges, full: int) -> dict:
    rs = []
    for a, b in ranges:                                   # adjacent ranges in t's order are one (a one-card share is
        if rs and rs[-1][1] == int(a):                     # then [[0, full]]: already canonical)
            rs[-1][1] = int(b)
        else:
            rs.append([int(a), int(b)])
    return {"_part": 1, "t": t, "axis": int(axis), "ranges": rs, "full": int(full)}


def heads(d: dict) -> dict:
    return {"_heads": {int(k): v for k, v in d.items()}}


def _assemble(ps: list) -> dict:
    p0 = ps[0]
    ax, full = p0["axis"], p0["full"]
    shape = list(p0["t"].shape)
    shape[ax] = full
    out = torch.zeros(shape, dtype=p0["t"].dtype, device=p0["t"].device)
    have = torch.zeros(full, dtype=torch.bool)
    for p in ps:
        o = 0
        for a, b in p["ranges"]:
            out.narrow(ax, a, b - a).copy_(p["t"].narrow(ax, o, b - a).to(out.device))
            have[a:b] = True
            o += b - a
    if not bool(have.all()):
        raise ValueError(f"canonical state: the shares cover {int(have.sum())} of {full} along axis {ax}")
    return {"_part": 1, "t": out, "axis": ax, "ranges": [[0, full]], "full": full}


def merge(shares: list):
    """Every card's export (same structure) -> the canonical whole."""
    s0 = shares[0]
    if isinstance(s0, dict) and s0.get("_part") == 1:
        return _assemble(shares)
    if isinstance(s0, dict) and "_heads" in s0:
        u = {}
        for s in shares:
            for k, v in s["_heads"].items():
                u.setdefault(int(k), v)                                  # a head on two cards: the same bytes, once
        return {"_heads": dict(sorted(u.items()))}
    if isinstance(s0, dict):                              # keys of every share (a piece only one card holds, e.g. the
        keys = list(s0)                                   # drafter's state on the drafting card, is kept as it is)
        for s in shares[1:]:
            keys += [k for k in s if k not in keys]
        return {k: merge([s[k] for s in shares if isinstance(s, dict) and k in s]) for k in keys}
    if isinstance(s0, (list, tuple)) and s0 and all(isinstance(s, (list, tuple)) and len(s) == len(s0) for s in shares):
        return type(s0)(merge([s[i] for s in shares]) for i in range(len(s0)))
    return s0


def take(p: dict, ranges) -> torch.Tensor:
    """A canonical part -> this card's slices (its global ranges along the part's axis), joined in order."""
    if p.get("ranges") != [[0, p["full"]]]:
        raise ValueError("take(): not a canonical part (merge the shares first)")
    ax = p["axis"]
    xs = [p["t"].narrow(ax, a, b - a) for a, b in ranges]
    return xs[0] if len(xs) == 1 else torch.cat(xs, ax)


def take_heads(h: dict, g0: int, g1: int) -> list:
    """The pieces of global heads g0 .. g1-1, in order."""
    d = h["_heads"]
    missing = [g for g in range(g0, g1) if g not in d and str(g) not in d]
    if missing:
        raise ValueError(f"canonical state: heads {missing} missing")
    return [d[g] if g in d else d[str(g)] for g in range(g0, g1)]


def is_canonical(tree) -> bool:
    """A tree with no per-card shares left (what a merge or a one-card export gives)."""
    if isinstance(tree, dict):
        if tree.get("_part") == 1:
            return tree["ranges"] == [[0, tree["full"]]]
        return "ranks" not in tree and all(is_canonical(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return all(is_canonical(v) for v in tree)
    return True
