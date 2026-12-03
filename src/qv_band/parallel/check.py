"""Do the ranks' shares fit together? Checked once at start, before any weight is loaded (design.md, section 5)."""
from __future__ import annotations

from qv_band.core import PlanError

MAX_SHOWN = 12


def share_of(file: str, out_features: int, in_features: int, kind: str, sel) -> list:
    """One linear of one rank, as plain data the ranks can exchange. kind / sel: TPPlan.linear()."""
    if kind == "row":
        ranges = [[int(sel[0]), int(sel[1])]]
    else:
        ranges = [[int(sel[0]), int(sel[1])]] if isinstance(sel, tuple) else [[int(a), int(b)] for a, b in sel]
    return [file, int(out_features), int(in_features), kind, ranges]


def problems(ranks: list[dict]) -> list[str]:
    """ranks[r] = {linear name: share_of(...)} -> every reason the shares do not make up the whole model."""
    out = []
    names = [set(r) for r in ranks]
    for r, n in enumerate(names):
        out += [f"{x}: rank {r} does not load it" for x in sorted(set().union(*names) - n)]
    for x in sorted(set.intersection(*names)):
        shares = [r[x] for r in ranks]
        for r, s in enumerate(shares):
            if s[:4] != shares[0][:4]:
                out.append(f"{x}: rank {r} has (file, outputs, inputs, cut) = {tuple(s[:4])}, rank 0 has "
                           f"{tuple(shares[0][:4])}")
        if any(s[:4] != shares[0][:4] for s in shares):
            continue
        _, outputs, inputs, kind, _ = shares[0]
        size, what = (inputs, "input columns") if kind == "row" else (outputs, "output rows")
        at = 0
        for a, b, r in sorted((a, b, r) for r, s in enumerate(shares) for a, b in s[4] if a != b):
            if not 0 <= a < b <= size:
                out.append(f"{x}: rank {r} takes {what} {a}:{b} of {size}")
            elif a < at:
                out.append(f"{x}: {what} {a}:{min(b, at)} are computed twice (rank {r} and another one)")
            elif a > at:
                out.append(f"{x}: no rank computes {what} {at}:{a}")
            at = max(at, b)
        if at < size:
            out.append(f"{x}: no rank computes {what} {at}:{size}")
    return out


def check_ranks(tp, shares: dict) -> None:
    """Raise PlanError on EVERY rank when the ranks' shares do not fit together. shares: {linear name: share_of(...)}.
    Threads, one for each card, load one after another and cannot compare their shares."""
    if tp.world == 1 or not hasattr(tp, "gather_json"):
        return
    found = problems(tp.gather_json(shares))
    if found:
        more = [f"... and {len(found) - MAX_SHOWN} more"] if len(found) > MAX_SHOWN else []
        raise PlanError([f"the ranks do not fit together: {p}" for p in found[:MAX_SHOWN]] + more)
