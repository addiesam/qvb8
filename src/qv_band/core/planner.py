"""build_plan: every choice and check, before any weight is loaded (design_doc/tech_design.md, sections 5 and 6)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from qv_band.core.kernels import KernelTable
from qv_band.core.specs import (Cut, DivisionPlan, ExecutionPlan, KernelKey, MemoryUse, OpSpec, Place, PlanEntry,
                                PlanError, StatePlan, WeightInfo)


@dataclass(frozen=True)
class MemoryPool:
    """Memory that fills up together. A card has its own pool. Where CPU and GPU share memory, one pool lists both."""
    name: str
    devices: tuple[str, ...]
    free: int
    reserve: int = 0


@dataclass(frozen=True)
class Request:
    """Everything a start is made of. The settings come from the .sh; the rest comes from the parts they name."""
    model: str
    ops: tuple[OpSpec, ...]
    weights: Mapping[str, WeightInfo]            # by name; the share of this rank
    hardware: str
    places: Mapping[str, Place]                  # by op name
    max_rows: int                                # the largest row count a call may have
    cuts: Mapping[str, Cut] = ()                 # by op name; an op without an entry is whole
    out_places: Mapping[str, str] = ()           # by op name; an op without an entry stays on its compute device
    states: tuple[StatePlan, ...] = ()
    division: DivisionPlan = DivisionPlan()
    pools: tuple[MemoryPool, ...] = ()
    buffers: tuple[MemoryUse, ...] = ()          # communication buffers and anything else that stays


def _host(place: Place) -> bool:
    return place.rest in ("dram", "dram_shared")


def _weight_memory(request, per_weight) -> list[MemoryUse]:
    """Weights where they rest, plus the copies on the card while they are in use."""
    uses, moving = [], {}
    for name, (place, nbytes) in per_weight.items():
        if place.rest == "vram":
            uses.append(MemoryUse(place.compute, "weights", nbytes))
            continue
        if _host(place):
            uses.append(MemoryUse("host", "weights", nbytes))
        moving.setdefault((place.compute, place.ahead), []).append(nbytes)
    for (device, ahead), sizes in moving.items():
        # the one in use and the ones fetched early; the largest ones, because any of them can come together
        uses.append(MemoryUse(device, "weights on the way", sum(sorted(sizes, reverse=True)[:1 + ahead])))
    return uses


def _add_up(uses) -> tuple[MemoryUse, ...]:
    total: dict = {}
    for u in uses:
        total[(u.device, u.what)] = total.get((u.device, u.what), 0) + u.nbytes
    return tuple(MemoryUse(d, w, n) for (d, w), n in sorted(total.items()) if n)


def _check_memory(memory, pools) -> tuple[list[str], list[str]]:
    """(problems, warnings). A device without one clear pool is a mistake in the request. Too little memory is only
    a warning: the sizes are estimates, and an error while loading or computing says whether it really does not fit."""
    problems, warnings, pool_of = [], [], {}
    for p in pools:
        for d in p.devices:
            if d in pool_of:
                problems.append(f"{d} is in two memory pools ({pool_of[d].name}, {p.name})")
            pool_of[d] = p
    for d in sorted({u.device for u in memory} - set(pool_of)):
        problems.append(f"no memory pool is given for {d}")
    for p in pools:
        parts = [u for u in memory if u.device in p.devices]
        need = sum(u.nbytes for u in parts) + p.reserve
        if need > p.free:
            mib = lambda n: f"{n / 2 ** 20:.0f}"
            detail = ", ".join(f"{u.device} {u.what} {mib(u.nbytes)}" for u in parts)
            warnings.append(f"memory {p.name}: needs {mib(need)} MiB, {mib(p.free)} free, {mib(need - p.free)} too "
                            f"much ({detail}, reserve {mib(p.reserve)})")
    return problems, warnings


def build_plan(request: Request, table: KernelTable):
    """(ExecutionPlan, {op name: its functions by row count}). Raises PlanError with every problem found."""
    r, problems = request, []
    if r.max_rows < 1:
        raise PlanError([f"max_rows is {r.max_rows}; it must be at least 1"])
    cuts, out_places = dict(r.cuts), dict(r.out_places)
    names = [s.name for s in r.ops]
    problems += [f"{n}: listed twice" for n in sorted({n for n in names if names.count(n) > 1})]
    for what, given in (("place", r.places), ("cut", cuts), ("output place", out_places)):
        problems += [f"{n}: a {what} is given, but the model has no such op" for n in sorted(set(given) - set(names))]

    entries, functions, uses, scratch, per_weight = [], {}, [], {}, {}
    for spec in r.ops:
        place = r.places.get(spec.name)
        info = None if spec.weight is None else r.weights.get(spec.weight)
        if place is None:
            problems.append(f"{spec.name}: no place is given")
        if spec.weight is not None and info is None:
            problems.append(f"{spec.name}: weight {spec.weight!r} is not in the weight files")
        if place is None or (spec.weight is not None and info is None):
            continue
        key = KernelKey(spec.op, info.format if info else "none", r.hardware, spec.dtype)
        choices, kernels, why = table.choose(spec, key, info, r.max_rows)
        if why:
            problems += why
            continue
        entries.append(PlanEntry(spec, key, choices, cuts.get(spec.name, Cut()), place,
                                 out_places.get(spec.name, place.compute)))
        functions[spec.name] = table.functions(key, choices, r.max_rows)
        if info is not None:
            extra = sum(k.extra_bytes(spec, info) for k in kernels)
            before = per_weight.get(info.name)
            if before is None:
                per_weight[info.name] = [place, info.nbytes, {k.name for k in kernels}, extra]
            elif before[0] != place:
                problems.append(f"{spec.name}: weight {info.name!r} already has another place ({before[0]})")
            else:                                # a shared weight (tied head): its bytes count once
                new = [k for k in kernels if k.name not in before[2]]
                before[2].update(k.name for k in new)
                before[3] += sum(k.extra_bytes(spec, info) for k in new)
        by_name = {k.name: k for k in kernels}
        for c in choices:                        # ops run one after another: only the largest buffer counts
            need = max(by_name[c.kernel].scratch(spec, info, rows) for rows in (c.lo, c.hi))
            scratch[place.compute] = max(scratch.get(place.compute, 0), need)

    uses += _weight_memory(r, {n: (p, nbytes + extra) for n, (p, nbytes, _, extra) in per_weight.items()})
    uses += [MemoryUse(d, "temporary", n) for d, n in scratch.items()]
    for s in r.states:
        if s.place.rest == "vram":
            uses.append(MemoryUse(s.place.compute, "state", s.nbytes))
        elif _host(s.place):
            uses.append(MemoryUse("host", "state", s.nbytes))
    memory = _add_up(uses + list(r.buffers))
    wrong, warnings = _check_memory(memory, r.pools)
    problems += wrong
    if problems:
        raise PlanError(problems)
    return ExecutionPlan(r.model, tuple(entries), r.states, r.division, memory, r.max_rows,
                         tuple(warnings)), functions
