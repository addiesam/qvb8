"""Ops that read no packed weight (norms, activations, RoPE, gates), chosen once when a model is loaded.

A model adapter lists them (ModelAdapter.layer_ops). The hardware lists its kernels and what they can take
(Backend.op_kernels). bind() plans them with the same table as the packed linears, prints the plan, and gives each
module its functions by input dtype. While computing, a module only looks up the dtype. An op without a kernel stops
the start and names the module."""
from __future__ import annotations

import types
from dataclasses import dataclass, replace
from typing import Callable

import torch

from qv_band.backends import device as qdev
from qv_band.core import (KernelKey, KernelTable, MemoryPool, OpSpec, Place, Request, WeightInfo, build_plan)

DTYPES = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}


def _replace_forward(module, functions: dict, forward: Callable) -> None:
    module.__dict__["op"] = functions
    module.forward = types.MethodType(forward, module)      # a bound method: a copied module gets its own


@dataclass(frozen=True)
class ModuleOp:
    """One op of one module. `attach(module, {dtype: function}, forward)` puts the chosen functions in place; by default
    they become module.op, and `forward(self, ...)`, which uses self.op[x.dtype], becomes the module's forward."""
    name: str                                    # unique in the model: the module's name, and the op where it has several
    module: torch.nn.Module
    op: str                                      # a name in backends/base.py OPS
    width: int                                   # the length of the rows it works on
    forward: Callable | None = None
    weight: torch.Tensor | None = None           # its own weight, when it has one
    attach: Callable = _replace_forward
    dtype: torch.dtype | None = None             # what it is given, when that is not the model's run dtype
    out: torch.dtype | None = None               # what it returns, when that is not the same


def bind(title: str, ops: list, dtype: torch.dtype, be=None, place: Callable | None = None):
    """Give every op its functions. `dtype`: the model's run dtype; each op must have a kernel for it. Where a kernel
    also takes another dtype, that one is bound too. `place(name)`: the card of the module with that name (default: the
    main one). Returns the plan (None without ops)."""
    if not ops:
        return None
    be = qdev.HW if be is None else be
    table = KernelTable(be.op_kernels())
    places = {o.name: str(be.dev if place is None else place(o.name)) for o in ops}
    infos = {o.name: WeightInfo(o.name, "none", (o.width,), 0,
                                {"weight": None if o.weight is None else DTYPES.get(o.weight.dtype, str(o.weight.dtype))})
             for o in ops}
    specs = [OpSpec(o.name, o.op, DTYPES[o.dtype or dtype], DTYPES[o.out or o.dtype or dtype], (o.width,), o.name)
             for o in ops]
    plan, functions = build_plan(
        Request(model=title, ops=tuple(specs), weights=infos, hardware=be.caps.name, max_rows=1,
                places={n: Place("vram", d) for n, d in places.items()},
                pools=tuple(MemoryPool(d, (d,), 1 << 62) for d in sorted(set(places.values())))), table)
    for o, spec in zip(ops, specs):
        own = o.dtype or dtype
        chosen = {own: functions[spec.name][1]}
        for other, name in DTYPES.items():
            if other is not own:
                key = KernelKey(o.op, "none", be.caps.name, name)
                got, _, why = table.choose(replace(spec, dtype=name, out_dtype=DTYPES[o.out] if o.out else name), key,
                                             infos[o.name], 1)
                if not why:
                    chosen[other] = table.functions(key, got, 1)[1]
        o.attach(o.module, chosen, o.forward)
    print("[plan] ops without packed weights: " + plan.describe(), flush=True)
    return plan


_NAMED: dict = {}

_CHOSEN: dict = {}


def kernels(title: str, names, dtype: torch.dtype) -> types.SimpleNamespace:
    """The functions that `names` (Backend.named_kernels) give on this hardware for inputs of `dtype`, chosen once and
    printed; a name without a kernel stops the start. The attribute is the part after the dot:
    kernels("x", ["inkling.rms"], torch.bfloat16).rms."""
    be, got, problems = qdev.HW, {}, []
    seen = (be.caps.name, title, tuple(names), dtype)
    if seen in _CHOSEN:                          # the same choice again (one per cache layer): not printed again
        return _CHOSEN[seen]
    if be.caps.name not in _NAMED:
        _NAMED[be.caps.name] = KernelTable(be.named_kernels())
    table = _NAMED[be.caps.name]
    for name in names:
        dt = DTYPES[dtype]
        key = KernelKey(name, "none", be.caps.name, dt)
        chosen, used, why = table.choose(OpSpec(name, name, dt, dt), key, None, 1)
        if why or not chosen:
            problems += list(why) or [f"{key}: no kernel"]
            continue
        got[name] = next(u for u in used if u.name == chosen[-1].kernel)
    if problems:
        from qv_band.core import PlanError
        raise PlanError([f"{title}: {p}" for p in problems])
    if got:
        print(f"[plan] {title}: " + ", ".join(f"{n} -> {k.name}" for n, k in got.items()), flush=True)
    _CHOSEN[seen] = types.SimpleNamespace(**{n.split(".", 1)[1]: k.run for n, k in got.items()})
    return _CHOSEN[seen]
