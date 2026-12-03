"""The kernel table. It is read only while the plan is built; a layer then keeps its own functions."""
from __future__ import annotations

from qv_band.core.specs import Kernel, KernelKey, OpSpec, RowChoice, WeightInfo


class KernelTable:
    """Every kernel of one hardware, by key."""

    def __init__(self, kernels):
        self._by_key: dict[KernelKey, dict[str, Kernel]] = {}
        for k in kernels:
            names = self._by_key.setdefault(k.key, {})
            if k.name in names:
                raise ValueError(f"two kernels named {k.name!r} for {k.key}")
            names[k.name] = k
        self._shared: dict[tuple, tuple] = {}

    def choose(self, spec: OpSpec, key: KernelKey, info: WeightInfo | None, max_rows: int):
        """(row choices, kernels in use, problems) for rows 1..max_rows. Problems is empty when every row count has
        exactly one best kernel. The last choice has hi = None only when it really takes any larger count."""
        offered = self._by_key.get(key, {})
        if not offered:
            return (), (), [f"{spec.name}: no kernel for {key}"]
        fit, refused = [], []
        for k in offered.values():
            why = k.supports(spec, info)
            if why is None:
                fit.append(k)
            else:
                refused.append(f"{k.name}: {why}")
        # the choice can change only where some kernel's range starts or ends
        starts = {1}
        for k in fit:
            starts.add(k.rows[0])
            if k.rows[1] is not None:
                starts.add(k.rows[1] + 1)
        starts = sorted(s for s in starts if s <= max_rows)
        choices, used, problems = [], {}, []
        for i, lo in enumerate(starts):
            hi = starts[i + 1] - 1 if i + 1 < len(starts) else max_rows
            here = [k for k in fit if k.takes(lo)]
            rows = f"{lo}" if lo == hi else f"{lo}-{hi}"
            if not here:
                why = f" ({'; '.join(refused)})" if refused else ""
                problems.append(f"{spec.name}: no kernel for {key} takes {rows} rows{why}")
                continue
            top = max(k.priority for k in here)
            best = [k for k in here if k.priority == top]
            if len(best) > 1:
                problems.append(f"{spec.name}: {key}, {rows} rows: " + " and ".join(sorted(k.name for k in best))
                                + f" have the same priority ({top})")
                continue
            k = best[0]
            used[k.name] = k
            if choices and choices[-1].kernel == k.name and choices[-1].hi == lo - 1:
                choices[-1] = RowChoice(choices[-1].lo, hi, k.name)
            else:
                choices.append(RowChoice(lo, hi, k.name))
        if problems:
            return (), (), problems
        return tuple(choices), tuple(used.values()), []

    def functions(self, key: KernelKey, choices: tuple[RowChoice, ...], max_rows: int) -> tuple:
        """The functions a layer keeps, indexed by its row count (index 0 is unused). Layers with the same choices
        get the same tuple. More than max_rows rows is an IndexError: the plan did not cover it."""
        at = (key, choices, max_rows)
        if at not in self._shared:
            table: list = [None] * (max_rows + 1)
            for c in choices:
                run = self._by_key[key][c.kernel].run
                for rows in range(c.lo, c.hi + 1):
                    table[rows] = run
            if any(f is None for f in table[1:]):
                raise ValueError(f"{key}: the choices do not cover 1..{max_rows}")
            self._shared[at] = tuple(table)
        return self._shared[at]
