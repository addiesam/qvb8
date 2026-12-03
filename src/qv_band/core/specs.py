"""The descriptions every part uses (design_doc/tech_design.md, section 2). All are frozen: a plan cannot change."""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

DTYPES = ("fp16", "bf16", "fp32")
NO_FACTS: Mapping[str, Any] = MappingProxyType({})


class PlanError(RuntimeError):
    """The plan cannot run. `problems` holds every reason that was found, not only the first."""

    def __init__(self, problems):
        self.problems = tuple(problems)
        super().__init__("cannot start:\n" + "\n".join(f"  - {p}" for p in self.problems))


@dataclass(frozen=True)
class OpSpec:
    """One operation a model needs; comes from the model adapter."""
    name: str
    op: str
    dtype: str                                   # of the input at this place
    out_dtype: str
    shape: tuple[int, ...] = ()                  # what is known at start
    weight: str | None = None                    # the name of its weight, if it has one

    def __post_init__(self):
        for d in (self.dtype, self.out_dtype):
            if d not in DTYPES:
                raise ValueError(f"{self.name}: dtype {d!r} is not one of {DTYPES}")


@dataclass(frozen=True)
class WeightInfo:
    """What a format adapter reads from a weight's header. `facts` are the format's own (certificates, bit widths)."""
    name: str
    format: str
    shape: tuple[int, ...]
    nbytes: int                                  # of this rank's share
    facts: Mapping[str, Any] = field(default=NO_FACTS, hash=False)

    def __post_init__(self):
        object.__setattr__(self, "facts", MappingProxyType(dict(self.facts)))


@dataclass(frozen=True)
class KernelKey:
    op: str
    format: str                                  # "plain" = a weight that is not packed, "none" = no weight
    hardware: str
    dtype: str

    def __str__(self):
        return f"{self.op} / {self.format} / {self.hardware} / {self.dtype}"


def _any(spec, info):
    return None


def _nothing(*_):
    return {}


def _zero(*_):
    return 0


@dataclass(frozen=True)
class Kernel:
    """One kernel a hardware backend offers."""
    key: KernelKey
    name: str
    run: Callable
    rows: tuple[int, int | None] = (1, None)     # the row counts it takes; None = no upper limit
    priority: int = 0                            # the highest one that fits is used
    supports: Callable[[OpSpec, WeightInfo | None], str | None] = _any      # None = yes, else the reason it cannot
    extra: Callable[..., dict] = _nothing        # extra data it needs, built while the weight is loaded
    extra_bytes: Callable[[OpSpec, WeightInfo | None], int] = _zero         # the size of that data
    scratch: Callable[[OpSpec, WeightInfo | None, int], int] = _zero        # temporary bytes for a row count

    def __post_init__(self):
        lo, hi = self.rows
        if lo < 1 or (hi is not None and hi < lo):
            raise ValueError(f"kernel {self.name}: bad row range {self.rows}")

    def takes(self, rows: int) -> bool:
        return self.rows[0] <= rows and (self.rows[1] is None or rows <= self.rows[1])


@dataclass(frozen=True)
class Cut:
    """This rank's part of one weight."""
    kind: str = "whole"                          # whole | rows | cols | experts | none
    ranges: tuple[tuple[int, int], ...] = ()
    join: str = "none"                           # none | sum | gather


@dataclass(frozen=True)
class Place:
    """Where data rests, where it is used, and how it gets there."""
    rest: str                                    # vram | dram | dram_shared | disk | peer:HOST
    compute: str                                 # the device it is used on, such as "cuda:0"
    move: str = "stay"                           # stay | per_call | per_layer | window
    ahead: int = 0
    pinned: bool = False

    def __post_init__(self):
        if self.rest not in ("vram", "dram", "dram_shared", "disk") and not self.rest.startswith("peer:"):
            raise ValueError(f"unknown resting place {self.rest!r}")
        if self.move not in ("stay", "per_call", "per_layer", "window"):
            raise ValueError(f"unknown move {self.move!r}")


@dataclass(frozen=True)
class StatePlan:
    """A state (KV cache, recurrent state, saved prefixes) at its configured limit."""
    name: str
    nbytes: int
    place: Place


@dataclass(frozen=True)
class DivisionPlan:
    rank: int = 0
    world: int = 1
    shares: tuple[float, ...] = (1.0,)
    detail: str = "one rank"


@dataclass(frozen=True)
class MemoryUse:
    """Planned bytes of one kind on one device ("cuda:0", "host", ...)."""
    device: str
    what: str
    nbytes: int


@dataclass(frozen=True)
class Binding:
    """What the plan gives one layer: its functions by input dtype and row count, for one hardware. The layer uses
    these and chooses nothing itself."""
    hardware: str
    facts: Mapping[str, Any]
    functions: Mapping[str, tuple]


@dataclass(frozen=True)
class RowChoice:
    """Kernel `kernel` runs row counts lo..hi (hi None = and above)."""
    lo: int
    hi: int | None
    kernel: str

    def __str__(self):
        rows = f"{self.lo}+" if self.hi is None else str(self.lo) if self.lo == self.hi else f"{self.lo}-{self.hi}"
        return f"{rows}: {self.kernel}"


@dataclass(frozen=True)
class PlanEntry:
    spec: OpSpec
    key: KernelKey
    choices: tuple[RowChoice, ...]
    cut: Cut
    place: Place
    out_place: str


@dataclass(frozen=True)
class ExecutionPlan:
    model: str
    entries: tuple[PlanEntry, ...]
    states: tuple[StatePlan, ...]
    division: DivisionPlan
    memory: tuple[MemoryUse, ...]
    max_rows: int
    warnings: tuple[str, ...] = ()               # memory estimates that do not fit; they never stop a start

    def describe(self) -> str:
        """The plan as text: the same plan gives the same text, so two starts can be compared."""
        out = [f"model {self.model}, rank {self.division.rank} of {self.division.world} ({self.division.detail}), "
               f"up to {self.max_rows} rows"]
        groups: dict = {}
        for e in self.entries:
            what = (str(e.key), e.spec.out_dtype, ", ".join(map(str, e.choices)),
                    f"{e.cut.kind}/{e.cut.join}", e.place, e.out_place)
            groups.setdefault(what, []).append(e.spec.name)
        for (key, out_dtype, choices, cut, place, out_place), names in groups.items():
            more = f" and {len(names) - 1} more" if len(names) > 1 else ""
            out.append(f"  {key} -> {out_dtype}; {choices}; cut {cut}; {place.rest} -> {place.compute} ({place.move})"
                       f" -> {out_place}: {names[0]}{more}")
        for s in self.states:
            out.append(f"  state {s.name}: {s.place.rest} -> {s.place.compute} ({s.place.move})")
        for m in self.memory:
            out.append(f"  memory {m.device}: {m.what} {m.nbytes / 2 ** 20:.1f} MiB")
        return "\n".join(out)
