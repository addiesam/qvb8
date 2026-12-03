"""The execution plan of a pack's qvb8, qvb8r and qvbq linears, from the file headers only: no weight is loaded.

    python -m qv_band.run.start_plan PACK --dtype fp16 [--device cuda:0] [--max-rows 256]

The LLM loader (run/run_inference.py) calls check_linears before it loads a weight. A PlanError (a missing kernel, for
example) stops the start; too little memory only prints a warning. It
uses the same kernel table and facts as binding, so it shows what a loaded linear will use. Not covered yet: other
ops and formats, embeddings, experts (their fused kernels), division, weights that rest outside the device, KV and
extra kernel data. The memory it adds up is therefore only the linears' files.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import weakref
from types import SimpleNamespace

import numpy as np
import torch

from qv_band.backends import open as open_backend
from qv_band.core import Binding, KernelKey, KernelTable, MemoryPool, MemoryUse, OpSpec, Place, PlanError, Request, WeightInfo, build_plan


DTYPES = ("fp16", "bf16", "fp32")                          # what a linear can be given; `dtype` is the run dtype


FORMATS = {".qvband": "qvb8", ".qvb8r": "qvb8r", ".qvbq": "qvbq"}


def format_of(path: str) -> str | None:
    return FORMATS.get(os.path.splitext(path)[1])


def header_qvb8r(path: str) -> SimpleNamespace:
    """The facts of one .qvb8r file, named as in QVBandLinearV8R. Reads only its header."""
    from qv_band.formats.qvb8.escape_split import fp16_list_for
    from qv_band.formats.qvb8r import container
    h = container.read_header(path)
    cert = h.get("cert", {}).get("restore") == "fp16+bf16"
    return SimpleNamespace(out_features=int(h["Q"]), in_features=int(h["P"]), bf16_certified=cert, bf16_gemm=cert,
                           fp16_table_missing=cert and fp16_list_for(path) is None, nbytes=os.path.getsize(path))


def header_qvbq(path: str) -> SimpleNamespace:
    """The facts of one .qvbq file that holds one linear. Reads only its header."""
    from safetensors import safe_open
    with safe_open(path, "pt") as f:
        meta = f.metadata()
    return SimpleNamespace(out_features=int(meta["N"]), in_features=int(meta["K"]), bf16_certified=True,
                           fp16_table_missing=False, nbytes=os.path.getsize(path))


def header(path: str, gemm: bool = True) -> SimpleNamespace:
    """The facts of one .qvband file, named as in QVBandLinearV8. Reads the header and the bit widths."""
    from qv_band.formats.qvb8.escape_split import fp16_list_for
    from qv_band.formats.qvb8.pack_container import _HEADER_BYTES, _unpack_header
    with open(path, "rb") as f:
        Q, P, _, _, _, _, restore = _unpack_header(f.read(_HEADER_BYTES))
        f.seek(_HEADER_BYTES + 8 * Q)                        # after min_s and tau_s
        nbits = torch.from_numpy(np.frombuffer(f.read(Q), np.uint8).copy())
    cert = restore == "fp16+bf16"
    return SimpleNamespace(out_features=Q, in_features=P, nbits=nbits, ids=torch.empty(0, dtype=torch.uint8),
                           bf16_certified=cert, bf16_gemm=cert and gemm,        # enable_bf16_gemm: certified ones only
                           fp16_table_missing=cert and fp16_list_for(path) is None, nbytes=os.path.getsize(path))


def share_header(h: SimpleNamespace, kind: str, ranges: list) -> SimpleNamespace:
    """The header of one TP rank's share, as formats/<format> cuts it. kind, ranges: parallel/check.share_of. The bytes are
    the share's part of the file (an estimate: rows differ in size)."""
    n = sum(b - a for a, b in ranges)
    out = SimpleNamespace(**vars(h))
    if kind == "row":                                        # a range of input columns: every row stays
        out.in_features, part = n, n / h.in_features
    else:
        out.out_features, part = n, n / h.out_features
        if hasattr(h, "nbits"):
            out.nbits = torch.cat([h.nbits[a:b] for a, b in ranges])
    out.nbytes = int(h.nbytes * part)
    return out


_PLANNED: dict = {}                    # (model, device) -> bytes of its packed weights, as the start check counted them


def planned_bytes() -> dict:
    """Device -> bytes that this process's start checks counted on it. A model that is checked again counts once. LLM
    loader: packed linears, experts and the embedding; drafters after loading. Image, video and embedding models: packed
    linears before loading, all their weights after. Models without a pack (CosyVoice, lip-sync): after loading. Not
    included: KV and temporary memory. TP ranks of the common TP loader: their shares, the embedding and the plain
    weights. Image and video TP: each card's share."""
    out = {}
    for (_, dev), n in list(_PLANNED.items()):
        out[dev] = out.get(dev, 0) + n
    return out


def plan_linears(pack: str, dtype: str, device="cuda:0", max_rows: int = 256, names=None, free: int | None = None):
    """(plan, {name: Binding}) for the packed linears of `pack`. names: which manifest tensors are
    linears (default: every 2-D language-model tensor that is not an embedding or an expert)."""
    be = open_backend(device)
    with open(os.path.join(pack, "manifest.json")) as f:
        tensors = json.load(f)["tensors"]
    if names is None:
        names = [n for n, t in tensors.items() if format_of(t.get("pack", "")) and "language_model" in n
                 and "embed_tokens" not in n and ".experts." not in n]
    if not names:
        raise ValueError(f"{pack}: no packed linear to plan")
    return plan_files(os.path.basename(os.path.normpath(pack)),
                      {n: os.path.join(pack, tensors[n]["pack"]) for n in names}, dtype, be, max_rows, free)


def plan_files(model: str, files: dict, dtype: str, be, max_rows: int, free: int | None = None, others=None,
               cuts=None):
    """plan_linears for named files on one backend. others: {what: bytes} that also rests there (experts, ...).
    cuts: {name: (kind, ranges)}, the share of a TP rank; a linear without an entry is whole."""
    ops, weights, by_format = [], {}, {}
    read = {"qvb8": (header, be.linear_plan), "qvb8r": (header_qvb8r, be.qvb8r_linear_plan),
            "qvbq": (header_qvbq, be.qvbq_linear_plan)}
    for n, path in files.items():
        fmt = format_of(path)
        head, plan_of = read[fmt]
        h = head(path)
        if cuts and n in cuts:
            h = share_header(h, *cuts[n])
        by_format[fmt], facts = plan_of(h)
        weights[n] = WeightInfo(n, fmt, (h.out_features, h.in_features), h.nbytes, facts)
        ops += [OpSpec(f"{n} [{dt}]", "linear", dt, dt, (h.out_features, h.in_features), n) for dt in DTYPES]
    kernels = [k for ks in by_format.values() for k in ks]
    dev = str(be.dev)
    if free is None:
        free = be.plan_memory()
    pool = MemoryPool(dev, (dev,), 1 << 62 if free is None else free)
    plan, functions = build_plan(Request(model=model, ops=tuple(ops), weights=weights,
                              hardware=be.caps.name, places={o.name: Place("vram", dev) for o in ops},
                              max_rows=max_rows, pools=(pool,),
                              buffers=tuple(MemoryUse(dev, w, b) for w, b in (others or {}).items())), KernelTable(kernels))
    last = {(k.key, k.name): k.rows[1] for k in kernels}
    ends = [f"{e.spec.name}: no kernel takes more than {max_rows} rows" for e in plan.entries
            if last[(e.key, e.choices[-1].kernel)] is not None]
    if ends:
        raise PlanError(ends)
    refused = [e.spec.weight for e in plan.entries
               if dtype == "fp16" and e.spec.dtype == "fp16" and any(c.kernel == "no_fp16" for c in e.choices)]
    if refused:
        raise PlanError([f"{n}: the pack has no fp16 escape table (escape_tables.json), so it cannot run in fp16"
                         for n in refused])
    return plan, {n: Binding(be.caps.name, weights[n].facts, {dt: functions[f"{n} [{dt}]"] for dt in DTYPES})
                  for n in files}


class _Checked(BaseException):
    """Ends a load after its start check."""


_ONLY_CHECK: list | None = None        # the plans of a load inside only_check()


@contextlib.contextmanager
def only_check():
    """A language model load in this block ends after its start check (normal, TP and Inkling's loader): the plan is
    printed, problems are raised as usual, and no packed weight is loaded. Yields the list of its plans."""
    global _ONLY_CHECK
    _ONLY_CHECK = plans = []
    try:
        yield plans
    except _Checked:
        pass
    finally:
        _ONLY_CHECK = None


def _end_of_check(plans) -> None:
    if _ONLY_CHECK is not None:
        _ONLY_CHECK.extend(plans)
        raise _Checked


def check_linears(model: str, files: dict, dtype: torch.dtype, max_rows: int = 256, others: dict | None = None):
    """The start check. files: {device: {name: path}}; weights that rest in host RAM are not included. Prints the
    plan of each device. All problems of all devices are raised together. Returns (plans, {name: Binding}); the loader
    gives each linear its Binding. max_rows is the table size: the last kernel also takes every larger row count.
    others: {device: {what: bytes}}, the other packed weights there; they count as memory only."""
    name, plans, bindings, problems = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}[dtype], [], {}, []
    for dev, named in files.items():
        try:
            plan, got = plan_files(model, named, name, open_backend(dev), max_rows, others=(others or {}).get(dev))
            plans.append(plan)
            bindings.update(got)
        except PlanError as e:
            problems += e.problems
    if problems:
        raise PlanError(problems)
    for p in plans:
        print("[plan] packed linears (memory: also experts and the embedding): " + p.describe(), flush=True)
        for w in p.warnings:
            print(f"[memory] may run out of memory, trying anyway: {p.model}: {w}", flush=True)
        for m in p.memory:
            _PLANNED[p.model, m.device] = sum(x.nbytes for x in p.memory if x.device == m.device)
    _end_of_check(plans)
    return plans, bindings


_LOADED: list = []                     # (weak reference to a loaded model part, its title): not bound yet
_OWNER: dict = {}                      # title -> a mark of the loaded part that its numbers belong to
_CHOSEN: dict = {}                     # (hardware, format, facts) -> (functions by dtype, text)
ROWS = 256


def loaded(title: str, model) -> None:
    """A loader has built the packed linears of `model`. Its settings (bf16_gemm, run_dtype) may still change until
    bind_loaded()."""
    _LOADED.append((weakref.ref(model), title))
    _owned(title, model)


def _owned(title: str, model) -> None:
    """The numbers counted for `title` go when `model` goes."""
    _OWNER[title] = mine = object()
    weakref.finalize(model, _forget, title, mine).atexit = False


def _forget(title: str, owner) -> None:
    """A loaded part is gone (some models load their parts in turn): so is what was counted for it. When the same part
    was loaded again before the old one went, the numbers belong to the new one and stay."""
    if _OWNER.get(title) is owner:
        del _OWNER[title]
        for k in [k for k in list(_PLANNED) if k[0] in (title, f"{title}, TP")]:
            _PLANNED.pop(k, None)


def bind_loaded() -> None:
    """Every setting is final: bind what was loaded since the last call, and print the plan."""
    todo, _LOADED[:] = list(_LOADED), []
    for ref, title in todo:
        if (model := ref()) is not None:
            bind_model(model, title)


def bind_model(model, title: str | None = None) -> int:
    """Give every packed linear (qvb8, qvb8r) of `model` the functions that the plan chooses for its weight, for every
    dtype and row count. From then on bf16_gemm and run_dtype cannot change. Linears that the plan bound before loading
    are left as they are. title: print the plan. Returns how many were bound."""
    from qv_band.backends import device as qdev
    from qv_band.formats.qvb8.module import QVBandLinearV8
    from qv_band.formats.qvb8r.module import QVBandLinearV8R
    from qv_band.formats.qvbq.module import QVBQLinear
    groups, problems, todo, plain = {}, [], [], {}
    for name, m in model.named_modules():
        fmt = ("qvb8" if isinstance(m, QVBandLinearV8) else "qvb8r" if isinstance(m, QVBandLinearV8R)
               else "qvbq" if isinstance(m, QVBQLinear) else None)
        emb = _embedding_line(m)
        if emb is not None:                                    # packed embedding: one row decode per hardware, fixed at build
            plain[emb] = plain.get(emb, 0) + 1
            continue
        if type(m) in _PLAIN:                                  # not packed: its own forward, checked and counted
            line, why = _plain(qdev.HW, _PLAIN[type(m)], m.weight.dtype)
            problems += [f"{name}: {w}" for w in why]
            plain[line] = plain.get(line, 0) + 1
            continue
        if fmt is None or m.__dict__.get("_binding") is not None or (fmt == "qvb8" and m._buffers.get("nbits") is None):
            continue
        be = qdev.HW                           # what rests in host memory computes on the accelerator too
        if fmt == "qvb8":
            on = m.__dict__.get("_run_on") or m.ids.device
            be = open_backend(on) if torch.device(on).type in ("cuda", "xpu") else be
        kernels, facts = {"qvb8": be.linear_plan, "qvb8r": be.qvb8r_linear_plan, "qvbq": be.qvbq_linear_plan}[fmt](m)
        key = (be.caps.name, fmt, tuple(sorted(facts.items())))
        if key not in _CHOSEN:
            table, functions, text, wrong = KernelTable(kernels), {}, [], []
            for dt in DTYPES:
                k = KernelKey("linear", fmt, be.caps.name, dt)
                got, used, why = table.choose(OpSpec("linear", "linear", dt, dt, (), "w"), k,
                                              WeightInfo("w", fmt, (), 0, dict(facts)), ROWS)
                if got and next(u for u in used if u.name == got[-1].kernel).rows[1] is not None:
                    why = [*why, f"{k}: no kernel takes {ROWS} rows and more"]
                wrong += why
                if not why:
                    functions[dt] = table.functions(k, got, ROWS)
                    text.append(f"{dt} " + ", ".join(map(str, got)))
            if wrong:
                problems += [f"{name}: {w}" for w in wrong]
                continue
            _CHOSEN[key] = (functions, "; ".join(text))
        functions, text = _CHOSEN[key]
        todo.append((m, Binding(be.caps.name, facts, functions)))
        rd = getattr(m, "run_dtype", None)
        line = f"{fmt} on {be.caps.name}" + (f", fp32 inputs in {str(rd)[6:]}" if rd else "") + f": {text}"
        groups[line] = groups.get(line, 0) + 1
    if problems:
        raise PlanError(problems)
    for m, b in todo:
        m.plan(b)
    if title and todo:
        print(f"[plan] {title}: {len(todo)} packed linears bound by the plan", flush=True)
        for line, n in groups.items():
            print(f"  {n} x {line}", flush=True)
    if title and plain:
        print(f"[plan] {title}: {sum(plain.values())} plain layers: " + "; ".join(f"{n} x {l}" for l, n in plain.items()),
              flush=True)
    return len(todo)


def _embedding_line(m):
    """The plan line of a packed embedding (qvb8, qvb8r, qvbq), or None for any other module. Its row decode was fixed
    when it was built (Backend.bind_embedding); a hardware without one has already refused it there."""
    from qv_band.formats.qvb8.embedding import QVBandEmbeddingV8
    from qv_band.formats.qvb8r.module import QVBandEmbeddingV8R
    from qv_band.formats.qvbq.module import QVBQEmbedding
    fmt = {QVBandEmbeddingV8: "qvb8", QVBandEmbeddingV8R: "qvb8r", QVBQEmbedding: "qvbq"}.get(type(m))
    if fmt is None:
        return None
    fn = m.__dict__.get("_rows") or m.__dict__.get("_fwd")
    where = getattr(fn, "__module__", None) or "its own forward"
    return f"{fmt} embedding: {where}.{getattr(fn, '__qualname__', type(m).__name__)}" if fn else f"{fmt} embedding: {type(m).__name__}.forward"


_PLAIN = {torch.nn.Linear: "linear", torch.nn.Conv1d: "conv1d", torch.nn.Conv2d: "conv2d", torch.nn.Conv3d: "conv3d"}
_TORCH_DT = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}


@functools.lru_cache(maxsize=None)
def _plain(be, op, dtype) -> tuple[str, tuple]:
    """(plan line, problems) for a plain layer (op) whose weight has `dtype`, from the Backend's plain kernels."""
    dt = _TORCH_DT.get(dtype)
    if dt is None:
        return f"{op} {dtype} on {be.caps.name}: no kernel", (f"plain {op} of {dtype}: not in the kernel table",)
    k = KernelKey(op, "plain", be.caps.name, dt)
    got, _, why = KernelTable(be.plain_plan(op)).choose(OpSpec(op, op, dt, dt, (), "w"), k,
                                                             WeightInfo("w", "plain", (), 0, {}), ROWS)
    return f"{op} {dt} on {be.caps.name}: " + ", ".join(map(str, got)), tuple(why)


def bind_parts(title: str, part) -> int:
    """bind_model for a drafter, which is not a module: the packed linears in its attributes, lists and dicts. Call it
    when the drafter is complete (after a TP split). What it shares with the model is bound already."""
    found, todo, seen = [], [part], set()
    while todo:
        x = todo.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, torch.nn.Module):
            found.append(x)
        elif isinstance(x, dict):
            todo += x.values()
        elif isinstance(x, (list, tuple)):
            todo += x
        elif type(x).__module__.startswith("qv_band.decode."):
            todo += getattr(x, "__dict__", {}).values()
    return bind_model(torch.nn.ModuleList(found), title)


def note_planned(title: str, sizes: dict, there: dict | None = None, instead_of: str | None = None,
                 owner=None) -> None:
    """Count {device: bytes} for `title`; a warning where they do not fit. there: {device: bytes already on it}.
    instead_of: the title of a check that these numbers replace. owner: they go when this object goes."""
    if owner is not None:
        _owned(title, owner)
    if instead_of is not None:
        for k in [k for k in _PLANNED if k[0] == instead_of]:
            del _PLANNED[k]
    for dev, n in sizes.items():
        _PLANNED[title, str(dev)] = int(n)
        free, more = open_backend(dev).plan_memory(), n - (there or {}).get(dev, 0)
        if free is not None and more > free:
            print(f"[memory] may run out of memory, trying anyway: {title} needs {more / 2 ** 30:.2f} GiB more on {dev}, "
                  f"{free / 2 ** 30:.2f} GiB is free", flush=True)
    print(f"[plan] {title}: about " + ", ".join(f"{n / 2 ** 30:.2f} GiB on {d}" for d, n in sizes.items()), flush=True)


def held_bytes(*parts) -> dict:
    """{device: bytes} that the tensors of `parts` (modules, or drafters as bind_parts takes them) hold on accelerator
    cards, each storage once."""
    seen, out, todo = set(), {}, list(parts)
    mods = []
    while todo:
        x = todo.pop()
        if isinstance(x, torch.nn.Module):
            mods.append(x)
        elif isinstance(x, dict):
            todo += x.values()
        elif isinstance(x, (list, tuple)):
            todo += x
        elif type(x).__module__.startswith("qv_band.decode."):
            todo += getattr(x, "__dict__", {}).values()
    for m in mods:
        for t in [*m.parameters(), *m.buffers()]:
            if t.device.type not in ("cuda", "xpu") or t.untyped_storage().data_ptr() in seen:
                continue
            seen.add(t.untyped_storage().data_ptr())
            dev = str(open_backend(t.device).dev)
            out[dev] = out.get(dev, 0) + t.untyped_storage().nbytes()
    return out


def allocated_now() -> dict:
    """{device: bytes} that this process's tensors take on each accelerator card now."""
    from qv_band.backends import device as qdev
    return {f"{qdev.KIND}:{i}": qdev.allocated(i) for i in range(qdev.device_count())} if qdev.KIND in ("cuda", "xpu") else {}


def note_grown(title: str, before: dict) -> dict:
    """Count what was allocated since `before` (allocated_now()) for `title`: a part built from others (a drafter, which
    shares tensors with its model) is counted by what it added."""
    grown = {d: n - before.get(d, 0) for d, n in allocated_now().items() if n - before.get(d, 0) > 0}
    if grown:
        note_planned(title, grown, grown)
    return grown


def note_held(title: str, *parts, instead_of: str | None = None) -> dict:
    """Count what `parts` hold after loading (models without a pack, drafters, the plain weights of image and video
    components): note_planned with the loaded bytes. They go when the first part goes."""
    sizes = held_bytes(*parts)
    owner = next((p for p in parts if isinstance(p, torch.nn.Module)), None)
    if sizes:
        note_planned(title, sizes, sizes, instead_of=instead_of, owner=owner)
    return sizes


def plain_bytes(path: str, place, dtype) -> dict:
    """{device: bytes} of a .safetensors file's tensors, from its header. place(key): the device, or None when this
    process does not load that tensor. dtype: what floating tensors become (None: as stored)."""
    from safetensors import safe_open
    width = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2}
    out = {}
    with safe_open(path, "pt") as f:
        for key in f.keys():
            dev = place(key)
            if dev is None:
                continue
            t, n = f.get_slice(key), 1
            for s in t.get_shape():
                n *= s
            kind = t.get_dtype()
            size = torch.empty((), dtype=dtype).element_size() if dtype is not None and kind in ("F64", "F32", "F16", "BF16") \
                else width.get(kind, 1)
            out[dev] = out.get(dev, 0) + n * size
    return out


def check_experts(model: str, groups: dict, dtype: torch.dtype, max_rows: int = 256) -> dict:
    """The start check of routed MoE experts, before they are loaded. groups: {block: (device, {projection: [(path,
    manifest entry)]})}. Every projection's linear needs a kernel (one expert of each is planned from its header: they
    share shape and format). Prints how many blocks take the fused expert kernel and why the others run one GEMM per
    expert (as QVBandExpertsV8.fused_problem decides after loading: shapes and width from the manifest, the fp16 escape
    table). Returns {block: reason or None}."""
    from qv_band.formats.qvb8.escape_split import fp16_list_for
    name = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}[dtype]
    reasons, problems = {}, []
    for block, (dev, projs) in groups.items():
        projs = {p: es for p, es in projs.items() if es and format_of(es[0][0])}
        why = None
        for p, es in projs.items():
            shapes = {(e.get("Q"), e.get("P")) for _, e in es}
            if len(shapes) > 1:
                why = why or f"{p}: the experts have different shapes"
            if (es[0][1].get("P") or 0) % 8:
                why = why or f"{p}: width {es[0][1].get('P')} is not a multiple of 8"
            if any(e.get("restore") == "fp16+bf16" and fp16_list_for(f) is None for f, e in es):
                why = why or f"{p}: the pack has no fp16 escape table"
        reasons[block] = why
        if torch.device(dev).type in ("cuda", "xpu") and projs:
            try:
                plan_files(f"{model} experts", {f"{block}.{p}": es[0][0] for p, es in projs.items()}, name,
                           open_backend(dev), max_rows, 1 << 62)
            except PlanError as e:
                problems += e.problems
    if problems:
        raise PlanError(problems)
    if reasons:
        other = {}
        for b, r in reasons.items():
            if r:
                other.setdefault(r, []).append(b)
        print(f"[plan] {model}: experts of {len(reasons)} blocks, every kernel found; "
              f"{sum(r is None for r in reasons.values())} can take the fused expert kernel"
              + "".join(f"; {len(bs)} one GEMM per expert ({r})" for r, bs in other.items()), flush=True)
    return reasons


def check_shares(model: str, shares: dict, dtype: torch.dtype, device, tp, max_rows: int = 256, others=None) -> None:
    """The start check of one TP rank, before it loads a weight. shares: {name: (path, kind, ranges)}; ranges None: the
    whole linear. A share without a kernel stops EVERY rank, with the reasons of all of them. (Threads, one for each
    card, load one after another, so each checks its own shares.) others: {what: bytes} that also rests on the device.
    Too little memory only prints a warning. The linears are bound when all of them are loaded (bind_model)."""
    be, name = open_backend(device), {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}[dtype]
    files = {n: p for n, (p, _, ranges) in shares.items()
             if format_of(p) and (ranges is None or any(b > a for a, b in ranges))}
    cuts, wrong, plan = {n: shares[n][1:] for n in files if shares[n][2] is not None}, [], None
    if files and torch.device(device).type in ("cuda", "xpu"):
        try:
            plan, _ = plan_files(model, files, name, be, max_rows, cuts=cuts, others=others)
        except PlanError as e:
            wrong = list(e.problems)
    gather = getattr(tp, "gather_json", None)
    ranks = enumerate(gather(wrong)) if gather is not None and tp.world > 1 else [(tp.rank, wrong)]
    found = [f"rank {r}: {p}" for r, ps in ranks for p in ps]
    if found:
        raise PlanError(found)
    if plan is not None:
        need = sum(m.nbytes for m in plan.memory)
        _PLANNED[f"{model} (rank {tp.rank})", str(be.dev)] = need
        print(f"[plan] {model}, rank {tp.rank} of {tp.world}: {len(files)} shares of packed linears, every kernel found; "
              f"about {need / 2 ** 30:.2f} GiB on {be.dev}", flush=True)
        for w in plan.warnings:
            print(f"[memory] may run out of memory, trying anyway: rank {tp.rank}: {w}", flush=True)
    _end_of_check([] if plan is None else [plan])


def check_component(pack_dir: str, jobs: list, home, max_rows: int = 256, share=1.0) -> str:
    """The start check of a component that swap/replace_diffusers loads (image, video and embedding models): every
    packed linear must have a kernel for every dtype and row count on the hardware that computes it. jobs: [(name,
    path, device it rests on)]; "ref" and "disk" mean that it stays in its file. One that rests in host memory or in its
    file moves to `home` to compute (with TP: each card its share of it; `share` is one number for all, or a function
    name -> share). Memory is only printed, with
    a warning when the card has less than the linears' files need. The linears are bound by the plan once
    their loaders have set bf16_gemm and run_dtype (bind_loaded). Returns the title it counts them under."""
    full = lambda d: str(open_backend(d).dev) if torch.device(d).type in ("cuda", "xpu") else str(d)    # "cuda" -> "cuda:0"
    home, groups, rest = torch.device(full(home)), {}, {}
    for name, path, dev in jobs:
        dev = dev if str(dev) in ("ref", "disk") else full(dev)
        stays = {"cpu": "host memory", "ref": "disk", "disk": "disk"}.get(str(dev))
        part = share(name) if callable(share) else share
        rest.setdefault(stays or str(dev), []).append(int(os.path.getsize(path) * (1.0 if stays else part)))
        on = home if stays else torch.device(dev)
        if format_of(path) and on.type in ("cuda", "xpu"):
            groups.setdefault(str(on), {})[name] = path
    title, problems = "/".join(os.path.normpath(pack_dir).split(os.sep)[-2:]), []
    for dev, files in groups.items():
        try:
            plan_files(title, files, "any", open_backend(dev), max_rows, 1 << 62)
        except PlanError as e:
            problems += e.problems
    if problems:
        raise PlanError(problems)
    _PLANNED.update({(title, d): sum(sizes) for d, sizes in rest.items() if d not in ("host memory", "disk")})
    gib = lambda n: f"{n / 2 ** 30:.2f} GiB"
    print(f"[plan] {title}: {len(jobs)} packed linears, every kernel found; "
          + ", ".join(f"{len(s)} {'in' if d == 'host memory' else 'on'} {d} ({gib(sum(s))})" for d, s in rest.items()),
          flush=True)
    for dev, sizes in rest.items():
        free = open_backend(dev).plan_memory() if dev not in ("host memory", "disk") else None
        if free is not None and sum(sizes) > free:
            print(f"[memory] may run out of memory, trying anyway: {title} needs {gib(sum(sizes))} on {dev} for its "
                  f"linears, {gib(free)} is free", flush=True)
    return title


def local_memory() -> list[dict]:
    """device_memory() of this process alone."""
    from qv_band.backends import memory_report
    planned = planned_bytes()
    return [{**d, "planned_gb": round(planned.get(d["device"], 0) / 1e9, 2)} for d in memory_report()]


_REMOTE: list = []          # weak references to stage clients that report the devices of a stage on another machine


def add_remote_memory(method) -> None:
    """method(): [device dicts] of a stage this process uses on another machine (its memory message); kept weakly."""
    _REMOTE.append(weakref.WeakMethod(method))


def device_memory() -> list[dict]:
    """For a server's /health: backends.memory_report() and planned_gb, what the start checks counted on each device
    (planned_bytes). In a service of several TP processes: the devices of all of them, with the rank and how old the
    report is (age_s; another rank reports every few seconds). Stages on other machines (LLM and image stages) add
    theirs, marked with "stage"; one that is busy gives its last report."""
    from qv_band.parallel import guard
    g = guard.current()
    out = local_memory() if g is None else g.all_ranks(local_memory())
    for ref in list(_REMOTE):
        method = ref()
        if method is None:
            _REMOTE.remove(ref)
            continue
        try:
            out += method()
        except Exception as e:                       # noqa: BLE001 - a lost stage is reported, /health still answers
            out.append({"stage": getattr(method.__self__, "addr", "?"), "error": f"{type(e).__name__}: {e}"[:200]})
    return out


def _tp_cut(component_dir: str, world: int):
    """Names of the linears that DiT TP (run/tp_dit._plan) cuts in this component, found on an empty skeleton built
    from its config (nothing is loaded); None when the component is not a diffusers transformer."""
    import json
    cfg = os.path.join(component_dir, "config.json")
    if not os.path.isfile(cfg):
        return None
    cls_name = json.load(open(cfg)).get("_class_name", "")
    if "Transformer" not in cls_name:
        return None
    try:
        import diffusers
        from accelerate import init_empty_weights
        from qv_band.run.tp_dit import _get, _plan
        cls = getattr(diffusers, cls_name)
        with init_empty_weights():
            tr = cls.from_config(cls.load_config(component_dir))
        todo, _ = _plan(tr, world)
    except Exception as e:                                # an unknown class: the even share, said so
        print(f"[plan] {os.path.basename(component_dir)}: TP cut not modelled ({type(e).__name__}: {e})", flush=True)
        return None
    names = {id(m): n for n, m in tr.named_modules()}
    out = set()
    for parent, key, kind, _ in todo:
        if kind == "norm_across":
            continue
        m = _get(parent, key)
        if id(m) in names:
            out.add(names[id(m)])
    return out


def describe_pack(pack: str, device="cuda:0", max_rows: int = 256, devices=None, weights: str = "card") -> list[str]:
    """The start check of every packed component of an image, video or embedding pack (folders with a manifest.json),
    without loading or building anything: kernels for every linear on every card that computes, and the memory of its
    linears. devices: the cards of a TP group (default [device]). With TP, the transformer's linears that DiT TP cuts
    hold a 1/n share on each card and the others are whole on each card (found from an empty skeleton of its config);
    the other components (text encoder, VAE) rest on the first card. weights: "card" (resident), "host" or "disk"
    (streamed: they rest there and each block visits the card). Problems of all components are raised together.
    Returns the titles it checked."""
    import json
    devices = list(devices or [device])
    rest = {"card": None, "host": "cpu", "disk": "disk"}[weights]
    titles, problems = [], []
    for c in sorted(os.listdir(pack)):
        man = os.path.join(pack, c, "manifest.json")
        if not os.path.isfile(man):
            continue
        with open(man) as f:
            tensors = json.load(f).get("tensors", {})
        cut = _tp_cut(os.path.join(pack, c), len(devices)) if len(devices) > 1 else None
        cards = devices if cut is not None else devices[:1]
        share = (lambda name: 1.0 / len(cards) if name in cut else 1.0) if cut is not None else 1.0
        for d in cards:
            jobs = [(k.removesuffix(".weight"), os.path.join(pack, c, v["pack"]), rest or d)
                    for k, v in tensors.items() if isinstance(v, dict) and v.get("pack")]
            try:
                t = check_component(os.path.join(pack, c), jobs, d, max_rows, share=share)
            except PlanError as e:
                problems += e.problems
                continue
            if t not in titles:
                titles.append(t)
    if problems:
        raise PlanError(problems)
    if not titles:
        raise SystemExit(f"{pack}: no component with a manifest.json (a language model pack: serve llm PACK --describe)")
    return titles


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pack")
    ap.add_argument("--dtype", required=True, choices=("fp16", "bf16", "fp32"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-rows", type=int, default=256)
    a = ap.parse_args()
    print(plan_linears(a.pack, a.dtype, a.device, a.max_rows)[0].describe())


if __name__ == "__main__":
    main()
