"""Tensor parallel (TP) for diffusion transformers (DiT) -- several cards of ONE machine, inside ONE process.

Why in one process: an image / video server is one process (text encoder, scheduler, VAE, job queue). Only the
transformer is worth splitting, so only the transformer is: every card gets its own copy of it in which the big
linears hold that card's share (Megatron layout) and everything small (norms, modulation, embedders) is whole.

    attention   to_q / to_k / to_v (+ add_q/k/v_proj)  column split by heads     -> attn.heads = heads / cards
                to_out.0 (+ to_add_out)                  row split, then all-reduce
    feed-forward  w1, w3  |  net.0.proj (GELU, GEGLU)   column split
                  w2      |  net.2                       row split, then all-reduce

A forward call runs the whole transformer forward on every card at once (one Python thread per card, the same
inputs); the row-split linears meet in an all-reduce (a thread barrier and a card-to-card copy). Every card sums the
partial results in the same order, so all cards hold bit-identical activations; card 0's output is returned. The
attention code, RoPE, masks, fused kernels: unchanged -- they see fewer heads, that is all. Norms over ALL heads
(Wan's qk-norm "across heads") are replaced by a split version that all-reduces the sum of squares.

The result is the same computation up to floating-point summation order (each output-projection sum is split into
per-card partial sums); it is not bit-identical to the one-card forward.

    from qv_band.run.tp_dit import enable_tp
    enable_tp(pipe.transformer, ["cuda:0", "cuda:1"])        # QVB8 / QVB8R / dense nn.Linear
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import copy
import os
import threading
import time
import types

import torch
from torch import nn

from qv_band.formats.qvb8.module import QVBandLinearV8
from qv_band.formats.qvb8r.module import QVBandLinearV8R
from qv_band.parallel.share import column, cut, row
from qv_band.parallel.threads import Hub, ThreadTP, xcopy

DEBUG = os.environ.get("QV_TP_DIT_DEBUG") == "1"
COL_ATTN = ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj")
ROW_ATTN = (("to_out", 0), ("to_add_out", None))


class SplitRMSNorm(nn.Module):
    """RMSNorm over a dimension split across the cards (qk-norm across all heads): the sum of squares is all-reduced."""

    def __init__(self, norm, c0, c1, full, tp, device):
        super().__init__()
        self.tp, self.full = tp, full
        self.eps = getattr(norm, "eps", None) or getattr(norm, "variance_epsilon", 1e-6)
        w = getattr(norm, "weight", None)
        self.weight = None if w is None else nn.Parameter(xcopy(w.detach()[c0:c1].contiguous(), device), requires_grad=False)

    def forward(self, x):
        xf = x.float()
        ss = self.tp.all_reduce(xf.pow(2).sum(-1, keepdim=True))
        y = xf * torch.rsqrt(ss / self.full + self.eps)
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


def _plan(tr, world):
    """[(parent module, attribute or index, kind, args)] for every linear to split, and the attention modules."""
    todo, attns = [], []
    for name, m in tr.named_modules():
        heads = getattr(m, "heads", None)
        if isinstance(heads, int) and hasattr(m, "to_q") and hasattr(m, "to_out"):
            hd = m.to_q.out_features // heads
            attns.append((name, m, heads, hd))
            for a in COL_ATTN:
                lin = getattr(m, a, None)
                if lin is not None:
                    if lin.out_features % hd:
                        raise ValueError(f"tp_dit: {name}.{a}: {lin.out_features} rows are not whole heads of {hd}")
                    todo.append((m, a, "col_heads", hd))
            for a, i in ROW_ATTN:
                lin = getattr(m, a, None)
                if lin is not None and i is not None:
                    lin = lin[i]
                if lin is not None:
                    todo.append((m, (a, i), "row_heads", hd))
            for a in ("norm_q", "norm_k", "norm_added_q", "norm_added_k"):
                nm = getattr(m, a, None)
                w = getattr(nm, "weight", None)
                if w is not None and w.numel() == m.to_q.out_features and w.numel() != hd:
                    todo.append((m, a, "norm_across", hd))
            continue
        cls = type(m).__name__
        if cls == "FeedForward" and hasattr(m, "w1") and hasattr(m, "w2"):          # SwiGLU (Z-Image)
            todo += [(m, "w1", "col", None), (m, "w3", "col", None), (m, "w2", "row", None)]
        elif cls == "FeedForward" and hasattr(m, "net"):                            # diffusers FeedForward
            act = m.net[0]
            if type(act).__name__ in ("GEGLU", "SwiGLU"):
                todo.append((act, "proj", "col_geglu", None))
            elif hasattr(act, "proj"):
                todo.append((act, "proj", "col", None))
            else:
                continue
            last = [i for i, x in enumerate(m.net) if hasattr(x, "in_features")][-1]
            todo.append((m.net, last, "row", None))
    # every other BIG linear (Qwen-Image's per-block modulation: 3072 -> 18432): its output rows split, then gathered
    # (exact -- no sum is split), so its weights are not held whole on every card
    big = int(os.environ.get("QV_TP_DIT_GATHER_MIN", str(16 << 20)))
    planned = {id(_get(p, k)) for p, k, _, _ in todo}
    names = dict(tr.named_modules())
    for name, m in names.items():
        if id(m) in planned or "." not in name:
            continue
        if not (isinstance(m, QVBandLinearV8) or isinstance(m, QVBandLinearV8R) or type(m) is nn.Linear):
            continue
        if m.in_features * m.out_features < big or m.out_features % (128 * world):
            continue
        pname, _, leaf = name.rpartition(".")
        parent = names[pname]
        key = int(leaf) if leaf.isdigit() and isinstance(parent, (nn.Sequential, nn.ModuleList)) else leaf
        todo.append((parent, key, "col_gather", None))
    return todo, attns


def _carry_lora(src, share, kind, ranges_or_cols, device):
    """LoRA adapters (lora_addon: src.lora_adapters + a forward hook) onto the share's local linear. Column share: B's
    rows; row share: A's columns (each card's delta is then a partial sum, completed by the all-reduce)."""
    ads = getattr(src, "lora_adapters", None)
    if not ads:
        return
    local = getattr(share, "local", share)
    new = nn.ModuleDict()
    for name, ad in ads.items():
        a = nn.Module()
        a.scale = ad.scale
        if kind == "col":
            a.A = replicate(ad.A, device)
            a.B = cut(ad.B, device, rows=ranges_or_cols)
        else:
            a.A = cut(ad.A, device, cols=ranges_or_cols)
            a.B = replicate(ad.B, device)
        new[name] = a
    local.lora_adapters = new
    for h in src._forward_hooks.values():
        local.register_forward_hook(h)


def _get(parent, key):
    if isinstance(key, tuple):
        a, i = key
        x = getattr(parent, a)
        return x if i is None else x[i]
    if isinstance(key, int):
        return parent[key]
    return getattr(parent, key)


def _set(parent, key, v):
    if isinstance(key, tuple):
        a, i = key
        if i is None:
            setattr(parent, a, v)
        else:
            getattr(parent, a)[i] = v
    elif isinstance(key, int):
        parent[key] = v
    else:
        setattr(parent, key, v)


def _shard(lin_or_norm, kind, hd, tp, device, unit=128):
    sh, how = _shard0(lin_or_norm, kind, hd, tp, device, unit)
    if how is not None:                      # LoRA add-ons are small: a share kept off the card holds them in host RAM
        _carry_lora(lin_or_norm, sh, *how, "cpu" if device == "ref" else device)
    return sh


def share_ranges(lin, kind, hd, tp, unit=128):
    """("col", output row ranges) or ("row", [(c0, c1)]) of this rank's share of a linear; None for a norm."""
    if kind == "col_gather":
        return "col", [tp.split(lin.out_features, unit)]
    if kind == "col_geglu":                                     # [value | gate] halves: the same share of each
        h = lin.out_features // 2
        a, b = tp.split(h, unit)
        return "col", [(a, b), (h + a, h + b)]
    if kind in ("col_heads", "col"):
        return "col", [tp.split(lin.out_features, hd if kind == "col_heads" else unit)]
    if kind in ("row_heads", "row"):
        return "row", [tp.split(lin.in_features, hd if kind == "row_heads" else unit)]
    return None


def _shard0(lin_or_norm, kind, hd, tp, device, unit=128):
    """-> (share, (\"col\", row ranges) | (\"row\", (c0, c1)) | None)"""
    if kind in ("col_gather", "col_heads", "col", "col_geglu"):
        _, rg = share_ranges(lin_or_norm, kind, hd, tp, unit)
        return column(lin_or_norm, rg, tp, device, gather=kind == "col_gather"), ("col", rg)
    if kind in ("row_heads", "row"):
        (c0, c1), = share_ranges(lin_or_norm, kind, hd, tp, unit)[1]
        return row(lin_or_norm, (c0, c1), tp, device), ("row", (c0, c1))
    if kind == "norm_across":
        full = lin_or_norm.weight.numel()
        c0, c1 = tp.split(full, hd)
        return SplitRMSNorm(lin_or_norm, c0, c1, full, tp, device), None
    raise ValueError(kind)


def _copy_flags(src, dst):
    """Per-linear switches set after loading (bf16 GEMM, ...) carried over to a share of that linear."""
    inner = getattr(dst, "local", dst)
    for k in ("bf16_gemm", "run_dtype"):
        if hasattr(src, k):
            setattr(inner, k, getattr(src, k))


def _move_loose(rep, dev):
    """Tensors a module keeps as plain attributes (caches, RoPE tables; also inside helper objects) -- .to() does
    not move those."""
    seen = set()

    def mv(obj, depth=0):
        if depth > 2 or id(obj) in seen:
            return
        seen.add(id(obj))
        d = getattr(obj, "__dict__", None)
        if d is None:
            return
        for k, v in list(d.items()):
            if k in ("_parameters", "_buffers", "_modules", "tp", "hub"):
                continue
            if torch.is_tensor(v) and v.device != torch.device(dev) and v.numel() > 1:
                d[k] = xcopy(v, dev)
            elif isinstance(v, (list, tuple)) and v and all(torch.is_tensor(t) for t in v):
                d[k] = type(v)(xcopy(t, dev) for t in v)
            elif isinstance(v, dict) and v and all(torch.is_tensor(t) for t in v.values()):
                d[k] = {kk: xcopy(t, dev) for kk, t in v.items()}
            elif not isinstance(v, (nn.Module, ThreadTP, Hub, type, types.FunctionType, types.MethodType,
                                    types.BuiltinFunctionType)) and hasattr(v, "__dict__"):
                mv(v, depth + 1)

    for m in rep.modules():
        mv(m)


def _tree_to(x, dev):
    if torch.is_tensor(x):
        return xcopy(x, dev)
    if isinstance(x, (list, tuple)):
        t = [_tree_to(v, dev) for v in x]
        return type(x)(t) if not hasattr(x, "_fields") else type(x)(*t)
    if isinstance(x, dict):
        return {k: _tree_to(v, dev) for k, v in x.items()}
    return x


def replicate(tr, device, memo=None):
    """A copy of module `tr` on `device`, built without a second copy on tr's card: every parameter / buffer is moved
    first (deepcopy then reuses the moved tensors); `memo` may already map modules to ready-made replacements."""
    memo = {} if memo is None else memo
    skip = set()
    for m in memo.values():
        if isinstance(m, nn.Module):
            skip.update(id(t) for t in m.parameters())
            skip.update(id(t) for t in m.buffers())
    covered = set()                 # every module INSIDE a ready-made replacement (its card-0 share's children too)
    for m in tr.modules():
        if id(m) in memo:
            covered.update(id(c) for c in m.modules())
    for m in tr.modules():
        if id(m) in covered:
            continue
        for k, p in m._parameters.items():
            if p is not None and id(p) not in memo:
                memo[id(p)] = nn.Parameter(xcopy(p.detach(), device), requires_grad=p.requires_grad)
        for k, b in m._buffers.items():
            if b is not None and id(b) not in memo:
                memo[id(b)] = xcopy(b, device)
    saved = []
    if "forward" in tr.__dict__:    # the top module's instance forward (TP / counters / CFG wrappers): never copied
        saved.append((tr, "forward", tr.__dict__.pop("forward")))
    for m in tr.modules():          # instance-level wrappers and the parallel bookkeeping are not copied
        f = m.__dict__.get("forward")
        if isinstance(f, (TPDiT, CFGParallel)) or getattr(f, "__self__", None).__class__.__name__ in (
                "CFGBatch", "PairBatch", "S2VPairBatch", "CFGParallel"):
            saved.append((m, "forward", m.__dict__.pop("forward")))
        for k in ("_tp_dit", "_cfg_par_rep", "_cfg_par_dev", "_cfg_batch"):
            if k in m.__dict__:
                saved.append((m, k, m.__dict__.pop(k)))
    try:
        rep = copy.deepcopy(tr, memo)
        from qv_band.backends import run_on
        from qv_band.run.start_plan import bind_model
        run_on(rep, device)                    # the copy took the source's binding
        bind_model(rep)                        # its settings are those of the source: final
    finally:
        for m, k, v in saved:
            m.__dict__[k] = v
    _rebind_closures(rep, memo)
    _move_loose(rep, device)
    return rep


def _copy_cell(c, memo):
    """A closure cell's value for the copy: modules / tensors map to the copies; what cannot be copied (locks, counters,
    threads -- bookkeeping shared by every card's forward) is shared as it is."""
    try:
        v = c.cell_contents
    except ValueError:                       # an empty cell
        return None
    try:
        return copy.deepcopy(v, memo)
    except (TypeError, copy.Error):
        return v


def _rebind_closures(rep, memo):
    """Functions stored on a module (patched forwards: `emb.forward = forward` closing over the ORIGINAL module's
    bound method) are not copied by deepcopy; rebuild them with their closure cells pointing at the copies."""
    import types
    for m in rep.modules():
        for k, f in list(vars(m).items()):
            if isinstance(f, types.FunctionType) and f.__closure__:
                cells = tuple(types.CellType(_copy_cell(c, memo)) for c in f.__closure__)
                g = types.FunctionType(f.__code__, f.__globals__, f.__name__, f.__defaults__, cells)
                g.__kwdefaults__ = f.__kwdefaults__
                setattr(m, k, g)


class CFGParallel:
    """Classifier-free guidance on two cards (data parallel inside one job): a whole copy of the transformer on a
    second card runs the conditional forward while card 0 runs the unconditional one -- one hand-over per step
    (the cond result), instead of TP's two all-reduces per block. The result is the same as running the two
    forwards one after the other on card 0 (the same kernels on the same kind of card).

    The pipeline calls transformer(cond) and then transformer(uncond), and reads the cond result only after the
    uncond call (the same pattern cfg_batch relies on): the cond call starts the copy's forward in a thread and returns
    a placeholder, the uncond call runs on card 0, then the cond result is copied into the placeholder. Installed per
    request by cfg_batch_scope (only while CFG is really on)."""

    def __init__(self, rep, device, orig):
        self.rep, self.dev, self.orig = rep, torch.device(device), orig
        self.rep_fwd = rep.forward
        self.pending = None
        self.batched = 0

    @staticmethod
    def _placeholder(args, kw):
        x = kw.get("hidden_states")
        if x is None and args:
            x = args[0]
        if isinstance(x, list) and len(x) == 1 and torch.is_tensor(x[0]):
            return [torch.empty_like(x[0])], "list"
        if torch.is_tensor(x) and not kw.get("return_dict", True):
            return (torch.empty_like(x),), "tuple"
        return None, None

    def _start(self, args, kw):
        box = {}
        grad, inf = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
        src = qdev.current_stream()
        src.synchronize()                                      # the inputs are complete before the copy reads them

        def run():
            try:
                qdev.set_device(self.dev)
                with torch.inference_mode(inf), torch.set_grad_enabled(grad):
                    a, k = _tree_to(args, self.dev), _tree_to(kw, self.dev)
                    box["out"] = self.rep_fwd(*a, **k)
                    qdev.current_stream(self.dev).synchronize()
            except BaseException as e:                         # noqa: BLE001
                box["err"] = e

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t, box

    def _finish(self):
        if self.pending is None:
            return
        (t, box), ph, kind = self.pending
        self.pending = None
        t.join()
        if "err" in box:
            raise box["err"]
        out = box["out"]
        src = out[0] if kind == "list" else out[0]
        ph[0].copy_(xcopy(src, ph[0].device))

    def forward(self, *args, **kw):
        ph, kind = self._placeholder(args, kw)
        if ph is None:
            self._finish()
            return self.orig(*args, **kw)
        if self.pending is None:                               # cond call: start it on the other card
            self.pending = (self._start(args, kw), ph, kind)
            return ph
        try:                                                   # uncond call: here, at the same time
            out = self.orig(*args, **kw)
        finally:
            self._finish()
        self.batched += 1
        return out

    __call__ = forward


def enable_cfg_parallel(tr, device, verbose=True):
    """CFG parallel for transformer `tr`: a whole copy on `device`, made at its first use (after the loader's last patch
    of `tr`); cfg_batch_scope uses it while CFG is on."""
    tr._cfg_par_dev = (str(device), verbose)
    return tr


def cfg_parallel_copy(tr):
    """(copy, device) for CFG parallel, or None when tr has none. The copy is made once, at the first CFG request."""
    rep = tr.__dict__.get("_cfg_par_rep")
    if rep is not None:
        return rep
    d = tr.__dict__.get("_cfg_par_dev")
    if d is None:
        return None
    device, verbose = d
    r = replicate(tr, device)
    qdev.empty_cache()
    tr._cfg_par_rep = (r, device)
    if verbose:
        n = sum(t.numel() * t.element_size() for t in list(r.parameters()) + list(r.buffers()))
        print(f"[cfg-parallel] {type(tr).__name__}: a copy on {device} ({n / 1e9:.2f} GB)", flush=True)
    return tr._cfg_par_rep


def _bytes(mods):
    """Bytes the modules take on a card (a table still in its file, "disk" mode: its file size)."""
    seen, n = set(), 0
    for top in mods:
        for m in top.modules():
            if getattr(m, "on_disk", False) and getattr(m, "path", None) and id(m) not in seen:
                seen.add(id(m)); n += os.path.getsize(m.path)
            for t in list(m._parameters.values()) + list(m._buffers.values()):
                if t is not None and id(t) not in seen:
                    seen.add(id(t)); n += t.numel() * t.element_size()
    return n


def _load_disk_left(tr, device):
    """Tables loaded header-only ("disk") that were not split: load them whole on `device` (same flags, same bias)."""
    from qv_band.formats.qvb8r.module import QVBandLinearV8R
    for name, m in list(tr.named_modules()):
        for k, c in list(m._modules.items()):
            if isinstance(c, QVBandLinearV8R) and c.on_disk:
                full = QVBandLinearV8R.from_packfile(c.path, device=str(device),
                                                     bias=None if c.bias is None else c.bias.detach())
                _copy_flags(c, full)
                m._modules[k] = full


def _card_weights(tr, devices, todo=()):
    """Share of the split weights per card. QV_TP_DIT_WEIGHTS='1,2'; default: even when the cards have about the same free
    memory, else in proportion to what each card has free less an activation reserve (QV_TP_DIT_RESERVE_GB, default 3):
    card 0 usually also holds the text encoder and the VAE. Cards >= 1 also get their own copy of every part that is not
    split (norms, embeddings, small linears) at the first call: that is taken off their free memory first."""
    w = os.environ.get("QV_TP_DIT_WEIGHTS")
    if w:
        return [float(x) for x in w.split(",")]
    res = float(os.environ.get("QV_TP_DIT_RESERVE_GB", "3")) * 1e9
    split = _bytes(_get(p, k) for p, k, _, _ in todo)
    rest = max(0, _bytes([tr]) - split)                       # what every other card copies whole
    free = []
    for i, d in enumerate(devices):
        d = torch.device(d)
        if d.type != "cuda":
            return None
        free.append(max(1e9, qdev.memory(d)[0] - res - (rest if i else 0)))
    if DEBUG:
        print(f"[tp-dit] split weights {split / 1e9:.1f} GB, unsplit copy per extra card {rest / 1e9:.1f} GB", flush=True)
    if len(set(str(d) for d in devices)) < len(devices) or max(free) < 1.15 * min(free):
        return None
    return free


def _fwd_for(orig, tr, rep):
    """The forward TP saved for card 0 (tr's own, before any wrapper went on top), rebound to card r's copy."""
    if getattr(orig, "__self__", None) is tr:
        return orig.__func__.__get__(rep)
    return rep.forward


def _set_heads(attn, heads, hd):
    """This card's head count, and every width derived from it that attention code reads (diffusers Qwen-Image:
    head_dim = attn.inner_dim // attn.heads)."""
    attn.heads = heads
    for k in ("inner_dim", "inner_kv_dim"):
        if isinstance(getattr(attn, k, None), int):
            setattr(attn, k, heads * hd)


class TPDiT:
    """Installed as transformer.forward: runs every card's copy at once, returns card 0's output."""

    def __init__(self, tr, devices, verbose=True):
        world = len(devices)
        self.hub = Hub(devices)
        todo, attns = _plan(tr, world)
        self.weights = _card_weights(tr, devices, todo)
        self.tps = [ThreadTP(self.hub, r, self.weights) for r in range(world)]
        self._note_planned(tr, devices, todo)
        self._check_shares(tr, devices, todo)
        # every card's share of every split module, built straight on its card; card 0's replace the originals in tr
        # (the full weights go). The other cards' copies of the transformer are made at the first call (_build): by
        # then the loader has applied its last patches to tr (fused kernels, GEMM switches), and the copies take them.
        self.memos = [None] + [{} for _ in range(1, world)]
        dbg = DEBUG
        if dbg:
            print(f"[tp-dit] weights {self.weights}; free " +
                  ", ".join(f"{d}: {qdev.memory(torch.device(d))[0] / 1e9:.1f} GB" for d in devices), flush=True)
        from qv_band.run.weight_load import load_parallel as run_parallel, warm, workers
        warm(devices)

        def shards(item):                                       # every card's share of one module (QVB8R: cut in place)
            parent, key, kind, hd = item
            m = _get(parent, key)
            out = []
            for r in range(world):
                sh = _shard(m, kind, hd, self.tps[r], devices[r])
                _copy_flags(m, sh)
                out.append(sh)
            return out
        t0 = time.time()
        built = run_parallel(shards, todo)                      # QV_LOAD_WORKERS threads, results in order
        for (parent, key, kind, hd), shs in zip(todo, built):
            for r in range(1, world):
                self.memos[r][id(shs[0])] = shs[r]
            _set(parent, key, shs[0])
        del built
        if dbg:
            print(f"[tp-dit] shares built in {time.time() - t0:.0f}s on {workers()} threads: " + ", ".join(
                f"{d} {qdev.allocated(torch.device(d)) / 1e9:.1f} GB" for d in devices), flush=True)
        _load_disk_left(tr, devices[0])
        self.heads = {name: [self.tps[r].split(heads * hd, hd) for r in range(world)] for name, m, heads, hd in attns}
        self.heads = {name: [(b - a) // hd for a, b in v] for (name, v), (_, _, _, hd) in zip(self.heads.items(), attns)}
        self.hds = {name: hd for name, m, heads, hd in attns}
        for name, m, heads, hd in attns:
            _set_heads(m, self.heads[name][0], hd)
        self.tr, self.reps, self.fwds = tr, None, None
        d0 = torch.device(devices[0])
        if any(t.device != d0 for t in list(tr.parameters()) + list(tr.buffers())):
            for m in tr.modules():                              # what is still in host RAM / elsewhere -> card 0
                for k, p in list(m._parameters.items()):
                    if p is not None and p.device != d0:
                        m._parameters[k] = nn.Parameter(xcopy(p.detach(), d0), requires_grad=p.requires_grad)
                for k, b in list(m._buffers.items()):
                    if b is not None and b.device != d0:
                        m._buffers[k] = xcopy(b, d0)
            from qv_band.backends import run_on
            run_on(tr, d0)                                      # buffers replaced directly: bind to card 0
            _move_loose(tr, d0)
        self.devs = self.hub.devs
        self.n_split = len(todo)
        qdev.empty_cache()
        if verbose:
            h0 = next(iter(self.heads.values()), [])
            print(f"[tp-dit] {type(tr).__name__}: {len(todo)} modules split over {devices} "
                  f"({len(attns)} attentions, heads per card {h0}), all-reduce "
                  f"{'through host memory' if self.hub.via_host else 'card to card'}", flush=True)

    def _check_shares(self, tr, devices, todo):
        """Before any share is cut: every card's share of every packed linear has a kernel on that card (planned from
        the linear's file header, as the LLM TP loader does). All problems of all cards stop the start together."""
        from qv_band.core import PlanError
        from qv_band.run.start_plan import format_of, open_backend, plan_files
        title = tr.__dict__.get("_qv_plan_title") or type(tr).__name__
        problems, n = [], 0
        for r, dev in enumerate(devices):
            if torch.device(dev).type not in ("cuda", "xpu"):
                continue
            files, cuts = {}, {}
            for i, (parent, key, kind, hd) in enumerate(todo):
                m = _get(parent, key)
                path = m.__dict__.get("_qv_file") or getattr(m, "path", None)
                got = share_ranges(m, kind, hd, self.tps[r]) if path and format_of(path) else None
                if got is not None:
                    files[f"{i}:{key}"], cuts[f"{i}:{key}"] = path, got
            if files:
                n = max(n, len(files))
                try:
                    plan_files(f"{title}, card {r}", files, "any", open_backend(dev), 256, 1 << 62, cuts=cuts)
                except PlanError as e:
                    problems += [f"card {r} ({dev}): {p}" for p in e.problems]
        if problems:
            raise PlanError(problems)
        if n:
            print(f"[plan] {title}, TP: {n} shares of packed linears on each of {len(devices)} cards, every kernel found",
                  flush=True)

    def _note_planned(self, tr, devices, todo):
        """What each card will hold: its share of the split weights and a whole copy of the others."""
        from qv_band.backends import start
        from qv_band.run.start_plan import note_planned
        start(devices)
        split, whole = _bytes(_get(p, k) for p, k, _, _ in todo), _bytes([tr])
        w = self.weights or [1] * len(devices)
        sizes, there = {}, {}
        for d, x in zip(map(str, devices), w):
            sizes[d] = sizes.get(d, 0) + split * x / sum(w) + whole - split
        for t in {id(t): t for t in (*tr.parameters(), *tr.buffers())}.values():
            there[str(t.device)] = there.get(str(t.device), 0) + t.numel() * t.element_size()
        old = tr.__dict__.get("_qv_plan_title")
        note_planned(f"{old or type(tr).__name__}, TP", sizes, there, instead_of=old)

    def _build(self):
        if DEBUG:
            print("[tp-dit] at first forward: " + ", ".join(
                f"{d} alloc {qdev.allocated(d) / 1e9:.2f} GB, free {qdev.memory(d)[0] / 1e9:.2f} GB"
                for d in self.devs), flush=True)
        reps = [self.tr]
        for r in range(1, len(self.devs)):
            if DEBUG:
                inshare = {id(x) for sh in self.memos[r] for x in ()}
                split_ids = set()
                for m in self.tr.modules():
                    if id(m) in self.memos[r]:
                        split_ids |= {id(x) for x in list(m.parameters()) + list(m.buffers())}
                rest, seen = {}, set()
                for n, t in list(self.tr.named_parameters()) + list(self.tr.named_buffers()):
                    if t is None or id(t) in split_ids or id(t) in seen:
                        continue
                    seen.add(id(t))
                    key = ".".join(x for x in n.split(".") if not x.isdigit())
                    rest[key] = rest.get(key, 0) + t.numel() * t.element_size()
                top = sorted(rest.items(), key=lambda kv: -kv[1])[:10]
                print(f"[tp-dit] unsplit to copy: {sum(rest.values()) / 1e9:.2f} GB: "
                      f"{[(k, round(v / 1e6)) for k, v in top]}", flush=True)
                hits = []
                for mn, mm in self.tr.named_modules():
                    for k, v in mm.__dict__.items():
                        if k in ("_parameters", "_buffers", "_modules") or k.startswith("__"):
                            continue
                        vals = v if isinstance(v, (list, tuple)) else list(v.values()) if isinstance(v, dict) else [v]
                        for x in vals:
                            if isinstance(x, nn.Module) and id(x) not in self.memos[r]:
                                hits.append((_bytes([x]), f"{mn}.{k}:{type(x).__name__}"))
                            elif isinstance(x, torch.Tensor) and x.numel() > 1:
                                hits.append((x.numel() * x.element_size(), f"{mn}.{k}:tensor"))
                hits.sort(reverse=True)
                print(f"[tp-dit] attrs outside the module tree: {sum(b for b, _ in hits) / 1e9:.2f} GB: "
                      f"{[(n, round(b / 1e6)) for b, n in hits[:8]]}", flush=True)
            rep = replicate(self.tr, self.devs[r], self.memos[r])
            for name, hs in self.heads.items():
                _set_heads(rep.get_submodule(name), hs[r], self.hds[name])
            reps.append(rep)
            self.memos[r] = None
        qdev.empty_cache()
        self.reps = reps
        self.fwds = [self.orig0] + [_fwd_for(self.orig0, self.tr, rep) for rep in reps[1:]]

    def __call__(self, *args, **kw):
        if self.reps is None:
            self._build()
        from qv_band.parallel.threads import run_on_cards
        return run_on_cards(self.fwds, self.devs, self.hub, args, kw)


def enable_tp(tr, devices, verbose=True) -> TPDiT:
    """Split `tr` (a diffusers transformer, already on devices[0]) over `devices`. Idempotent."""
    if getattr(tr, "_tp_dit", None) is not None:
        return tr._tp_dit
    if len(devices) < 2:
        raise ValueError("tp_dit: need two or more cards")
    t = TPDiT(tr, list(devices), verbose)
    t.orig0 = tr.forward                       # card 0 runs tr's own forward (with any wrapper installed before TP)
    # callers that read inspect.signature(transformer.forward) to choose their kwargs (MiniMax-H3's denoiser) see the
    # real forward's parameters, not a bare (*args, **kwargs)
    import inspect
    try:
        t.__signature__ = inspect.signature(t.orig0)
    except (TypeError, ValueError):
        pass
    t.__wrapped__ = t.orig0
    tr._tp_dit = t
    tr.forward = t
    return t
