"""The one tensor-parallel loader: any model whose adapter has a TPPlan, on any hardware (each rank its own)."""
from __future__ import annotations

import os
import time

import torch
import torch.nn as nn
from safetensors import safe_open

from qv_band.backends import device as qdev
from qv_band.parallel.group import TPGroup
from qv_band.parallel.check import check_ranks, share_of
from qv_band.parallel.plan import plan_class
from qv_band.parallel.weights import EMB_PLACE, _get, _in_features, _linear_share, _out_features, _set, _shared_embedding


def _skipped(name: str, skip) -> bool:
    """skip=(lo, hi): another rank holds these layers whole (parallel/layer_owner.py)."""
    return skip is not None and name.startswith("model.layers.") and skip[0] <= int(name.split(".")[2]) < skip[1]


def _stage_keep(name: str, stage, n_layers: int, embed_too: bool = False) -> bool:
    """Pipeline stage (lo, hi): does this rank load tensor `name`? Layers lo..hi-1; the embedding only on the
    first stage (lo == 0), the final norm and lm_head only on the last (hi == n_layers)."""
    if stage is None:
        return True
    lo, hi = stage
    if name.startswith("model.layers."):
        i = int(name.split(".")[2])
        return lo <= i < hi
    if "embed_tokens" in name:
        return lo == 0 or embed_too
    if name.startswith("lm_head") or name.startswith("model.norm."):
        return hi == n_layers
    return True


def build(pack: str, tp: TPGroup, device: str, dtype=torch.float16, verbose=True, weights=None, stage=None,
          stage_embed: bool = False, skip=None):
    """(model, text config): this rank's share of the model. weights: one share per rank, None = even.
    stage=(lo, hi): pipeline parallel -- only layers lo..hi-1 are built on this rank (the others become nn.Identity
    placeholders); see run/tp_pipe.py. skip=(lo, hi): every layer but these (parallel/layer_owner.py)."""
    import json
    from qv_band.backends import prepare, start
    from qv_band.run.weight_load import load_parallel, warm, workers
    start(device)                     # before any weight reaches host memory
    Plan = plan_class(pack)
    Plan.prepare_runtime(device)
    cfg = Plan.load_config(pack)
    tcfg = getattr(cfg, "text_config", cfg)
    tcfg._attn_implementation = "sdpa"
    tcfg.torch_dtype = dtype
    from qv_band.kv import fused_attn
    from qv_band.layers.bind import kernels
    with qdev.device_ctx(device):
        fused_attn.load_kernels([device])
        kernels("hybrid layers", ["hybrid.gdn_prefill"], dtype).gdn_prefill(tcfg, dtype)
    if verbose and tp.rank == 0 and qdev.KIND == "cuda":
        from qv_band.layers.bind import kernels
        print(kernels("TP KV attention", ["kv.qvb8_plan_line"], dtype).qvb8_plan_line(device, tcfg, dtype), flush=True)
    plan = Plan(tcfg, tp, weights)
    if verbose:
        print(f"[tp{tp.rank}] {qdev.get(device)!r}, share: {plan.describe()}", flush=True)
    with torch.device("meta"):
        model = Plan.skeleton(cfg, tcfg, dtype)
    NL = tcfg.num_hidden_layers
    if stage is not None and skip is not None:
        raise ValueError("stage and skip exclude each other")
    if stage is not None:
        lo, hi = stage
        for i in range(NL):
            if not lo <= i < hi:
                model.model.layers[i] = nn.Identity()
        if lo != 0 and not stage_embed:                  # stage_embed: the last stage's drafter embeds too
            model.model.embed_tokens = nn.Identity()
        if hi != NL:
            model.model.norm = nn.Identity()
            model.lm_head = nn.Identity()
    for i in range(*(skip or (0, 0))):
        model.model.layers[i] = nn.Identity()
    plan.fix_heads(model)

    with open(os.path.join(pack, "manifest.json")) as f:
        man = json.load(f)["tensors"]
    t0, n, dev_bytes = time.time(), 0, 0
    jobs = []                                         # (module name, file, kind, selection): loaded in parallel below
    emb_path = None
    for key, ent in man.items():
        name = plan.module_name(key)
        if name is None or (plan.moe and ".mlp." in name) or not _stage_keep(name, stage, NL, stage_embed) or _skipped(name, skip):
            continue                                  # MoE blocks: plan.build_moe below
        mod_name = name[:-len(".weight")]
        path = os.path.join(pack, ent["pack"])
        if mod_name.endswith("embed_tokens"):
            emb_path = path
            _set(model, mod_name, _shared_embedding(path, dtype, tp, device))
            continue
        kind, sel = plan.linear(name)
        jobs.append((mod_name, path, kind, sel))
    if (emb_path is not None and getattr(tcfg, "tie_word_embeddings", False) and isinstance(model.lm_head, nn.Linear)
            and not any(j[0] == "lm_head" for j in jobs)):
        jobs.append(("lm_head", emb_path, *plan.linear("lm_head.weight")))     # tied: the head is the embedding's table
    shares = {name: share_of(os.path.basename(path), _out_features(path), _in_features(path), kind, sel)
              for name, path, kind, sel in jobs}
    check_ranks(tp, shares)
    from qv_band.run.start_plan import bind_model, check_shares, plain_bytes

    def _here(key):                                   # as the loop over model.safetensors below
        name = plan.module_name(key)
        if name is None or not _stage_keep(name, stage, NL, stage_embed) or _skipped(name, skip):
            return None
        parent, _, leaf = name.rpartition(".")
        try:
            return device if isinstance(getattr(_get(model, parent), leaf, None), torch.Tensor) else None
        except AttributeError:
            return None
    others = {"plain weights, whole": plain_bytes(os.path.join(pack, "model.safetensors"), _here, dtype).get(device, 0)}
    if emb_path is not None and EMB_PLACE == "vram":
        others["embedding"] = os.path.getsize(emb_path)
    def _keep(li):                                    # this rank's MoE layers: its stage, without the skipped ones
        return (stage is None or stage[0] <= li < stage[1]) and not (skip is not None and skip[0] <= li < skip[1])
    if plan.moe:
        others["experts"] = plan.moe_bytes(pack, man, tcfg, weights, keep=_keep)
    check_shares(os.path.basename(os.path.normpath(pack)), {name: (path, kind, shares[name][4]) for name, path, kind, _ in jobs},
                 dtype, device, tp, others=others)
    warm([device])
    # QVB8R is cut in place from the stream; every share is loaded on QV_LOAD_WORKERS threads, set in order
    mods = load_parallel(lambda j: _linear_share(j[1], j[2], j[3], tp, device), jobs)
    for (mod_name, _, _, _), m in zip(jobs, mods):
        dev_bytes += sum(b.numel() * b.element_size() for b in m.buffers() if b is not None)
        _set(model, mod_name, m)
        n += 1
    if verbose:
        print(f"[tp{tp.rank}] {n} linears, {dev_bytes / 1e9:.2f} GB on card, {time.time() - t0:.0f}s "
              f"({workers()} loader threads)", flush=True)
    if plan.moe:
        plan.build_moe(model, pack, man, tcfg, device, weights, verbose, keep=_keep)

    with safe_open(os.path.join(pack, "model.safetensors"), "pt") as f:
        for key in f.keys():
            name = plan.module_name(key)
            if name is None or not _stage_keep(name, stage, NL, stage_embed) or _skipped(name, skip):
                continue
            try:
                parent, _, leaf = name.rpartition(".")
                owner = _get(model, parent)
            except AttributeError:
                continue
            if not isinstance(getattr(owner, leaf, None), torch.Tensor):
                continue
            t = plan.dense(name, f.get_tensor(key))
            cast = t.is_floating_point() and not plan.keeps_dtype(name)
            t = t.to(device=device, dtype=dtype if cast else t.dtype)
            setattr(owner, leaf, nn.Parameter(t, requires_grad=False))
    plan.rebuild_buffers(model, tcfg, device)
    left = [k for k, v in list(model.named_parameters()) + list(model.named_buffers()) if v.is_meta]
    if left:
        raise RuntimeError(f"still on meta: {left[:10]} ... ({len(left)})")
    model.eval()
    if verbose:
        print(f"[tp{tp.rank}] loaded {n} linears in {time.time() - t0:.0f}s; "
              f"VRAM {qdev.allocated(device) / 1e9:.2f} GB", flush=True)
    plan.finish(model, pack, cfg)
    prepare(model)
    bind_model(model, f"{os.path.basename(os.path.normpath(pack))}, rank {tp.rank}" if verbose else None)
    return model, tcfg
