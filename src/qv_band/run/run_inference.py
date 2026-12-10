"""The loader of every LLM: a model adapter with its own forward (ModelAdapter.build_target, served by the engine's
target scheduler) or the TP decoder (--tp: engine/tp_service, also on one card). There is no HF generation path.
"""
from __future__ import annotations

import os
from typing import Optional

import torch.nn as nn

from qv_band.backends import device as qdev
from qv_band.run.common import resolve_module



def _setattr_dotted(model: nn.Module, dotted: str, value):
    parent = resolve_module(model, dotted.rsplit(".", 1)[0]) if "." in dotted else model
    setattr(parent, dotted.rsplit(".", 1)[-1], value)


def load_qv_model(model_dir: str, pack_dir: Optional[str], *,
                  no_compress: bool = False, device: str = "cuda", dtype: Optional[str] = None, tp=None):
    """tp: engine/tp_service.TPOptions, for tensor parallel over the processes that torchrun started.
    Build the model skeleton on meta, swap QV-band v7 anchored packs,
    stream the remaining dense tensors, and return (model, tokenizer).
    Extracted from main() so other harnesses (speculative decode, benchmarks)
    can reuse the exact deployed loading path."""
    class _A:  # minimal arg shim for the body below
        pass
    args = _A()
    args.model = model_dir
    args.pack_dir = pack_dir
    # pack_dir=None (config.py's LLM_PACK_DIR in "normal" mode) means dense.
    args.no_compress = no_compress or pack_dir is None
    args.device = device
    args.dtype = dtype          # "bf16" / "fp16" (--dtype); None = the model's own dtype
    args.tp = tp
    return _load_qv_model_impl(args)


def check_loaded(model, held) -> None:
    """Stop the start when a weight that this process holds was not found: its tensor is still on meta, and the model
    would only fail at its first request. held(name): False for layers that live on another machine."""
    missing = [n for n, p in model.named_parameters() if p.is_meta and held(n)]
    if missing:
        raise RuntimeError(f"{len(missing)} weights of the model are missing from the pack: "
                           + ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else ""))


def _build_target(args, base_cls):
    """(target, tok) from an adapter with its own forward, or None (the HF-skeleton path)."""
    import json as _json
    from types import SimpleNamespace
    from qv_band.engine import find_adapter
    cfg_path = os.path.join(args.pack_dir or args.model, "config.json")
    try:
        raw = _json.load(open(cfg_path))
    except OSError:
        return None
    try:
        adapter = find_adapter(SimpleNamespace(**raw))
    except Exception:                      # an adapter that needs a full config object: the normal path decides
        return None
    if adapter is None or type(adapter).build_target is base_cls.build_target:
        return None
    print(f">>> model adapter: {adapter.name} (own forward: no HF skeleton)", flush=True)
    built = adapter.build_target(args.pack_dir or args.model, device=args.device, dtype=args.dtype,
                                 kv_cache=os.environ.get("QV_KV_CACHE", "bf16"),
                                 kv_tau=float(os.environ.get("QV_KV_TAU", "0.2")))
    return built


def _load_qv_model_impl(args):
    qdev.HW                    # the hardware class of this process, fixed before anything is loaded
    if not qdev.is_available():
        raise RuntimeError("inference requires a CUDA or XPU GPU")

    # A model adapter that runs its own forward (ModelAdapter.build_target) gets the folder instead of an HF
    # skeleton. Matched on config.json itself, so the installed transformers need not know the architecture.
    from qv_band.engine.adapter import ModelAdapter as _MA
    _built = _build_target(args, _MA)          # it opens its own devices (a TP rank must not open card 0 too)
    if _built is not None:
        return _built
    if getattr(args, "tp", None) is not None:
        from qv_band.engine.tp_service import build as build_tp_service
        return build_tp_service(args.pack_dir or args.model, args.tp, args.dtype)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise SystemExit("started by torchrun as several processes, but without --tp: each one would load the whole "
                         "model. Add --tp, or start it without torchrun")
    raise SystemExit(f"{args.pack_dir or args.model}: this model has no own forward (a model adapter's build_target) and "
                     "was not started with --tp (the TP decoder): the HF generation path is removed. Start it with --tp "
                     "(torchrun --nproc-per-node 1 for one card) or give its family an adapter with its own forward.")
