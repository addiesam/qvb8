"""The causal conv1d of the hybrid models (any transformers model file that defines causal_conv1d_fn / _update).

transformers uses the causal_conv1d package wherever it is installed. Its kernels exist only for some cards
(Backend.plain_conv1d): on a V100 they import and then fail at the first call. There, and on other hardware, the loaders
use torch: every decorated function keeps its plain torch body in __wrapped__, with the same arithmetic and the same
in-place state update (so it also works inside CUDA graphs)."""
from __future__ import annotations

import functools
import importlib
import importlib.util

def use_torch_conv1d(names: tuple = ("causal_conv1d_fn", "causal_conv1d_update"), modules: tuple = ()) -> list[str]:
    """Use the torch body of `names` in every LOADED transformers model file that has them (no list of models: whatever
    model was loaded). Returns the names that were changed. Each model file has its own copy, so every file is changed."""
    import sys
    for mod in modules:                       # the model files the caller (a model's adapter) names: loaded here first
        importlib.import_module(mod)
    changed = set()
    for key, m in list(sys.modules.items()):
        if not (key.startswith("transformers.models.") and key.rsplit(".", 1)[-1].startswith("modeling_")) or m is None:
            continue
        for name in names:
            body = getattr(getattr(m, name, None), "__wrapped__", None)
            if body is not None:
                setattr(m, name, body)
                changed.add(name)
    return sorted(changed)


def installed() -> bool:
    return importlib.util.find_spec("causal_conv1d") is not None


def _error_here() -> str | None:
    """What a small call of the installed package ends with on this card, or None when it works."""
    import torch
    try:
        from causal_conv1d import causal_conv1d_fn
        x = torch.zeros(1, 8, 16, device="cuda", dtype=torch.bfloat16)
        causal_conv1d_fn(x, torch.zeros(8, 3, device="cuda", dtype=torch.bfloat16))
        torch.cuda.synchronize()
    except Exception as e:                       # noqa: BLE001 - whatever it is, the first request would end with it
        return f"{type(e).__name__}: {(str(e).splitlines() or [''])[0][:150]}"
    return None


@functools.lru_cache(maxsize=1)
def use_package() -> bool:
    """Whether the causal_conv1d package computes here: decided once, when the first model that needs it is loaded. The
    hardware table and QV_TORCH_KERNELS decide. Where the table has a kernel, an installed package that cannot use it
    (built for another card) stops the start: it would end the first request."""
    from qv_band.backends import device as qdev
    from qv_band.backends.base import TORCH_KERNELS
    if qdev.HW.plain_conv1d or TORCH_KERNELS or not installed():
        why = "QV_TORCH_KERNELS=1" if TORCH_KERNELS else "the causal_conv1d package " + (
            "has no kernel for it" if qdev.HW.plain_conv1d else "is not installed")
        print(f"[plan] causal conv1d / {qdev.HW.caps.name}: torch ({why})", flush=True)
        return False
    error = _error_here()
    if error:
        raise RuntimeError(f"causal_conv1d is installed but does not run on this card ({error}). Install its build for "
                           f"{qdev.HW.caps.name}, or remove it (torch is used then), or set QV_TORCH_KERNELS=1")
    return True


def prepare(text_config=None, modules: tuple = ()) -> None:
    """Before a model is built. text_config: its config, or None when it is known to have linear-attention layers.
    modules: the transformers model files the model will use (its adapter names them: they may not be loaded yet)."""
    if text_config is not None and "linear_attention" not in (getattr(text_config, "layer_types", None) or ()):
        return
    if not use_package():
        use_torch_conv1d(modules=modules)
