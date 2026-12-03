"""Fixed tiles for fla's Triton kernels (Gated DeltaNet prefill): no timing at the first call.

fla chooses its tiles with Triton's autotune, which times every candidate on the first call of each shape: a choice
made while computing, and a first request that is slow. fla can instead read the chosen configs from files
(FLA_CACHE_MODE / FLA_CONFIG_DIR, fla/ops/utils/cache.py). The files of a GPU are recorded once with `record()` (the
tiles autotune chose there) and kept in <this folder>/<GPU name>/; the CUDA Backend's start() points fla at them before
fla is imported. A GPU without recorded tiles keeps fla's autotune, and the start says so.

    python -m qv_band.backends.cuda.fla_tiles PACK [--lengths 1,7,64,777,2048,4096]    # on the GPU to record
"""
from __future__ import annotations

import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def gpu_dir(name: str) -> str:
    return os.path.join(HERE, re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_") or "unknown_gpu")


def install(be) -> str | None:
    """Before fla is imported: read its tiles from the recorded files of this GPU. Returns the folder, or None."""
    import importlib.util
    import sys
    import torch
    if importlib.util.find_spec("fla") is None:          # no Gated DeltaNet library here: nothing to fix
        return None
    if os.environ.get("QV_FLA_RECORD") == "1":             # python -m qv_band.backends.cuda.fla_tiles: autotune on
        return None
    d = gpu_dir(torch.cuda.get_device_name(be.dev))
    if not os.path.isdir(d):
        print(f"[plan] fla (Gated DeltaNet prefill): no recorded tiles for {os.path.basename(d)}; fla times its "
              f"candidates at the first call of each shape (record them: python -m qv_band.backends.cuda.fla_tiles)",
              flush=True)
        return None
    if os.environ.get("FLA_CONFIG_DIR") == d:          # a second card of the same kind: already set
        return d
    if any(m == "fla" or m.startswith("fla.") for m in sys.modules):
        print("[plan] fla (Gated DeltaNet prefill): fla was imported before the CUDA Backend started; its kernels keep "
              "their autotune (start the Backend first)", flush=True)
        return None
    os.environ["FLA_CACHE_MODE"] = "full"                # recorded entry, else the file's default: never a timing
    os.environ["FLA_CONFIG_DIR"] = d
    from fla.ops.utils.cache import configure_fla_cache_autotune
    configure_fla_cache_autotune()                       # fla's kernels are built with its cached autotuner
    print(f"[plan] fla (Gated DeltaNet prefill): tiles from {d}", flush=True)
    return d


def _autotuners():
    import gc
    from triton.runtime.autotuner import Autotuner
    return [o for o in gc.get_objects() if isinstance(o, Autotuner) and type(o.fn).__module__.startswith("triton")
            and getattr(getattr(o.fn, "fn", None), "__module__", "").startswith("fla.")]


def dump(out_dir: str) -> int:
    """Write the configs every fla autotuner chose in this process (fla's file format). Returns the kernels written."""
    import triton
    from fla.ops.utils.cache import AutotuneKey
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for at in _autotuners():
        if not at.cache:
            continue
        name = at.fn.fn.__name__ if hasattr(at.fn, "fn") else at.fn.__name__

        def cfg(c):
            return {"kwargs": dict(c.kwargs), "num_warps": c.num_warps, "num_stages": c.num_stages,
                    "num_ctas": getattr(c, "num_ctas", 1), "maxnreg": getattr(c, "maxnreg", None)}
        f = os.path.join(out_dir, f"{name}.json")
        entries = json.load(open(f))["autotune_entries"] if os.path.isfile(f) else {}      # earlier models: kept
        entries.update({AutotuneKey.key_hash(list(k)): {"autotune_key": AutotuneKey.normalize_autotune_key(list(k)),
                                                        "config": cfg(c)} for k, c in at.cache.items()})
        counts = {}
        for e in entries.values():
            s = json.dumps(e["config"], sort_keys=True)
            counts[s] = counts.get(s, 0) + 1
        default = json.loads(max(counts, key=counts.get))            # the one chosen most often: for unseen shapes
        with open(f, "w") as fh:
            json.dump({"kernel_name": name, "triton_version": triton.__version__, "autotune_entries": entries,
                       "default_config": default}, fh, indent=1)
        n += 1
    return n
