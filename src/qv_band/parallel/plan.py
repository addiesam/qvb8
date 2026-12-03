"""How a model is cut for tensor parallel. A model adapter returns a TPPlan subclass from tp_plan(); parallel/build.py
follows it. A plan is data and small hooks: no kernels, no communication, no hardware."""
from __future__ import annotations

import json
import os

import torch

from qv_band.parallel.group import TPGroup, split_ceil, split_weighted


class TPPlan:
    """One rank's cut. Subclasses fill in __init__(cfg, tp, weights) and linear(); the rest has defaults."""
    moe = 0                                   # number of experts (0 = dense); experts go whole to one rank

    # -- before the plan exists
    @staticmethod
    def load_config(pack: str):
        from transformers import AutoConfig
        return AutoConfig.from_pretrained(pack, local_files_only=True, trust_remote_code=True)

    @staticmethod
    def prepare_runtime(device) -> None:
        """Model code to set up before the skeleton is built."""

    @staticmethod
    def skeleton(cfg, tcfg, dtype):
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, torch_dtype=dtype)

    # -- the cut
    def linear(self, name: str):
        """('col', rows) | ('row', (c0, c1)) | ('col_gather', rows) for a linear's module name + '.weight'."""
        raise NotImplementedError

    def dense(self, name: str, t: torch.Tensor) -> torch.Tensor:
        return t

    def module_name(self, pack_key: str) -> str | None:
        """The skeleton's name of a pack tensor, or None when this model part is not used."""
        return pack_key if pack_key.startswith(("model.", "lm_head.")) else None

    def keeps_dtype(self, name: str) -> bool:
        """A dense float tensor that stays in its own dtype."""
        return False

    # -- the skeleton and the finished model
    def fix_heads(self, model) -> None:
        """Set this rank's head counts on the skeleton."""

    def moe_bytes(self, pack, manifest, cfg, weights, keep=None) -> int:
        """About how much memory this rank's expert blocks need (for the start check)."""
        return 0

    def build_moe(self, model, pack, manifest, cfg, device, weights, verbose, keep=None) -> None:
        raise NotImplementedError(f"{type(self).__name__}: expert blocks")

    def rebuild_buffers(self, model, cfg, device) -> None:
        """Buffers a module computes in __init__ (rotary tables) are on meta: make those modules again on the device."""
        import inspect
        from qv_band.parallel.weights import _set
        for name, mod in list(model.named_modules()):
            if any(b.is_meta for b in mod.buffers(recurse=False)) and "Rotary" in type(mod).__name__:
                try:
                    with torch.device(device):
                        if "config" in inspect.signature(type(mod).__init__).parameters:
                            new = type(mod)(config=cfg)
                        else:
                            new = type(mod)(mod.inv_freq.shape[0] * 2, theta=getattr(cfg, "rope_theta", 10000.0))
                    _set(model, name, new)
                except Exception as e:                       # noqa: BLE001
                    raise RuntimeError(f"cannot rebuild {name} ({type(mod).__name__}) on {device}: {e!r}") from e

    def finish(self, model, pack, cfg) -> None:
        """After every weight is in place."""

    def describe(self) -> str:
        return ""


def raw_config(pack: str) -> dict:
    with open(os.path.join(pack, "config.json")) as f:
        return json.load(f)


def plan_class(pack: str) -> type:
    """The TPPlan class of the pack's model, from its adapter. Refused at start-up when the model has none."""
    import types
    from qv_band.engine.adapter import find_adapter
    raw = raw_config(pack)
    adapter = find_adapter(types.SimpleNamespace(**raw))
    cls = adapter.tp_plan() if adapter is not None else None
    if cls is None:
        raise ValueError(f"tensor parallel: model type {raw.get('model_type')!r} has no TP plan "
                         "(ModelAdapter.tp_plan in qv_band/models/<name>/adapter.py)")
    return cls


class LlamaPlan(TPPlan):
    """Plain attention + MLP decoders (q/k/v/o, gate/up/down): cut by KV head and by 128-wide MLP blocks."""
    COL_Q = ("q_proj", "g_proj")
    COL_KV = ("k_proj", "v_proj")

    def __init__(self, cfg, tp: TPGroup, weights=None):
        w, r = tp.world, tp.rank
        weights = tuple(weights) if weights else (1,) * w
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        nq, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
        g = nq // nkv
        k0, k1 = split_weighted(nkv, weights, r)
        self.hd, self.nq, self.nkv = hd, (k1 - k0) * g, k1 - k0
        self.q = [(k0 * g * hd, k1 * g * hd)]
        self.kv = [(k0 * hd, k1 * hd)]
        self.o = (k0 * g * hd, k1 * g * hd)
        m = split_weighted(cfg.intermediate_size, weights, r, unit=128)
        self.mlp_rows, self.mlp_down = [m], m
        self.vocab = [split_ceil(cfg.vocab_size, w, r)]   # gathered: any world size

    def linear(self, name):
        leaf = name.rsplit(".", 2)[-2]
        if name.startswith("lm_head"):
            return "col_gather", self.vocab
        if leaf in self.COL_Q:
            return "col", self.q
        if leaf in self.COL_KV:
            return "col", self.kv
        if leaf == "o_proj":
            return "row", self.o
        if leaf in ("gate_proj", "up_proj"):
            return "col", self.mlp_rows
        if leaf == "down_proj":
            return "row", self.mlp_down
        raise KeyError(name)

    def fix_heads(self, model):
        """Per-module head counts: HF reshapes use them explicitly (view(b, t, num_heads, head_dim))."""
        for m in model.modules():
            for a, v in (("num_heads", self.nq), ("num_attention_heads", self.nq),
                         ("num_kv_heads", self.nkv), ("num_key_value_heads", self.nkv)):
                if hasattr(m, a) and isinstance(getattr(m, a), int) and hasattr(m, "q_proj"):
                    setattr(m, a, v)

    def describe(self):
        return f"{self.nkv} KV heads ({self.nq} query heads), MLP {self.mlp_down[1] - self.mlp_down[0]}"
