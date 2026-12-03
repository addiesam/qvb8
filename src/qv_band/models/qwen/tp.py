"""Tensor-parallel plan of the Qwen3.5 hybrid family (Gated DeltaNet + gated attention; dense and MoE). SenseNova uses
it too. Moved unchanged from run/tp_qwen35.py:
  column  attention q (q|gate interleaved per head), k, v; DeltaNet in_proj_qkv / z / b / a; MLP gate, up; lm_head (gathered)
  row     attention o_proj, DeltaNet out_proj, MLP down: one all-reduce each
  sliced  DeltaNet conv1d channels, A_log, dt_bias.   replicated: norms, embedding
"""
from __future__ import annotations

import os

import torch

from qv_band.backends import device as qdev
from qv_band.parallel.group import TPGroup, split_ceil, split_weighted
from qv_band.parallel.plan import TPPlan, raw_config

PFX = "model.language_model."


def load_config(pack: str):
    """The pack's transformers config. A sensenova_loop pack (remote-code model_type) is a Qwen3.5 hybrid with a loop: its
    text_config IS a Qwen3.5 text config, so it loads as one; the raw dict is kept in cfg._raw (loop_settings, mhc)."""
    import json
    from transformers import AutoConfig
    raw = json.load(open(os.path.join(pack, "config.json")))
    if raw.get("model_type") == "sensenova_loop":
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
        keep = ("text_config", "vision_config", "image_token_id", "video_token_id", "vision_start_token_id",
                "vision_end_token_id", "tie_word_embeddings")
        cfg = Qwen3_5Config(**{k: v for k, v in raw.items() if k in keep})
        cfg._raw = raw
        return cfg
    return AutoConfig.from_pretrained(pack, local_files_only=True)


def family(cfg):
    """(modeling module, CausalLM class) for a Qwen3.5-family config: dense or MoE (same hybrid layer stack)."""
    t = getattr(cfg, "text_config", cfg)
    if "moe" in (getattr(t, "model_type", "") or "") or getattr(t, "num_experts", 0):
        from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
        return M, M.Qwen3_5MoeForCausalLM
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    return M, M.Qwen3_5ForCausalLM


class QwenPlan(TPPlan):
    """Which rows / columns / channels / heads of every tensor this rank keeps."""

    def __init__(self, cfg, tp: TPGroup, weights=None):
        """weights: one per rank (e.g. (3, 1)); None = even. Cuts follow head boundaries:
        attention by KV head (its query heads follow), DeltaNet by key head (its value heads
        follow), MLP by 128-wide blocks; lm_head stays even (gathered)."""
        w, r = tp.world, tp.rank
        weights = tuple(weights) if weights else (1,) * w
        if len(weights) != w:
            raise ValueError(f"{len(weights)} weights for {w} cards")
        self.tp, self.weights, self.head_dim, self.key_head_dim = tp, weights, cfg.head_dim, cfg.linear_key_head_dim
        hd = cfg.head_dim
        nq, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
        nk, nv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
        dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
        g, gv = nq // nkv, nv // nk                      # query heads per KV head, value heads per key head
        k0, k1 = split_weighted(nkv, weights, r)
        q0, q1 = k0 * g, k1 * g
        a0, a1 = split_weighted(nk, weights, r)
        v0, v1 = a0 * gv, a1 * gv
        self.nq, self.nkv, self.nk, self.nv = q1 - q0, k1 - k0, a1 - a0, v1 - v0
        self.attn_q = [(q0 * 2 * hd, q1 * 2 * hd)]       # per head: [q(hd) | gate(hd)]
        self.attn_kv = [(k0 * hd, k1 * hd)]
        self.attn_o = (q0 * hd, q1 * hd)
        K, V = nk * dk, nv * dv                          # v head j uses k head j // gv: blocks line up
        self.gdn_qkv = [(a0 * dk, a1 * dk), (K + a0 * dk, K + a1 * dk), (2 * K + v0 * dv, 2 * K + v1 * dv)]
        self.gdn_z = [(v0 * dv, v1 * dv)]
        self.gdn_ba = [(v0, v1)]
        self.gdn_heads = (v0, v1)
        self.gdn_out = (v0 * dv, v1 * dv)
        self.key_dim, self.value_dim = (a1 - a0) * dk, (v1 - v0) * dv
        self.moe = int(getattr(cfg, "num_experts", 0) or 0)     # MoE: experts by whole expert (tp_moe.py)
        if not self.moe:
            m = split_weighted(cfg.intermediate_size, weights, r, unit=128)
            self.mlp_rows, self.mlp_down = [m], m
        else:
            self.mlp_rows = self.mlp_down = None
        self.vocab = [split_ceil(cfg.vocab_size, w, r)]   # gathered: any world size

    def linear(self, name: str):
        """('col', rows) | ('row', (c0, c1)) | ('col_gather', rows) for a linear's HF name."""
        leaf = name.rsplit(".", 2)[-2] if name.endswith(".weight") else name.rsplit(".", 1)[-1]
        if name.startswith("lm_head"):
            return "col_gather", self.vocab
        if ".self_attn." in name:
            return {"q_proj": ("col", self.attn_q), "k_proj": ("col", self.attn_kv),
                    "v_proj": ("col", self.attn_kv), "o_proj": ("row", self.attn_o)}[leaf]
        if ".linear_attn." in name:
            return {"in_proj_qkv": ("col", self.gdn_qkv), "in_proj_z": ("col", self.gdn_z),
                    "in_proj_b": ("col", self.gdn_ba), "in_proj_a": ("col", self.gdn_ba),
                    "out_proj": ("row", self.gdn_out)}[leaf]
        if ".mlp." in name:
            return {"gate_proj": ("col", self.mlp_rows), "up_proj": ("col", self.mlp_rows),
                    "down_proj": ("row", self.mlp_down)}[leaf]
        raise KeyError(name)

    def dense(self, name: str, t: torch.Tensor) -> torch.Tensor:
        """Cut a dense (safetensors) tensor: DeltaNet conv channels and per-head params."""
        if ".linear_attn.conv1d." in name:
            return torch.cat([t[a:b] for a, b in self.gdn_qkv], 0)
        if name.endswith(".linear_attn.A_log") or name.endswith(".linear_attn.dt_bias"):
            a, b = self.gdn_heads
            return t[a:b]
        return t

    load_config = staticmethod(load_config)

    def module_name(self, pack_key):
        if pack_key.startswith(PFX):
            return "model." + pack_key[len(PFX):]
        return pack_key if pack_key.startswith("lm_head.") else None      # vision tower etc.: not used here

    @staticmethod
    def prepare_runtime(device):
        from qv_band.layers.bind import kernels
        with qdev.device_ctx(device):          # the choice (package or torch) does not depend on the dtype
            kernels("hybrid layers", ["hybrid.conv1d"], torch.float32).conv1d()

    @staticmethod
    def skeleton(cfg, tcfg, dtype):
        return family(cfg)[1](tcfg)

    def keeps_dtype(self, name):
        return name.endswith("A_log")

    def fix_heads(self, model):
        # per-module head counts (HF reshapes use -1 for the rest)
        for layer in model.model.layers:
            g = getattr(layer, "linear_attn", None)
            if g is not None:
                g.num_k_heads, g.num_v_heads = self.nk, self.nv
                g.key_dim, g.value_dim = self.key_dim, self.value_dim
                g.conv_dim = 2 * self.key_dim + self.value_dim

    def moe_bytes(self, pack, manifest, cfg, weights, keep=None):
        from qv_band.run.tp_moe import moe_bytes
        return moe_bytes(pack, manifest, cfg, self.tp, weights, prefix=PFX, keep=keep)

    def build_moe(self, model, pack, manifest, cfg, device, weights, verbose, keep=None):
        from qv_band.run.tp_moe import build_moe_blocks
        build_moe_blocks(model, pack, manifest, cfg, self.tp, device, weights, prefix=PFX, verbose=verbose, keep=keep)

    def rebuild_buffers(self, model, cfg, device):
        with torch.device(device):
            model.model.rotary_emb = type(model.model.rotary_emb)(cfg)

    def describe(self):
        mlp = (f"{self.moe} experts (whole experts per card)" if self.moe
               else f"MLP {self.mlp_down[1] - self.mlp_down[0]}")
        return f"{self.nkv} KV heads, {self.nk} DeltaNet key heads, {mlp}"
