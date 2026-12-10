"""Qwen adapter (Qwen3.5 / 3.6 / 3.8, dense and MoE). Every mechanism it uses is a framework kind: full attention,
Gated-DeltaNet recurrent state, MoE experts, qvb8 KV, DFlash drafter. Nothing to install."""
from __future__ import annotations

from qv_band.engine.adapter import ModelAdapter, register


class QwenAdapter(ModelAdapter):
    name = "qwen"

    def matches(self, config) -> bool:
        mt = getattr(config, "model_type", "") or ""
        return mt.startswith("qwen3") and not getattr(config, "looped_qwen", None)   # (a looped pack: models/looped_qwen)

    def vision_classes(self, config):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
        return M.Qwen3_5VisionModel, M.Qwen3_5Model

    def layer_ops(self, model):
        from qv_band.models.qwen.ops import module_ops
        return module_ops(model)

    def tp_plan(self):
        from qv_band.models.qwen.tp import QwenPlan
        return QwenPlan

    def tp_longctx(self, model, device):
        from qv_band.models.qwen.longctx import Qwen35Adapter
        return Qwen35Adapter(model, device)

    def default_draft_dir(self, pack_dir):
        from qv_band.decode.dflash_draft import find_dflash_draft
        return find_dflash_draft(pack_dir)


ADAPTER = register(QwenAdapter())
