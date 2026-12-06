"""Looped Qwen's TP plan: the Qwen3.5 hybrid cut; install() then unrolls the loop slots on this rank's shares (the slots
share their weights) and cuts each LoRA like the linear it sits on."""
from __future__ import annotations

from qv_band.models.qwen.tp import QwenPlan


class LoopedQwenPlan(QwenPlan):
    def finish(self, model, pack, cfg):
        import types
        from qv_band.models.looped_qwen.adapter import ADAPTER
        model._qv_tp, model._qv_tp_plan = True, self
        from qv_band.parallel.plan import raw_config
        ADAPTER.install(model, model_dir=pack, config=types.SimpleNamespace(**raw_config(pack)), tok=None)
