"""SenseNova's TP plan: the Qwen3.5 hybrid cut; install() then unrolls the loop slots and adds the mHC streams. The
layers are already this rank's shares, and the slots share their weights."""
from __future__ import annotations

from qv_band.models.qwen.tp import QwenPlan


class SenseNovaPlan(QwenPlan):
    def finish(self, model, pack, cfg):
        import types
        from qv_band.models.sensenova.adapter import ADAPTER
        model._qv_tp = True
        ADAPTER.install(model, model_dir=pack, config=types.SimpleNamespace(**cfg._raw), tok=None)
