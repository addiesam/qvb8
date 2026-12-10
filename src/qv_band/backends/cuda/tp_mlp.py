"""The gated MLP down(silu(gate(x)) * up(x)) with the fused SwiGLU (one kernel for silu and the product), on every
module of the classes the model's family adapter names (mlp_classes)."""
from __future__ import annotations

from qv_band.backends import device as qdev


def install(model, classes=()) -> int:
    classes, n = tuple(classes), 0
    for m in model.modules():
        if isinstance(m, classes) and getattr(m.config, "hidden_act", None) == "silu":
            m.forward = (lambda mm: lambda x: mm.down_proj(qdev.HW.swiglu(mm.gate_proj(x), mm.up_proj(x))))(m)
            n += 1
    return n
