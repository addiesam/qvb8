"""The ops of Ripple that read no packed weight: the clamped SwiGLU, RMSNorm, RoPE and the sigmoid gate."""
from __future__ import annotations

from qv_band.layers.bind import ModuleOp


def _mlp(self, x):
    up = self.up_proj(x)
    return self.down_proj(self.op[up.dtype](self.gate_proj(x), up, self.clamp_threshold))


def _rmsnorm(self, x):
    return self.op[x.dtype](x, self.weight, self.eps)


def _as(attribute):
    """Keep the functions as an attribute: layers/sliding_attention calls them."""
    return lambda module, functions, forward: module.__dict__.__setitem__(attribute, functions)


def module_ops(model) -> list:
    ops = []
    for name, m in model.named_modules():
        cls = type(m).__name__
        if cls == "RicursiveMLP":
            ops.append(ModuleOp(name, m, "clamped_swiglu", m.gate_proj.out_features, _mlp))
        elif cls == "RicursiveRMSNorm":
            ops.append(ModuleOp(name, m, "rmsnorm_scaled", m.weight.numel(), _rmsnorm, m.weight))
        elif hasattr(m, "_qv_sliding"):
            if m._qv_sliding:
                ops.append(ModuleOp(name + ".rope", m, "rope_bthd", m.head_dim, attach=_as("_qv_rope")))
            if m.config.use_gated_attention:
                ops.append(ModuleOp(name + ".gate", m, "gate_sigmoid", m.num_heads * m.head_dim, attach=_as("_qv_gate")))
    return ops
