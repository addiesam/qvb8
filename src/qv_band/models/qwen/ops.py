"""The RMSNorm, gated RMSNorm and SwiGLU of the Qwen3.5 / 3.6 / 3.8 decoder (dense and MoE; SenseNova uses them too).

Why they are kernels: profiled on the 27B, a 4096-token prefill chunk spends about a third of its time in eager
elementwise ops (fp32 upcasts, pow/mean/mul/type_as, silu*mul, casts) that are memory-bound and launch-bound. A kernel
does the same arithmetic in the same order and with the same intermediate roundings (including the bf16 roundings in
the gated norm and SwiGLU), and reads and writes each tensor once.

A module gets a kernel only when its class's source (as an AST, so comments do not matter) is exactly the one written
below. Any other class keeps transformers' forward, and the start says so."""
from __future__ import annotations

import ast
import functools
import inspect
import textwrap
from collections import Counter

from qv_band.layers.bind import ModuleOp

_REF_RMSNORM_FORWARD = """
def forward(self, x):
    output = self._norm(x.float())
    output = output * (1.0 + self.weight.float())
    return output.type_as(x)
"""
_REF_RMSNORM_NORM = """
def _norm(self, x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
"""
_REF_GATED_FORWARD = """
def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
    hidden_states = self.weight * hidden_states.to(input_dtype)
    hidden_states = hidden_states * ACT2FN[self.activation](gate.to(torch.float32))
    return hidden_states.to(input_dtype)
"""
_REF_MLP_FORWARD = """
def forward(self, x):
    down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    return down_proj
"""


def _ast_of(fn_or_src) -> str:
    src = fn_or_src if isinstance(fn_or_src, str) else inspect.getsource(fn_or_src)
    return ast.dump(ast.parse(textwrap.dedent(src)))


def _same(cls, name: str, ref: str) -> bool:
    fn = cls.__dict__.get(name)
    return fn is not None and _ast_of(fn) == _ast_of(ref)


@functools.lru_cache(maxsize=None)
def kind_of(cls) -> tuple:
    """("rmsnorm" | "gated" | "mlp" | None, whether its source is the reference)."""
    name = cls.__name__
    if name.endswith("RMSNormGated"):
        return "gated", _same(cls, "forward", _REF_GATED_FORWARD)
    if name.endswith("RMSNorm"):
        return "rmsnorm", _same(cls, "forward", _REF_RMSNORM_FORWARD) and _same(cls, "_norm", _REF_RMSNORM_NORM)
    if name.endswith("MLP") and not name.endswith("VisionMLP"):
        return "mlp", _same(cls, "forward", _REF_MLP_FORWARD)
    return None, False


def _rmsnorm(self, x):
    return self.op[x.dtype](x, self.weight, self.eps)


def _gated(self, hidden_states, gate):
    return self.op[hidden_states.dtype](hidden_states, gate, self.weight, self.variance_epsilon)


def _mlp(self, x):
    gate, up = self.gate_proj(x), self.up_proj(x)
    return self.down_proj(self.op[gate.dtype](gate, up))


def _op(name, m):
    """The module's op, or the reason why it keeps its own forward."""
    kind, same = kind_of(type(m))
    if not same:
        return "its code in this transformers version is not the one the kernel reproduces"
    if kind == "rmsnorm":
        return ModuleOp(name, m, "rmsnorm_zero_centered", m.weight.numel(), _rmsnorm, m.weight)
    if kind == "gated":
        return ModuleOp(name, m, "rmsnorm_gated", m.weight.numel(), _gated, m.weight) if m.activation == "silu" \
            else f"its activation is {m.activation}, not silu"
    act = getattr(m.config, "hidden_act", None)
    return ModuleOp(name, m, "swiglu", m.gate_proj.out_features, _mlp) if act == "silu" \
        else f"its activation is {act}, not silu"


def module_ops(model) -> list:
    ops, kept = [], Counter()
    for name, m in model.named_modules():
        if type(m).__module__.startswith(("transformers.models.qwen3_5.", "transformers.models.qwen3_5_moe.")) \
                and kind_of(type(m))[0] is not None:
            got = _op(name, m)
            if isinstance(got, str):
                kept[type(m).__name__, got] += 1
            else:
                ops.append(got)
    for (cls, why), n in kept.items():
        print(f"[plan] {n} x {cls} keep transformers' own forward: {why}", flush=True)
    return ops
