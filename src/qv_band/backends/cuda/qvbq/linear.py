"""The qvbq linear on CUDA: one kernel for every row count (the E = 1 case of the expert kernel). It computes in fp16
or bf16; an fp32 input is computed in bf16 and returned as fp32."""
from __future__ import annotations

import functools

import torch

from qv_band.backends.cuda.qvbq.triton_mm import matmul_kernel, moe_align
from qv_band.core import Kernel, KernelKey, KernelTable, OpSpec, PlanError, WeightInfo

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
ROWS = 1                                       # the last entry of a table: this many rows and more


def _run(dtype):
    def matmul(mod, x2):
        x = x2.to(dtype).contiguous()
        rows = x.shape[0]
        order, experts = moe_align(torch.zeros(rows, 1, dtype=torch.long, device=x.device), 1, 16)
        y = matmul_kernel()(x, mod.w, order, experts, rows, 1, out_dtype=dtype)
        return y if mod.bias is None else y + mod.bias.to(dtype)
    return matmul


def _empty(mod, x2):
    return x2.new_empty(0, mod.out_features)


def kernels(hardware: str) -> list[Kernel]:
    return [Kernel(KernelKey("linear", "qvbq", hardware, name), "matmul", _run(torch.bfloat16 if name == "fp32" else dt))
            for name, dt in DTYPES.items()]


def facts_of(mod) -> dict:
    return {}


def _attach(mod, functions: dict):
    out = {dt: (_empty, *functions[name][1:]) for name, dt in DTYPES.items()}
    out[torch.float64] = out[torch.float32]
    mod.__dict__["_plan"] = out
    return forward


@functools.lru_cache(maxsize=None)
def _functions(hardware: str) -> dict:
    table, out, problems = KernelTable(kernels(hardware)), {}, []
    info = WeightInfo("w", "qvbq", (), 0, {})
    for name in DTYPES:
        key = KernelKey("linear", "qvbq", hardware, name)
        got, _, why = table.choose(OpSpec("qvbq linear", "linear", name, name, (), "w"), key, info, ROWS)
        problems += why
        if not why:
            out[name] = table.functions(key, got, ROWS)
    if problems:
        raise PlanError(problems)
    return out


def bind(mod, hardware: str):
    return _attach(mod, _functions(hardware))


def use_plan(mod, binding):
    return _attach(mod, binding.functions)


def forward(mod, x):
    x2 = x.reshape(-1, x.shape[-1])
    functions = mod._plan[x.dtype]
    return functions[min(x2.shape[0], ROWS)](mod, x2).to(x.dtype).reshape(*x.shape[:-1], mod.out_features)
