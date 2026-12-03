"""Ascend without an Ascend card: the engine's Ascend path run on the CPU, with the numbers of the Ascend C kernel.

The kernel itself (kernel/qvb8_gemv.cpp) is checked in CANN's CPU-debug mode against the reference
(tests/ascend/run_cpu_check.py). This class runs a whole model through the AscendBackend interface on the CPU, computing
the qvb8 linear the way that kernel does: x rounded to fp16, the band value fp32 multiply then fp32 add (two roundings),
escapes exact, sums in fp32, up to 16 rows per call (more rows: the base torch path, as on the card). It is chosen
when the process starts with QV_SIMULATE=ascend and a CPU device; nothing is decided while computing.
"""
from __future__ import annotations

import torch

from qv_band.backends.ascend import AscendBackend
from qv_band.backends.base import Caps

GEMV_ROWS = 16                      # the kernel's M limit


def qvb8_gemv_ascend(mod, x: torch.Tensor) -> torch.Tensor:
    from qv_band.backends.generic.qvb8 import BLOCK, unpack_rows
    shape, out_dtype = x.shape, x.dtype
    Q, P = mod.out_features, mod.in_features
    xh = x.reshape(-1, P).to(torch.float16).to(torch.float32)          # the kernel reads x as fp16
    y = torch.empty((xh.shape[0], Q), dtype=torch.float32)
    rows = max(1, BLOCK // max(1, P))
    for r0 in range(0, Q, rows):
        r1 = min(Q, r0 + rows)
        ids = unpack_rows(mod.ids, mod.nbits, mod.bit_off, r0, r1, P).to(torch.float32)
        w = ids * mod.tau_s[r0:r1, None].float()                         # fp32 multiply ...
        w = w + mod.min_s[r0:r1, None].float()                           # ... then fp32 add
        if mod.esc_idx.numel():
            lo, hi = r0 * P, r1 * P
            a = int(torch.searchsorted(mod.esc_idx, torch.tensor(lo)))
            b = int(torch.searchsorted(mod.esc_idx, torch.tensor(hi)))
            if b > a:
                w.view(-1).index_copy_(0, mod.esc_idx[a:b] - lo, mod.esc_vals[a:b].float())
        y[:, r0:r1] = xh @ w.t()
    if mod.bias is not None:
        y += mod.bias.float()
    return y.to(out_dtype).reshape(*shape[:-1], Q)


class AscendSimBackend(AscendBackend):
    caps = Caps(name="ascend-sim", native="CANN (Ascend C), simulated on the CPU", dtype="fp16", bf16=False,
                dist_backend="gloo", kv_caches=("bf16", "int8", "qvb8"))

    def linear_plan(self, head):
        from qv_band.core.specs import Kernel, KernelKey
        kernels, facts = super().linear_plan(head)                       # the base torch path: more than 16 rows
        return [Kernel(KernelKey("linear", "qvb8", self.caps.name, dt), "ascend_gemv", qvb8_gemv_ascend,
                       rows=(1, GEMV_ROWS), priority=1) for dt in ("fp16", "bf16", "fp32")] + kernels, facts

    def bind_linear(self, mod):
        """Without a plan (a part that is not bound by it): the same table as the plan builds."""
        from qv_band.backends.base import with_run_dtype
        from qv_band.backends.generic.qvb8 import qvb8_linear_generic

        def run(m, x):
            return (qvb8_gemv_ascend if x.numel() // m.in_features <= GEMV_ROWS else qvb8_linear_generic)(m, x)
        return with_run_dtype(run, mod.run_dtype)

    def use_plan(self, mod, binding):
        """One lookup in the plan's table by row count (as on CUDA): the kernel up to 16 rows, the base path above;
        the table's last entry serves every larger count."""
        from qv_band.backends.base import with_run_dtype
        table = binding.functions["fp32"]                  # every entry reads any dtype and returns the input's
        top = len(table) - 1

        def run(m, x):
            return table[min(x.numel() // m.in_features, top)](m, x)
        return with_run_dtype(run, mod.run_dtype)
