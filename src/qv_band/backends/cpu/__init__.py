"""CPU: the base torch implementation of every op. The qvb8 linear is restored to fp32 once, at its first call, and
kept (a CPU has no kernel that decodes inside the product, and decoding at every call costs far more than the memory);
escapes exact, the same restore as every other Backend's check. Runnable, not tuned."""
import torch
import torch.nn.functional as F

from qv_band.backends.base import Backend, Caps, with_run_dtype


def qvb8_linear_cpu(mod, x: torch.Tensor) -> torch.Tensor:
    W = mod.__dict__.get("_dense_cpu")
    if W is None:
        from qv_band.backends.generic.qvb8 import restore_all
        W = mod.__dict__["_dense_cpu"] = restore_all(mod, torch.float32)
    b = None if mod.bias is None else mod.bias.float()
    return F.linear(x.float(), W, b).to(x.dtype)


class CpuBackend(Backend):
    caps = Caps(name="cpu", dtype="fp32", kv_caches=("bf16", "int8", "qvb8"))

    def linear_plan(self, head):
        from qv_band.core.specs import Kernel, KernelKey
        _, facts = super().linear_plan(head)
        return [Kernel(KernelKey("linear", "qvb8", self.caps.name, dt), "restored_once", qvb8_linear_cpu)
                for dt in ("fp16", "bf16", "fp32")], facts

    def use_plan(self, mod, binding):
        return with_run_dtype(qvb8_linear_cpu, mod.run_dtype)

    def bind_linear(self, mod):
        return with_run_dtype(qvb8_linear_cpu, mod.run_dtype)
