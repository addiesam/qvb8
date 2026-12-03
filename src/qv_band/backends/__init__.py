"""Hardware backends: ONE complete implementation per hardware, chosen ONCE when the process starts.

    backend = backends.open(device)        # detects the hardware; the same object for the life of the process

    CUDA     cuda.CudaSm70 (V100) / CudaSm80 (Ampere+) / CudaSm121 (the dev GPU)   -- by compute capability
    XPU      xpu.XpuBackend                                                  -- Intel GPU, SYCL kernels
    Ascend   ascend.AscendBackend                                            -- base torch ops, simulator-level kernel
             ascend.sim.AscendSimBackend (QV_SIMULATE=ascend, a CPU device)  -- the Ascend kernel's numbers on the CPU
    CPU      cpu.CpuBackend                                                  -- base torch ops

Every class implements the whole interface (base.Backend; a hardware that has no fast version of an op inherits
the plain-torch one). A layer gets its function from backend.bind_* when it is loaded; nothing is looked up while
the model runs. Design: design_doc/tech_design.md, section 5.

    python -m qv_band.backends            # which class this machine gets, and its capabilities
"""
from __future__ import annotations

import functools
import os

import torch

from qv_band.backends.base import Backend, Caps, detect, device_kind
from qv_band.backends import device


def _class_for(dev: torch.device) -> type:
    if dev.type == "cuda":
        from qv_band.backends.cuda import backend_class
        return backend_class(dev)
    if dev.type == "xpu":
        from qv_band.backends.xpu import XpuBackend
        return XpuBackend
    if dev.type == "npu":                  # torch_npu registers Huawei Ascend as device type "npu"
        from qv_band.backends.ascend import AscendBackend
        return AscendBackend
    if dev.type == "cpu":
        if os.environ.get("QV_SIMULATE") == "ascend":      # set by the launcher: the Ascend path, simulated on the CPU
            from qv_band.backends.ascend.sim import AscendSimBackend
            return AscendSimBackend
        from qv_band.backends.cpu import CpuBackend
        return CpuBackend
    return Backend                         # meta and other torch devices: the plain-torch interface


@functools.lru_cache(maxsize=None)
def _open(dev: torch.device) -> Backend:
    return _class_for(dev)(dev)


def open(device=None) -> Backend:  # noqa: A001 (the backend of a device is "opened" once)
    """The Backend of a device (tensor / torch.device / string; default: this machine's accelerator, else CPU)."""
    if isinstance(device, torch.Tensor):
        device = device.device
    if device is None:
        acc = detect()
        device = acc if acc is not None else "cpu"
    d = torch.device(device)
    if d.type not in ("cpu", "meta") and d.index is None:
        d = torch.device(d.type, torch.get_device_module(d.type).current_device())
    return _open(d)


_started: set = set()


def start(devices=None) -> None:
    """Open every device a loader will use (Backend.start), each once. Call it before weights go into host memory.
    devices: one ("cuda:1"), several ("cuda:0,1") or a list; None: this machine's accelerator. Never name a card the
    process does not use: an open device takes a few hundred MB of its card."""
    if devices is None or isinstance(devices, (str, int, torch.device)):
        devices = [None] if devices is None else str(devices).split(",")
    kind = "cuda"
    for d in devices:
        if d is not None:
            d = str(d).strip()
            kind = d.split(":")[0] if not d.isdigit() else kind
            d = f"{kind}:{d}" if d.isdigit() else d
        be = open(d)
        if be.dev not in _started:
            be.start()
            _started.add(be.dev)


def started() -> list[torch.device]:
    """The devices that this process has opened with start()."""
    return sorted(_started, key=str)


def memory_report() -> list[dict]:
    """Backend.memory_report() of every device that this process has opened with start(). Opens no other device."""
    return [open(d).memory_report() for d in started()]


def run_on(model, dev) -> int:
    """Bind every qvb8 linear and embedding of `model` to compute on `dev`, wherever its weights rest. For code that keeps weights
    in host RAM and swaps the module's buffers for each visit: call it once, at set-up. Returns how many."""
    from qv_band.formats.qvb8.embedding import QVBandEmbeddingV8
    from qv_band.formats.qvb8.module import QVBandLinearV8
    n = 0
    for m in model.modules():
        if isinstance(m, (QVBandLinearV8, QVBandEmbeddingV8)):
            m.__dict__["_run_on"] = torch.device(dev)
            m._bind()
            n += 1
    return n


def prepare(model) -> int:
    """Once a model is loaded and placed: let each packed linear's backend build what its forward needs. Returns how
    many were prepared. Weights still on the host (streamed blocks) are prepared when they reach the card."""
    from qv_band.formats.qvb8.module import QVBandLinearV8
    n, experts = 0, {}
    for m in model.modules():
        if isinstance(m, QVBandLinearV8) and m.ids.device.type == device.KIND:
            open(m.ids.device).prepare_linear(m)
            n += 1
        elif type(m).__name__ == "QVBandExpertsV8":
            m.prepare()
            experts[m.plan_line] = experts.get(m.plan_line, 0) + 1
    for line, count in experts.items():
        print(f"[plan] {count} x {line}", flush=True)
    return n


def caps_for(device) -> Caps:
    return open(device).caps


__all__ = ["Backend", "Caps", "open", "run_on", "prepare", "caps_for", "device", "device_kind"]
