"""Device resolution and the memory ceiling, for every modality.

This is the one place that answers "which device do we run on, and what is
our memory budget?". It used to live inside gen_core.py, which meant only the
LLM path honoured it -- image_gen, sonic_qvb8, lipsync and qwen_local each
rolled their own, and each got it wrong in a different way:

    image_gen     device was an opaque string, compared as `device == "cuda"`,
                  so "cuda:1" reported zero peak and "auto" was unhandled.
    sonic_qvb8    `0 if device == 'cpu' else (split(':')[1] if ':' in ...)`
                  turns "auto" and "xpu" into device_id 0 -- it silently picks
                  the wrong GPU instead of asking.
    lipsync       the same hand-rolled split, same failure.
    qwen_local    hardcoded "cuda:0" and refused anything else outright.

And the LLM path itself had a hole: memlimit.vram_abort_check polled
torch.cuda only, so on XPU the ceiling was registered but never enforced.

Accepted device values, everywhere, in every modality:

    "auto"      CUDA if present, else XPU, else CPU
    "cuda"      CUDA
    "cuda:N"    pin to that exact index (single-process multi-GPU)
    "xpu"       Intel XPU
    "npu"       Huawei Ascend (torch_npu)
    "cpu"       never touch an accelerator

A GPU that is asked for and not there stops the start.
"""
from __future__ import annotations
from qv_band.api import device as qdev

import os
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

T = TypeVar("T")

DEVICE_CHOICES = ("auto", "all", "cuda", "xpu", "npu", "cpu")


def valid_device(device: str) -> bool:
    """True for a bare DEVICE_CHOICES name or a concrete 'cuda:<int>'."""
    if device in DEVICE_CHOICES:
        return True
    return device.startswith("cuda:") and device[5:].isdigit()


@dataclass(frozen=True)
class DevicePlan:
    """A resolved device. Construct through resolve_device(), not directly."""

    gpu_dev: str | None      # "cuda:0" / "cuda" / "xpu", or None for CPU
    use_gpu: bool
    use_cuda: bool
    use_xpu: bool
    requested: str           # what the caller asked for, for error messages
    all_gpus: bool = False   # "all": let HF shard across every visible GPU
    gpu_count: int = 0       # visible CUDA devices

    @property
    def name(self) -> str:
        """Short human name: 'cuda:1', 'xpu', or 'cpu'."""
        return self.gpu_dev or "cpu"

    @property
    def index(self) -> int | None:
        """The ordinal for APIs that want an int (Sonic(device_id=...),
        qdev.memory(...)). None for XPU and CPU."""
        if self.use_cuda and self.gpu_dev and ":" in self.gpu_dev:
            return int(self.gpu_dev.split(":", 1)[1])
        return 0 if self.use_cuda else None

    @property
    def hf_device_map(self) -> str:
        """The string to hand straight to from_pretrained(device_map=...).

        "auto" (HF shards across every visible CUDA device) ONLY for an explicit "all"; "cuda:N" stays on that card;
        plain "cuda" / "auto" mean one card, cuda:0. It used to return "auto" whenever more than one card was visible:
        a model asked for cuda:1 was spread over both cards, which ignored the request, filled the other card, and
        hung for good on a board whose card-to-card copies do not work.
        """
        if not self.use_gpu:
            return "cpu"
        if not self.use_cuda:
            return self.gpu_dev                  # xpu / npu: one device of that kind
        if self.all_gpus and self.gpu_count > 1:
            return "auto"
        return self.gpu_dev if self.gpu_dev and self.gpu_dev.startswith("cuda:") else "cuda:0"

    def torch_device(self) -> Any:
        """A torch.device, for .to() / .Generator(device=...)."""
        import torch
        return torch.device(self.name)

    @property
    def kind(self) -> str:
        """'cuda' | 'xpu' | 'npu' | 'cpu'."""
        return self.gpu_dev.split(":", 1)[0] if self.gpu_dev else "cpu"

    def accelerator(self):
        """torch's runtime module for this device (torch.cuda / torch.xpu / torch.npu), or None."""
        from qv_band.api import device as qdev
        return qdev.runtime(self.gpu_dev) if self.use_gpu else None

    def __str__(self) -> str:
        return self.name


def resolve_device(device: str = "auto", *, verbose: bool = False) -> DevicePlan:
    """Resolve a device value to a DevicePlan. A GPU that was asked for and is
    not there stops the start: the CPU never replaces it silently. "auto" means
    this machine's accelerator, or the CPU when it has none.
    """
    if not valid_device(device):
        raise ValueError(
            f"device must be one of {DEVICE_CHOICES} or 'cuda:<int>', "
            f"got {device!r}")

    from qv_band.api import detect
    acc = detect()     # the accelerator torch found on this machine, if any
    acc = acc.type if acc is not None else None
    have_cuda, have_xpu, have_npu = acc == "cuda", acc == "xpu", acc == "npu"
    gpu_count = qdev.device_count() if have_cuda else 0

    def _fail(msg: str):
        raise SystemExit(
            f"device {device!r} {msg}. 'cpu' uses the processor; 'auto' uses "
            f"this machine's GPU if it has one, or else the processor.")

    if device == "cpu":
        gpu_dev = None
    elif device == "auto":
        gpu_dev = acc
    elif device in ("cuda", "all"):
        if not have_cuda:
            _fail("was requested but no CUDA device is available")
        gpu_dev = "cuda"
    elif device == "xpu":
        if not have_xpu:
            _fail("was requested but no XPU device is available")
        gpu_dev = "xpu"
    elif device == "npu":
        if not have_npu:
            _fail("was requested but no Ascend NPU is available")
        gpu_dev = "npu"
    else:  # cuda:<int>
        idx = int(device[5:])
        if not have_cuda:
            _fail("was requested but no CUDA device is available")
        if idx >= gpu_count:
            _fail(f"is out of range; only {gpu_count} CUDA device(s) are "
                  f"visible (valid: cuda:0..cuda:{gpu_count - 1}). "
                  f"Check CUDA_VISIBLE_DEVICES.")
        gpu_dev = device

    use_gpu = gpu_dev is not None
    use_cuda = use_gpu and gpu_dev.startswith("cuda")
    use_xpu = use_gpu and gpu_dev.startswith("xpu")
    plan = DevicePlan(gpu_dev=gpu_dev, use_gpu=use_gpu, use_cuda=use_cuda,
                      use_xpu=use_xpu, requested=device,
                      all_gpus=(device == "all"), gpu_count=gpu_count)

    if verbose and device != "auto" and plan.name != device:
        print(f"[device] asked for {device!r}, using {plan.name!r}",
              flush=True)
    return plan


def prepare_inference(pack_dir: str | None = None, *, device: str = "auto",
                      max_memory_gb: float | None = None,
                      cpu_threads: int | None = 1, verbose: bool = True,
                      plan: DevicePlan | None = None) -> DevicePlan:
    """Resolve the device and put the memory ceiling in force.

    Every modality's load path starts here, so --max-memory-gb means the
    same thing whether the model is a 9B LLM, a diffusion transformer, a
    lip-sync UNet or a TTS decoder.

    pack_dir, when given, is checked for a manifest.json so a typo fails as
    "not a pack folder" instead of somewhere inside the loader.

    cpu_threads defaults to 1: qv_band's own kernel pool already saturates
    every core, and torch's default intra-op pool contends with it for the
    small slice of ops still on torch (measured 1.62 -> 1.70 tok/s forcing
    torch down to 1). Pass None to leave torch's threading alone.
    """
    from ai_engine.runtime.memlimit import apply_unified_memory_limit

    if pack_dir is not None:
        if not os.path.isdir(pack_dir):
            raise FileNotFoundError(f"pack folder does not exist: {pack_dir}")
        if not os.path.isfile(os.path.join(pack_dir, "manifest.json")):
            raise FileNotFoundError(
                f"no manifest.json in {pack_dir} (not a QV-band pack folder)")

    plan = plan or resolve_device(device, verbose=verbose)

    if not plan.use_gpu and cpu_threads:
        import torch
        torch.set_num_threads(cpu_threads)

    # Before the model loads, so the ceiling covers the weights too.
    apply_unified_memory_limit(max_memory_gb, plan.name, verbose=verbose)
    return plan


def load_timed(fn: Callable[..., T], *args, **kwargs) -> tuple[T, float]:
    """Call fn, return (result, elapsed_seconds). Every loader reports a
    load time, and they were each open-coding their own time.time() pair."""
    import time
    t0 = time.time()
    result = fn(*args, **kwargs)
    return result, time.time() - t0


def accelerator_stats(plan: DevicePlan) -> dict:
    """{'device', 'allocated_gb', 'peak_gb'} for CUDA or XPU; zeros on CPU.

    Replaces the `if device == "cuda"` string comparisons that made the image
    path report zero peak whenever the device was "cuda:1" or "auto".
    """
    acc = plan.accelerator()
    if acc is None:
        return {"device": "cpu", "allocated_gb": 0.0, "peak_gb": 0.0}
    try:
        i = plan.index                     # the planned card, not the current one (card 0 read 0 for "cuda:1")
        return {"device": plan.name,
                "allocated_gb": acc.memory_allocated(i) / 1e9,
                "peak_gb": acc.max_memory_allocated(i) / 1e9}
    except Exception:
        return {"device": plan.name, "allocated_gb": 0.0, "peak_gb": 0.0}


def memory_by_device() -> list[dict]:
    """For a server's /health: the memory of every device of this service, of all its TP ranks (qv_band device_memory)."""
    from qv_band.api import device_memory
    return device_memory()


def vram_used_bytes(plan: DevicePlan) -> int:
    """Live accelerator memory, or 0 on CPU. Used by the abort check so the
    ceiling is enforced on XPU too -- the previous CUDA-only poll left the
    ceiling registered but inert on Intel hardware."""
    acc = plan.accelerator()
    if acc is None:
        return 0
    try:
        return int(acc.memory_allocated())
    except Exception:
        return 0


__all__ = ["DEVICE_CHOICES", "DevicePlan", "resolve_device", "valid_device",
           "prepare_inference", "load_timed", "accelerator_stats", "memory_by_device",
           "vram_used_bytes"]
