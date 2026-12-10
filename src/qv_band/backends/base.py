"""The hardware interface: class Backend, complete, every op in plain torch (correct on any device, not fast).

A hardware is a subclass in backends/<hw>/ that overrides what it does faster (design_doc/tech_design.md,
section 5). Which subclass runs is decided ONCE, when the process starts (backends.open); nothing below asks the
device again. Arch variants are subclasses too (cuda: CudaSm70, CudaSm80, CudaSm121), never an `if`.

Two kinds of method:
  runtime      synchronize, streams, events, memory, host page-locking, step graphs, the collective kind
  bind_*       called when a layer is LOADED (or moved): returns the function that layer will call on every forward.
               Every choice that depends on the hardware or on the weight's shape is made here, not per call.
"""
from __future__ import annotations

import contextlib
import dataclasses
import os

import torch


@dataclasses.dataclass(frozen=True)
class Caps:
    """What a backend offers (read by loaders and launch checks at start-up)."""
    name: str = "base"
    native: str = ""                      # how its native code is built ("" = none)
    dtype: str = "fp32"                   # preferred compute dtype ("bf16" | "fp16" | "fp32")
    bf16: bool = True                     # bf16 math runs at full speed (False: V100 has no bf16 tensor cores)
    graphs: bool = False                  # step graphs (CUDA graphs)
    tensor_parallel: bool = False         # multi-card TP decode
    kv_caches: tuple = ("bf16",)          # --kv-cache presets that run
    dist_backend: str = "gloo"            # torch.distributed backend between cards of this kind
    packed_weights: bool = True           # the weight stays packed in device memory


def with_run_dtype(fn, run_dtype):
    """fn for a linear with this run_dtype (swap/run_dtype.py): an fp32 input is computed and returned in it. Called
    when the linear is bound. fn must return the dtype it is given. CUDA has the same rule in its own table."""
    if run_dtype is None:
        return fn
    into = {torch.float16: torch.float16, torch.bfloat16: torch.bfloat16, torch.float32: run_dtype,
            torch.float64: torch.float64}
    return lambda mod, x: fn(mod, x.to(into[x.dtype]))


# The ops that read no packed weight. Backend has each one in plain torch, under this name.
OPS = ("rmsnorm_zero_centered", "rmsnorm_gated", "swiglu", "clamped_swiglu", "rmsnorm_scaled", "rope_bthd",
       "gate_sigmoid")
TORCH_KERNELS = os.environ.get("QV_TORCH_KERNELS", "0") == "1"      # the launcher asks for the plain torch versions


def _op_supports(op: str, widest):
    def supports(spec, info):
        if widest is not None and spec.shape[-1] > widest:
            return f"rows of {spec.shape[-1]}; its kernel takes at most {widest}"
        if op == "rmsnorm_gated" and info.facts["weight"] not in (spec.dtype, "fp32"):
            return f"a {info.facts['weight']} weight with {spec.dtype} inputs"
        return None
    return supports


class Backend:
    caps = Caps()
    widest_row: dict = {}                 # op -> the longest row its kernel takes (a whole row is held in registers)

    # Fixed choices of this hardware (read as plain attributes of device.HW; a subclass overrides its own)
    v100_attention = False                # attention/v100_attn.cu
    wmma_kernels = False                  # backends/cuda/cuda_attn (attention on qvb8 KV, GDN prefill) instead of Triton
    mma_linear = False                    # qvb8 linear on m16n8k16 tensor cores (mma_multi)
    flash_attention = False               # the flash-attn library supports the card
    plain_conv1d = True                   # the causal_conv1d package has no kernel for it
    fused_max_query = 16                  # longest query of the fused qvb8 KV attention (None = any)
    moe_fused_max_tokens = 8              # fused qvb8 MoE kernel
    moe_loop_rows = 0                     # set by a model adapter: where there is no grouped kernel, the fused kernel serves rows up to this
                                          # many instead of the host-bound per-expert loop (0: moe_fused_max_tokens). Depends on the model's experts.
    moe_grouped_min_rows = 0              # first row count of the grouped tensor-core MoE kernel (0: not on this hardware)
    qvb8r_split = False                   # qvb8r: split _chunked calls on the tensor-core path
    qvb8r_chunk_mb = 512                  # qvb8r: decoded fp16 weight of one step when there are many rows
    qvbq_tensor_core = False              # qvbq: Triton dot kernels (else kernel_v100 / dequantised MoE)
    fp8_hw = False                        # hardware FP8 conversion
    qvbq_fp4 = False                      # qvbq: hardware NVFP4 (FP4 x FP4) tensor-core expert matmul (Blackwell)
    attn_stages = 1                       # Triton pipeline stages of Inkling's attention

    def __init__(self, dev: torch.device):
        self.dev = dev
        self.kind = dev.type
        self.rt = torch.get_device_module(dev.type) if dev.type != "cpu" else None

    def __repr__(self):
        return f"{type(self).__name__}({self.dev})"

    # -- runtime -------------------------------------------------------------------------------------------------
    def wmma_ext(self, device):
        """The compiled WMMA attention module for `device` on hardware that uses one, else None."""
        return None

    def load_kernels(self, devices) -> None:
        """Build or load this hardware's compiled kernels on every card of a model while it starts (a failure stops the
        start). None here."""

    def start(self) -> None:
        """Open the device (its driver context) now. Call it before loading weights into host memory: where the CPU
        and GPU share one memory (the dev GPU), the driver can fail to get its own buffers afterwards, with tens of GB free.
        Not in __init__: a process that opened CUDA cannot fork workers that use it."""
        if self.rt is not None:
            torch.empty(1, device=self.dev)
            self.synchronize()

    def synchronize(self) -> None:
        if self.rt is not None:
            self.rt.synchronize(self.dev)

    def stream(self):
        return None if self.rt is None else self.rt.Stream(self.dev)

    def current_stream(self):
        return None if self.rt is None else self.rt.current_stream(self.dev)

    def use(self, stream):
        return contextlib.nullcontext() if stream is None or self.rt is None else self.rt.stream(stream)

    def event(self, timing: bool = False):
        return None if self.rt is None else self.rt.Event(enable_timing=timing)

    def memory(self) -> tuple[int, int]:
        """(free, total) bytes of device memory; host RAM for the CPU."""
        if self.rt is None:
            import psutil
            vm = psutil.virtual_memory()
            return vm.available, vm.total
        if hasattr(self.rt, "mem_get_info"):
            return self.rt.mem_get_info(self.dev)
        total = self.rt.get_device_properties(self.dev).total_memory
        return total - self.rt.memory_reserved(self.dev), total

    def memory_report(self) -> dict:
        """This device's memory in GB (1e9 bytes). free: what can still be used on the whole device (plan_memory: where the
        CPU and the GPU share one memory, with the file cache that is freed when needed). total: the whole device. used: what
        this process's tensors take. held: what its allocator took (used and not yet given back). *_peak: the most
        so far. A figure this hardware or its driver cannot give is None; asking never fails."""
        def gb(read):
            try:
                return round(read() / 1e9, 2)
            except (RuntimeError, AttributeError, NotImplementedError):
                return None
        def free():
            n = self.plan_memory()
            return self.memory()[0] if n is None else n
        out = {"device": str(self.dev), "free_gb": gb(free), "total_gb": gb(lambda: self.memory()[1])}
        for name, stat in (("used_gb", "memory_allocated"), ("held_gb", "memory_reserved"),
                           ("used_peak_gb", "max_memory_allocated"), ("held_peak_gb", "max_memory_reserved")):
            out[name] = gb(lambda: getattr(self.rt, stat)(self.dev))
        return out

    def plan_memory(self) -> int | None:
        """Bytes the start check may use on this device. None: not known, so the check only prints what is needed."""
        return None

    def empty_cache(self) -> None:
        if self.rt is not None:
            self.rt.empty_cache()

    def host_register(self, ptr: int, nbytes: int, flags: int = 0) -> int:
        """Page-lock host memory; 0 = done. Non-zero where the hardware has no such call (memory stays pageable)."""
        return -1

    def host_unregister(self, ptr: int) -> None:
        pass

    def graph(self):
        """A step graph (capture / replay / pool). Only backends with Caps.graphs have one."""
        raise NotImplementedError(f"{self.caps.name}: no step graphs on this device; run the step eagerly")

    # -- bind (load time) ----------------------------------------------------------------------------------------
    def bind_linear(self, mod):
        """The forward function of a qvb8 packed linear on this hardware: fn(mod, x) -> y."""
        from qv_band.backends.generic.qvb8 import qvb8_linear_generic
        return with_run_dtype(qvb8_linear_generic, mod.run_dtype)

    # name -> (module, function). Plain torch has only the installers of the hybrid layers; their own code decides
    # once, at load, what this hardware takes (causal conv1d package or torch, fla or the WMMA kernels or torch).
    NAMED = {"hybrid.conv1d": ("qv_band.layers.conv1d", "prepare"),
             "hybrid.gdn_prefill": ("qv_band.kv.gdn_volta", "install"),
             "loop.cross_mix": ("qv_band.layers.loop_mix", "cross_mix")}

    def named_kernels(self) -> list:
        """Kernels that a model or the framework calls by name, not through a module (layers/bind.kernels): name ->
        function, as Kernel entries for fp16, bf16 and fp32. A model that needs one this hardware lacks stops at start."""
        import importlib
        from qv_band.core import Kernel, KernelKey
        out = []
        for name, (mod, fn) in self.NAMED.items():
            f = getattr(importlib.import_module(mod), fn)
            short = mod.rsplit(".", 1)[-1]
            out += [Kernel(KernelKey(name, "none", self.caps.name, dt), f"{short}.{fn}", f) for dt in ("fp16", "bf16", "fp32")]
        return out

    def kv_dequant(self, packed, bits, n, min_s, tau_s, hd, dtype):
        """(n // hd, hd) values of a packed qvb8 KV segment: min + id * tau per channel."""
        from qv_band.kv.codec import _unpack_dev
        ids = _unpack_dev(packed, bits, n).reshape(-1, hd)
        return (min_s + ids.to(torch.float32) * tau_s).to(dtype)

    def plain_plan(self, op: str):
        """Kernels for a layer whose weight is not packed (op: linear, conv1d, conv2d, conv3d): torch's own, on every
        hardware. Plain layers keep their own forward (it is this function); the plan only checks that a kernel exists
        and prints them."""
        from qv_band.core.specs import Kernel, KernelKey
        import torch.nn.functional as F
        return [Kernel(KernelKey(op, "plain", self.caps.name, dt), f"torch.{op}", getattr(F, op))
                for dt in ("fp16", "bf16", "fp32")]

    def linear_plan(self, head):
        """(kernels, facts) for the execution plan: every qvb8 linear kernel of this hardware, and what they need to
        know about the weight with this header (run/start_plan.py). Here: the generic torch decode, every row count."""
        from qv_band.backends.generic.qvb8 import qvb8_linear_generic
        from qv_band.core.specs import Kernel, KernelKey
        return [Kernel(KernelKey("linear", "qvb8", self.caps.name, dt), "generic", qvb8_linear_generic)
                for dt in ("fp16", "bf16", "fp32")], dict(cert=head.bf16_certified, gemm=head.bf16_gemm,
                                                           missing=head.fp16_table_missing)

    def use_plan(self, mod, binding):
        """The forward of a qvb8 linear that uses the functions of its plan (core.Binding)."""
        from qv_band.backends.generic.qvb8 import qvb8_linear_generic
        return with_run_dtype(qvb8_linear_generic, mod.run_dtype)

    def bind_qvb8r_linear(self, mod):
        """The forward function of a qvb8r linear on this hardware."""
        raise NotImplementedError(f"{self.caps.name}: there is no qvb8r linear kernel for this hardware")

    def qvb8r_linear_plan(self, head):
        """linear_plan for a qvb8r linear."""
        raise NotImplementedError(f"{self.caps.name}: there is no qvb8r linear kernel for this hardware")

    def use_qvb8r_plan(self, mod, binding):
        """use_plan for a qvb8r linear."""
        raise NotImplementedError(f"{self.caps.name}: there is no qvb8r linear kernel for this hardware")

    def bind_qvbq_linear(self, mod):
        """The forward function of a qvbq linear on this hardware."""
        raise NotImplementedError(f"{self.caps.name}: there is no qvbq linear kernel for this hardware")

    def qvbq_linear_plan(self, head):
        """linear_plan for a qvbq linear."""
        raise NotImplementedError(f"{self.caps.name}: there is no qvbq linear kernel for this hardware")

    def use_qvbq_plan(self, mod, binding):
        """use_plan for a qvbq linear."""
        raise NotImplementedError(f"{self.caps.name}: there is no qvbq linear kernel for this hardware")

    # kernels of one format, for this hardware. Each format module gets them here and imports no hardware code.
    def qvb8_kernels(self):
        """The compiled kernels that read qvb8 weights (the fused MoE experts use them)."""
        raise NotImplementedError(f"{self.caps.name}: there are no qvb8 expert kernels for this hardware")

    def bind_qvb8r_embedding(self, mod):
        """The function (module, row numbers) -> fp32 rows of a qvb8r embedding that rests on this device."""
        raise NotImplementedError(f"{self.caps.name}: there is no qvb8r embedding kernel for this hardware")

    def qvb8r_kernels(self):
        """The compiled kernels that read qvb8r weights: dense decode and embedding rows."""
        raise NotImplementedError(f"{self.caps.name}: there are no qvb8r kernels for this hardware")

    def qvbq_kernels(self):
        """The module with matmul_kernel, moe_align, small_matmul and dequant_expert for qvbq weights."""
        raise NotImplementedError(f"{self.caps.name}: there are no qvbq kernels for this hardware")

    def warm_kernels(self) -> None:
        """Build / load this hardware's compiled kernels now, on the calling thread (a model that later computes on a
        worker thread must not build them there). Nothing to build here."""

    def qvb8r_codec(self):
        """The CPU code of qvb8r (encoder, histograms, cut points, embedding rows in host memory): every machine."""
        from qv_band.backends.cpu.qvb8r import ext
        return ext()

    # offline pack tools (verification). The base versions run on the CPU with the format's own code, so a pack can be
    # made and checked on any machine; a Backend with kernels for them overrides them to be fast.
    def restore_qvb8(self, mod):
        """The whole fp32 weight of a qvb8 linear (escapes exact)."""
        import torch
        from qv_band.backends.generic.qvb8 import restore_all
        return restore_all(mod, torch.float32)

    def qvb8r_ids_equal(self, path: str, ids) -> bool:
        """True when every weight of the .qvb8r file restores to the value of `ids` (Q, P) with the file's bands and
        escapes: the file is decoded row by row on the CPU (the reader of embeddings in host memory)."""
        import numpy as np
        import torch
        from qv_band.formats.qvb8r.module import QVBandEmbeddingV8R
        emb = QVBandEmbeddingV8R.from_packfile(path, out_dtype=torch.float32, device="cpu")
        Q = int(emb.min_s.numel())
        mn, ts = emb.min_s.float(), emb.tau_s.float()
        for r0 in range(0, Q, 2048):
            r1 = min(Q, r0 + 2048)
            got = emb._in_ram(torch.arange(r0, r1))
            want = torch.from_numpy(np.ascontiguousarray(ids[r0:r1])).float() * ts[r0:r1, None] + mn[r0:r1, None]
            lo, hi = int(emb.esc_ptr[r0]), int(emb.esc_ptr[r1])
            if hi > lo:                                     # escapes: their exact values
                rows = torch.repeat_interleave(torch.arange(r0, r1), (emb.esc_ptr[r0 + 1:r1 + 1] - emb.esc_ptr[r0:r1]).long())
                want[rows - r0, emb.esc_col[lo:hi].long()] = emb.esc_val[lo:hi].float()
            if not torch.equal(got, want):
                return False
        return True

    def op_kernels(self) -> list:
        """The kernels of OPS for the plan (layers/bind.py). Plain torch is a kernel on the CPU. On other hardware it is
        used only when the launcher sets QV_TORCH_KERNELS=1, and then for every one of these ops."""
        from qv_band.core import Kernel, KernelKey
        out = []
        for op in OPS:
            fn, plain = getattr(type(self), op), getattr(Backend, op)
            if TORCH_KERNELS:
                fn = plain
            elif fn is plain and self.kind != "cpu":
                continue
            widest = None if fn is plain else self.widest_row.get(op)
            out += [Kernel(KernelKey(op, "none", self.caps.name, dt), fn.__qualname__.split(".")[0], fn,
                           supports=_op_supports(op, widest)) for dt in ("fp16", "bf16", "fp32")]
        return out

    def expert_kernels(self) -> list:
        """The kernels of a stack of qvb8 MoE experts, by token rows (QVBandExpertsV8.prepare)."""
        from qv_band.formats.qvb8.backends_experts import loop_kernel
        return [loop_kernel(self.caps.name)]

    def bind_embedding(self, mod):
        """The row decode of a qvb8 embedding: fn(mod, rows) -> (n, P) fp32."""
        return type(mod)._rows_torch

    def prepare_linear(self, mod) -> None:
        """Build what the bound forward needs beyond the pack (kernel library, row orders) once the model is loaded."""

    # -- ops: the arithmetic every hardware version reproduces ------------------------------------------------------
    @staticmethod
    def rmsnorm_zero_centered(x, weight, eps):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())).type_as(x)

    @staticmethod
    def rmsnorm_gated(x, gate, weight, eps):
        xf = x.float()
        y = weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)
        return (y * torch.nn.functional.silu(gate.float())).to(x.dtype)

    @staticmethod
    def swiglu(gate, up):
        return torch.nn.functional.silu(gate) * up

    @staticmethod
    def decode_linear(lin, dtype=torch.float16):
        """Dense (Q, P) weight of a qvb8 linear, restored once to fp16 or bf16 (convolutions, checks)."""
        from qv_band.backends.generic.qvb8 import restore_all
        return restore_all(lin, dtype)

    @staticmethod
    def clamped_swiglu(gate, up, t):
        """silu(min(gate, t)) * clamp(up, -t, t); t None or 0: no clamp."""
        if t:
            gate, up = gate.clamp(max=t), up.clamp(-t, t)
        return torch.nn.functional.silu(gate) * up

    @staticmethod
    def rmsnorm_scaled(x, weight, eps):
        xf = x.float()
        return weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)

    @staticmethod
    def attn_causal(q, k, v, scale, window=None, lse=False):
        """Causal attention, the queries being the last T of the S keys. q [B, T, H, D]; k, v [B, S, Hk, D] (Hk divides
        H); window: a query sees at most `window` earlier keys (None: all). Returns o [B, T, H, D] in q's dtype, and with
        lse also the log-sum-exp [B, H, T] fp32. torch: masked SDPA in chunks of query rows (no T x S matrix for
        the whole prompt); with lse the scores in fp32."""
        B, T, H, D = q.shape
        S, Hk = k.shape[1], k.shape[2]
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        i = torch.arange(S - T, S, device=q.device)[:, None]
        j = torch.arange(S, device=q.device)[None, :]
        if lse:
            r = H // Hk
            kf, vf = kt.repeat_interleave(r, 1).float(), vt.repeat_interleave(r, 1).float()
            s = (qt.float() @ kf.transpose(-1, -2)) * scale
            see = (j <= i) if window is None else (j <= i) & (i - j <= window)
            s = s.masked_fill(~see, float("-inf"))
            m = s.amax(-1, keepdim=True)
            p = torch.exp(s - m)
            l = p.sum(-1, keepdim=True)
            o = (p @ vf) / l
            return o.transpose(1, 2).to(q.dtype), (m + torch.log(l))[..., 0]
        out = torch.empty_like(q)
        step = max(1, (1 << 28) // max(1, S * H))       # query rows per chunk: a bounded mask and score buffer
        for r0 in range(0, T, step):
            ii = i[r0:r0 + step]
            see = (j <= ii) if window is None else (j <= ii) & (ii - j <= window)
            o = torch.nn.functional.scaled_dot_product_attention(qt[:, :, r0:r0 + step], kt, vt, attn_mask=see, scale=scale,
                                                                 enable_gqa=Hk != H)
            out[:, r0:r0 + step] = o.transpose(1, 2)
        return out

    @staticmethod
    def rope_qk(q, k, cos, sin):
        """q, k [B, heads, T, D]; cos, sin [B or 1, T, RD]: rotate-half RoPE on the first RD dims, the rest passed through."""
        cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        rd = cos.shape[-1]

        def half(x):
            return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
        qr, kr = q[..., :rd], k[..., :rd]
        return (torch.cat([qr * cos + half(qr) * sin, q[..., rd:]], dim=-1),
                torch.cat([kr * cos + half(kr) * sin, k[..., rd:]], dim=-1))

    @staticmethod
    def rope_bthd(x, cos, sin):
        """x (B, T, H, D), cos / sin (B, T, D): rotate-half RoPE in fp32, rounded to x's dtype."""
        c, s = cos.unsqueeze(2).float(), sin.unsqueeze(2).float()
        xf = x.float()
        a, b = xf.chunk(2, dim=-1)
        return (xf * c + torch.cat((-b, a), dim=-1) * s).to(x.dtype)

    @staticmethod
    def gate_sigmoid(out, gate):
        return out * torch.sigmoid(gate.float()).to(out.dtype)








    @staticmethod
    def kv_pack(ids, bits):
        from qv_band.kv.codec import pack_torch
        return pack_torch(ids, bits)

    @staticmethod
    def kv_unpack(packed, bits, n):
        from qv_band.kv.codec import unpack_torch
        return unpack_torch(packed, bits, n)


def detect():
    """This machine's accelerator (torch.device) or None. current_accelerator() alone reports what torch was BUILT
    for, present or not; its check_available=True touches the CUDA runtime, after which forked workers cannot use
    CUDA. device_count() asks NVML first and leaves fork usable."""
    acc = torch.accelerator.current_accelerator()
    return acc if acc is not None and torch.get_device_module(acc.type).device_count() > 0 else None


def device_kind(device) -> str:
    if isinstance(device, torch.Tensor):
        device = device.device
    return torch.device(device).type
