"""NVIDIA. One class per GPU generation; backends.open() picks the class once at start-up from the card's compute
capability, so no code below ever asks "sm_70 or sm_80" again.

    CudaBackend      common CUDA: page-locked host memory, CUDA graphs (cuda/graph.py), NCCL
    CudaSm70         V100 (and other sm_7x): fp16, no bf16 tensor cores
    CudaSm75         sm_71..79
    CudaSm80 / 89    Ampere: bf16 / Ada, Hopper and newer: FP8 conversion
    CudaSm121        the dev GPU

The kernels themselves stay where they are (formats/*/backends/cuda_*, kv/, attention/); a class returns them from
its bind_* methods. Step F4 of design_doc/project_plan.md moves the remaining sm_70 / sm_80 choices that are
still made at call sites into these classes.
"""
from __future__ import annotations

import dataclasses

import torch

from qv_band.backends.base import Backend, Caps


class CudaBackend(Backend):
    caps = Caps(name="cuda", native="nvcc", dtype="bf16", graphs=True, tensor_parallel=True, dist_backend="nccl",
                kv_caches=("bf16", "int8", "qvb8"))

    # defaults = before Ampere
    wmma_kernels, plain_conv1d, fused_max_query = True, True, None

    widest_row = {"rmsnorm_zero_centered": 16384, "rmsnorm_gated": 16384}


    def __init__(self, dev):
        super().__init__(dev)
        self.cc = tuple(torch.cuda.get_device_capability(dev))     # (major, minor): kernel builds read it here

    def host_register(self, ptr, nbytes, flags=0):
        cr = torch.cuda.cudart()
        rc = int(cr.cudaHostRegister(ptr, nbytes, flags))
        if rc != 0:
            cr.cudaGetLastError()          # clear it: a sticky error would fail the next CUDA call
        return rc

    def host_unregister(self, ptr):
        torch.cuda.cudart().cudaHostUnregister(ptr)

    def graph(self):
        from qv_band.backends.cuda.graph import CudaGraph
        return CudaGraph()

    def bind_linear(self, mod):
        from qv_band.backends.cuda.qvb8 import linear
        return linear.bind(mod, self.caps.name, self.mma_linear)

    def plan_memory(self):
        free = self.memory()[0]
        if torch.cuda.get_device_properties(self.dev).is_integrated:
            import psutil
            free = max(free, psutil.virtual_memory().available)
        return free

    def linear_plan(self, head):
        from qv_band.backends.cuda.qvb8 import linear
        return linear.kernels(self.caps.name, self.mma_linear), linear.facts_of(head, self.mma_linear)

    def use_plan(self, mod, binding):
        from qv_band.backends.cuda.qvb8 import linear
        tables = {linear.DTYPES[dt]: fns for dt, fns in binding.functions.items()}
        tables[torch.float64] = tables[torch.float32]
        return linear.attach(mod, binding.facts, linear.with_run_dtype(tables, mod.run_dtype))

    def bind_qvb8r_linear(self, mod):
        from qv_band.backends.cuda.qvb8r import linear
        return linear.bind(mod, self.caps.name, self.qvb8r_split)

    def qvb8r_linear_plan(self, head):
        from qv_band.backends.cuda.qvb8r import linear
        return linear.kernels(self.caps.name, self.qvb8r_split), linear.facts_of(head)

    def use_qvb8r_plan(self, mod, binding):
        from qv_band.backends.cuda.qvb8r import linear
        return linear.use_plan(mod, binding)

    def bind_qvbq_linear(self, mod):
        from qv_band.backends.cuda.qvbq import linear
        return linear.bind(mod, self.caps.name)

    def qvbq_linear_plan(self, head):
        from qv_band.backends.cuda.qvbq import linear
        return linear.kernels(self.caps.name), linear.facts_of(head)

    def use_qvbq_plan(self, mod, binding):
        from qv_band.backends.cuda.qvbq import linear
        return linear.use_plan(mod, binding)

    def expert_kernels(self):
        from qv_band.core import Kernel
        from qv_band.formats.qvb8.backends_experts import run_fused, run_grouped
        kernels = super().expert_kernels()
        top = self.moe_fused_max_tokens if self.moe_grouped_min_rows or not self.moe_loop_rows else self.moe_loop_rows
        out = kernels + [Kernel(kernels[0].key, "fused", run_fused, rows=(1, top), priority=1,
                                supports=lambda spec, info: info.facts["fused"])]
        if self.moe_grouped_min_rows:        # tensor-core grouped kernel: each distinct expert is read once for all its tokens
            out.append(Kernel(kernels[0].key, "grouped", run_grouped, rows=(self.moe_grouped_min_rows, self.moe_fused_max_tokens),
                              priority=2,
                              supports=lambda spec, info: info.facts["fused"] and not info.facts.get("host") and spec.shape[2] % 128 == 0 and (spec.shape[1] // 2) % 128 == 0))   # (not with --expert-host)
        return out

    def start(self):
        super().start()
        from qv_band.backends.cuda import fla_tiles
        fla_tiles.install(self)                 # before fla is imported: its tiles are read from files, never timed

    def wmma_ext(self, device):
        from qv_band.backends.cuda.wmma_ext import ext
        return ext(device)

    def load_kernels(self, devices) -> None:
        from qv_band.backends.cuda.wmma_ext import load_kernels
        load_kernels(devices)                   # the WMMA attention kernels where the card uses them (wmma_kernels)

    def qvb8_kernels(self):
        from qv_band.backends.cuda.qvb8 import ext
        return ext()

    def bind_qvb8r_embedding(self, mod):
        from qv_band.backends.cuda.qvb8r import ext
        return lambda mod, rows: ext().embed_rows_cuda(rows, *mod._tables(), mod.embedding_dim)

    def qvb8r_kernels(self):
        from qv_band.backends.cuda.qvb8r import ext
        return ext()

    def warm_kernels(self) -> None:
        from qv_band.backends.cuda.qvb8 import ext
        ext()

    def qvb8r_codec(self):
        """The qvb8r CPU code is part of the CUDA build (same source), which the release ships prebuilt."""
        from qv_band.backends.cuda.qvb8r import ext
        return ext()

    def restore_qvb8(self, mod):
        from qv_band.backends.cuda.qvb8 import ext
        return ext().decode(mod.ids, mod.min_s, mod.nbits, mod.bit_off, mod.in_features, mod.tau_s,
                            *mod.escapes(torch.bfloat16)).float()          # fp32: the full escape list, as the base

    def qvb8r_ids_equal(self, path: str, ids) -> bool:
        """Every id of the file decoded on the card and compared."""
        import numpy as np
        import torch
        from qv_band.backends.cuda.qvb8r import ext
        from qv_band.formats.qvb8r import container as QF
        from qv_band.formats.qvb8r.module import WPB
        back = QF.read(path)
        tab, tiles, words, off = QF.runtime_tables(back)
        T = lambda a: torch.from_numpy(np.array(a, copy=True)).to(self.dev)      # noqa: E731
        got = ext().ids(int(back["P"]), T(words.view(np.int32)), T(off), T(back["states"].view(np.int64)), T(tiles),
                        T(QF.blocks_for(tiles, WPB)), T(tab.view(np.int32)), T(back["perm"]), T(back["min_s"]),
                        T(back["tau_s"]), T(back["drow"].astype(np.int32)))
        ok = bool((got == torch.from_numpy(ids.astype(np.int16)).to(got.device)).all().item())
        del got
        return ok

    def qvbq_kernels(self):
        from qv_band.backends.cuda.qvbq.kernels import KERNELS
        return KERNELS

    def prepare_linear(self, mod):
        from qv_band.backends.cuda.qvb8 import ext
        ext()                             # build / load the kernels now, not at the first forward

    @staticmethod
    def rmsnorm_zero_centered(x, weight, eps):
        from qv_band.backends.cuda.pointwise import rmsnorm_zero_centered as f
        return f(x, weight, eps)

    @staticmethod
    def rmsnorm_gated(x, gate, weight, eps):
        from qv_band.backends.cuda.pointwise import rmsnorm_gated as f
        return f(x, gate, weight, eps)

    @staticmethod
    def rope_qk(q, k, cos, sin):
        from qv_band.backends.cuda.tp_rope import rope_qk
        return rope_qk(q, k, cos, sin)

    @staticmethod
    def swiglu(gate, up):
        from qv_band.backends.cuda.pointwise import swiglu as f
        return f(gate, up)


    @staticmethod
    def decode_linear(lin, dtype=torch.float16):
        from qv_band.backends.cuda.qvb8 import ext
        ei, ev = lin.escapes(dtype) if dtype == torch.bfloat16 else (lin.esc_idx, lin.esc_vals)
        f = ext().decode_bf16 if dtype == torch.bfloat16 else ext().decode
        return f(lin.ids, lin.min_s, lin.nbits, lin.bit_off, lin.in_features, lin.tau_s, ei, ev)

    @staticmethod
    def clamped_swiglu(gate, up, t):
        from qv_band.backends.cuda.fused_pointwise import mlp_act
        return mlp_act(gate, up, t)

    @staticmethod
    def rmsnorm_scaled(x, weight, eps):
        from qv_band.backends.cuda.fused_pointwise import rms_norm
        return rms_norm(x, weight, eps)

    @staticmethod
    def rope_bthd(x, cos, sin):
        from qv_band.backends.cuda.fused_pointwise import rope_bthd
        return rope_bthd(x, cos, sin)

    @staticmethod
    def gate_sigmoid(out, gate):
        from qv_band.backends.cuda.fused_pointwise import gate_sigmoid
        return gate_sigmoid(out, gate)








    # name -> (module in backends/cuda, function): the kernels models and the framework call by name
    _C = "qv_band.backends.cuda."
    NAMED = {**Backend.NAMED,
             "inkling.rms": (_C + "fused_rownorm", "rms"), "inkling.l2clip": (_C + "fused_rownorm", "l2clip"),
             "inkling.block_residual": (_C + "fused_rownorm", "block_residual"),
             "inkling.gate_in": (_C + "fused_rownorm", "gate_in"), "inkling.gate_norm": (_C + "fused_rownorm", "gate_norm"),
             "inkling.short_conv1": (_C + "fused_short_conv", "short_conv1"),
             "inkling.short_conv_r": (_C + "fused_short_conv", "short_conv_r"),
             "inkling.attention": (_C + "inkling_attention", "inkling_attention"),
             "dspark.fold_logits": (_C + "fold_logits", "fold_logits"),
             "loop.cross_mix": (_C + "fused_loop_mix", "cross_mix"), "tp.gdn_fused": (_C + "tp_gdn_fused", "gdn_fused"), "tp.gdn_prep": (_C + "tp_gdn_fused", "gdn_prep"), "tp.conv_keep": (_C + "tp_gdn_fused", "conv_keep"),
             "tp.row_deterministic_norms": (_C + "tp_rownorm", "install"), "tp.add_norm": (_C + "tp_rownorm", "add_norm"), "tp.swiglu_mlp": (_C + "tp_mlp", "install"),
             # KV caches and the attention over them
             "kv.window_move": (_C + "static_decode_kernels", "window_move"),
             "kv.seal": (_C + "static_decode_kernels", "seal"),
             "kv.conv_commit": (_C + "static_decode_kernels", "conv_commit"),
             "kv.qvb8_gather": (_C + "static_decode_kernels", "qvb8_gather"),
             # n-stream gated residual (layers/gated_residual.py): one pass each
             "gated_residual.grouped_rms": (_C + "gated_residual_kernels", "grouped_rms"),
             "gated_residual.mix_mean": (_C + "gated_residual_kernels", "mix_mean"),
             "gated_residual.add_inject": (_C + "gated_residual_kernels", "add_inject"),
             # one-pass replacements of torch op chains in a decode / verify step (fused_step_kernels.py)
             "gated_residual.gate_post": (_C + "fused_step_kernels", "gate_post"),
             "moe.route_topk": (_C + "fused_step_kernels", "route_topk"),
             "gdn.gates": (_C + "fused_step_kernels", "gdn_gates"),
             "gdn.conv": (_C + "fused_step_kernels", "gdn_conv"),
             "gdn.out": (_C + "fused_step_kernels", "gdn_out"),
             "gdn.recurrent": (_C + "fused_step_kernels", "gdn_recurrent"),
             "attn.rms_rope": (_C + "fused_step_kernels", "rms_rope"),
             "attn.masked_softmax": (_C + "fused_step_kernels", "masked_softmax"),
             "attn.gate_mul": (_C + "fused_step_kernels", "gate_mul"),
             "attn.index_scores": (_C + "fused_step_kernels", "index_scores"),
             "attn.select_idx": (_C + "fused_step_kernels", "select_idx"),
             "attn.selected_ids": (_C + "sel_ids_attn", "selected_ids_attention"),
             "attn.causal_stripe": (_C + "sel_ids_attn", "causal_stripe_wmma"),
             "moe.silu_mul": (_C + "fused_step_kernels", "silu_mul"),
             "moe.shared_add": (_C + "fused_step_kernels", "shared_add"),
             "kv.qvb8_kernel_for": (_C + "qvb8_attn", "kernel_for"),
             "kv.qvb8_attention": (_C + "qvb8_attn", "qvb8_attention"),
             "kv.qvb8_plan_line": (_C + "qvb8_attn", "plan_line"),
             "kv.fused_split": (_C + "fused_attn_kernels", "fwd_split")}

    @staticmethod
    def kv_dequant(packed, bits, n, min_s, tau_s, hd, dtype):
        from qv_band.backends.cuda import codec_kernels
        if not 1 <= bits <= 16:
            return Backend.kv_dequant(packed, bits, n, min_s, tau_s, hd, dtype)
        return codec_kernels.dequant(packed, bits, n, min_s, tau_s, hd, dtype)

    @staticmethod
    def kv_pack(ids, bits):
        from qv_band.backends.cuda import codec_kernels
        return codec_kernels.pack(ids, bits)

    @staticmethod
    def kv_unpack(packed, bits, n):
        from qv_band.backends.cuda import codec_kernels
        return codec_kernels.unpack(packed, bits, n).to(torch.int64)


class CudaSm75(CudaBackend):              # Volta's successors without its attention kernel
    caps = dataclasses.replace(CudaBackend.caps, name="cuda.sm75", dtype="fp16", bf16=False)


class CudaSm70(CudaSm75):                 # V100
    caps = dataclasses.replace(CudaSm75.caps, name="cuda.sm70", native="nvcc (CUDA <= 12.x)")
    v100_attention = True


class CudaSm80(CudaBackend):              # Ampere
    caps = dataclasses.replace(CudaBackend.caps, name="cuda.sm80")
    NAMED = {**CudaBackend.NAMED, "attn.causal_stripe": (CudaBackend._C + "sel_ids_attn", "causal_flash")}
    wmma_kernels, plain_conv1d, fused_max_query = False, False, 16
    mma_linear = flash_attention = qvb8r_split = qvbq_tensor_core = True
    moe_fused_max_tokens, attn_stages = 64, 2

    @staticmethod
    def attn_causal(q, k, v, scale, window=None, lse=False):
        from flash_attn import flash_attn_func
        r = flash_attn_func(q, k, v, softmax_scale=scale, causal=True, window_size=(-1, -1) if window is None else (window, 0),
                            return_attn_probs=lse)
        return (r[0], r[1]) if lse else r
    moe_grouped_min_rows = 6              # measured on the dev GPU (cold weights): equal at 5 rows, -15% at 9, -42% at 16


class CudaSm89(CudaSm80):                 # Ada, Hopper and newer
    caps = dataclasses.replace(CudaSm80.caps, name="cuda.sm89")
    fp8_hw = True


class CudaSm121(CudaSm89):                # the dev GPU
    caps = dataclasses.replace(CudaSm89.caps, name="cuda.sm121")
    qvbq_fp4 = True                       # NVFP4 tensor cores; the expert matmul uses them when QV_QVBQ_FP4=1

    def start(self):
        """The driver needs contiguous memory to open CUDA. CPU and GPU share one memory here, and a large file cache
        can leave it in small pieces (opening CUDA failed; about two minutes later, 73 GB was available
        but no free block of 4 MB). Filling 1 GB of huge pages makes the kernel join free memory; then it is freed."""
        _join_free_memory(1 << 30)
        super().start()


def _join_free_memory(nbytes: int) -> None:
    import mmap
    m = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    try:
        m.madvise(mmap.MADV_HUGEPAGE)
        for at in range(0, nbytes, 2 << 20):
            m[at] = 1
    finally:
        m.close()


def backend_class(dev: torch.device) -> type:
    """The class for this card's generation (the only place that asks the card for it)."""
    cc = tuple(torch.cuda.get_device_capability(dev))
    if cc == (12, 1):
        return CudaSm121
    for least, cls in (((8, 9), CudaSm89), ((8, 0), CudaSm80), ((7, 1), CudaSm75), ((7, 0), CudaSm70)):
        if cc >= least:
            return cls
    return CudaBackend
