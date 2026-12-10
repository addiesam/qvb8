"""Intel GPU (torch +xpu). SYCL kernels, built on first use with oneAPI icpx (common/jit_ext.load_sycl_ext).

  qvb8/    linear, dense decode and embedding rows
  qvb8r/   the same for qvb8r
  ops/     RMSNorm, gated RMSNorm and SwiGLU (no packed weight)

Checked on an Arrow Lake iGPU (Core Ultra 5 225U); results in design_doc/project_plan.md.
"""
from __future__ import annotations

import os

import torch

from qv_band.backends.base import Backend, Caps, with_run_dtype


def _pointwise():
    from qv_band.common.jit_ext import load_sycl_ext
    return load_sycl_ext("fused_pointwise_sycl", [os.path.join(os.path.dirname(__file__), "ops", "pointwise_sycl.sycl")])


class XpuBackend(Backend):
    caps = Caps(name="xpu", native="oneAPI icpx (SYCL)", dtype="bf16", dist_backend="xccl", kv_caches=("bf16", "qvb8"))
    # graphs: torch.xpu.XPUGraph (xpu/graph.py) needs graph record / replay in the driver; the Arrow Lake iGPU has none

    def graph(self):
        from qv_band.backends.xpu.graph import XpuGraph
        return XpuGraph()

    def plan_memory(self):
        """The card's free memory, from its driver: the start checks warn when a plan needs more (they never refuse).
        None where the driver does not report it."""
        try:
            return self.memory()[0]
        except (RuntimeError, AttributeError, NotImplementedError):
            return None

    # Intel's Triton runs the Triton kernel of the fused qvb8 KV attention
    _T = "qv_band.backends.cuda."            # Triton kernels written for CUDA; Intel's Triton compiles them for XPU
    NAMED = {**Backend.NAMED, "kv.fused_split": (_T + "fused_attn_kernels", "fwd_split"),
             "kv.window_move": (_T + "static_decode_kernels", "window_move"),
             "kv.seal": (_T + "static_decode_kernels", "seal"),
             "kv.conv_commit": (_T + "static_decode_kernels", "conv_commit"),
             "kv.qvb8_gather": (_T + "static_decode_kernels", "qvb8_gather"),
             "kv.qvb8_kernel_for": (_T + "qvb8_attn", "kernel_for"),
             "kv.qvb8_attention": (_T + "qvb8_attn", "qvb8_attention"),
             "kv.qvb8_plan_line": (_T + "qvb8_attn", "plan_line"),
             "tp.gdn_fused": (_T + "tp_gdn_fused", "gdn_fused"), "tp.gdn_prep": (_T + "tp_gdn_fused", "gdn_prep"), "tp.conv_keep": (_T + "tp_gdn_fused", "conv_keep"),
             "tp.row_deterministic_norms": (_T + "tp_rownorm", "install"), "tp.add_norm": (_T + "tp_rownorm", "add_norm"), "tp.swiglu_mlp": (_T + "tp_mlp", "install"),
             "attn.causal_stripe": (_T + "sel_ids_attn", "causal_stripe_triton")}
    widest_row = {"rmsnorm_zero_centered": 16384, "rmsnorm_gated": 16384}
    qvb8r_chunk_mb = 8                    # 4M weights: the best size of the qvb8 kernel, whose fp32 copy is as large again

    def bind_linear(self, mod):
        from qv_band.backends.xpu import qvb8
        return with_run_dtype(qvb8.bind(mod, self.caps.name), mod.run_dtype)

    def linear_plan(self, head):
        from qv_band.backends.xpu import qvb8
        return qvb8.kernels(self.caps.name), dict(cert=head.bf16_certified, gemm=head.bf16_gemm,
                                                  missing=head.fp16_table_missing)

    def use_plan(self, mod, binding):
        return with_run_dtype(binding.functions["fp16"][1], mod.run_dtype)          # one SYCL entry takes every dtype and row count

    def bind_embedding(self, mod):
        from qv_band.backends.xpu import qvb8
        return qvb8.embedding_rows

    def qvb8r_kernels(self):
        from qv_band.backends.xpu import qvb8r
        return qvb8r.ext()

    def bind_qvb8r_linear(self, mod):
        from qv_band.backends.xpu import qvb8r
        return with_run_dtype(qvb8r.bind(mod, self.caps.name), mod.run_dtype)

    def qvb8r_linear_plan(self, head):
        from qv_band.backends.xpu import qvb8r
        return qvb8r.kernels(self.caps.name), qvb8r.facts_of(head)

    def use_qvb8r_plan(self, mod, binding):
        from qv_band.backends.xpu import qvb8r
        return with_run_dtype(qvb8r.use_plan(mod, binding), mod.run_dtype)

    def bind_qvb8r_embedding(self, mod):
        from qv_band.backends.xpu import qvb8r
        return qvb8r.embedding_rows

    def prepare_linear(self, mod):
        from qv_band.backends.xpu import qvb8
        qvb8.ext()                        # build / load the kernel now, not at the first forward

    @staticmethod
    def rmsnorm_zero_centered(x, weight, eps):
        if x.numel() == 0:
            return torch.empty_like(x)
        x2 = x.reshape(-1, x.shape[-1]).contiguous()
        return _pointwise().rmsnorm(x2, weight.contiguous(), float(eps)).reshape(x.shape)

    @staticmethod
    def rmsnorm_gated(x, gate, weight, eps):
        if x.numel() == 0:
            return torch.empty_like(x)
        x2, z2 = (t.reshape(-1, x.shape[-1]).contiguous() for t in (x, gate))
        return _pointwise().rmsnorm_gated(x2, z2, weight.contiguous(), float(eps),
                                          weight.dtype == x.dtype).reshape(x.shape)

    @staticmethod
    def rope_qk(q, k, cos, sin):
        from qv_band.backends.cuda.tp_rope import rope_qk
        return rope_qk(q, k, cos, sin)

    @staticmethod
    def swiglu(gate, up):
        if gate.numel() == 0:
            return torch.empty_like(gate)
        return _pointwise().swiglu(gate.contiguous(), up.contiguous())

    @staticmethod
    def decode_linear(lin, dtype=torch.float16):
        ei, ev = lin.escapes(dtype) if dtype == torch.bfloat16 else (lin.esc_idx, lin.esc_vals)
        from qv_band.backends.xpu.qvb8 import ext
        f = ext().decode_bf16 if dtype == torch.bfloat16 else ext().decode
        return f(lin.ids, lin.min_s, lin.nbits, lin.bit_off, lin.in_features, lin.tau_s, ei, ev)
