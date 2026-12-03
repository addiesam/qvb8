"""Huawei Ascend (torch_npu, device type "npu"). Kernels in Ascend C, built with CANN.

Status
  kernel/qvb8_gemv.cpp   qvb8 GEMV (x fp16, y fp32, M <= 16), weight kept packed. Passes CANN 9.2.2 CPU-debug mode
                         (310P3) on real pack tensors: tests/ascend/run_cpu_check.py. Scalar bit unpack, not tuned.
                         Simulator timing: tests/ascend/sim. Not launched from torch_npu yet, so every op runs the
                         base torch version (weight packed). Kept runnable, not tuned.
"""
from qv_band.backends.base import Backend, Caps


class AscendBackend(Backend):
    caps = Caps(name="ascend", native="CANN (Ascend C)", dtype="fp16", bf16=False, dist_backend="hccl")
