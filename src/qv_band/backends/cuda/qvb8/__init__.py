"""The CUDA kernels that read qvb8 weights.

  qvb8_cuda.cu           decode, GEMV, mma (sm_80+), fused MoE experts
  qvb8_wmma_sm70.cu      V100 tensor cores, up to 16 rows (wmma.py)
  linear.py              the kernels of a linear and which row counts each one takes
  row_order.py           the extra data of the mma kernel, kept with the weight
"""
from __future__ import annotations

import os


def ext():
    """The qvb8 CUDA extension for the current card, built on first use (common/jit_ext.py).

    The build is keyed on the source, the card and this interpreter's torch, so it can never be a stale or mismatched
    binary (both used to happen: an unrebuilt .cu gave an all-black image, a .so from another venv failed with an
    undefined symbol). A missing toolkit raises. jit_ext caches per card, so this is not kept in a global.
    """
    from qv_band.common.jit_ext import load_cuda_ext
    return load_cuda_ext("qvb8_cuda", [os.path.join(os.path.dirname(__file__), "qvb8_cuda.cu")],
                         cflags=["-O3"], cuda_cflags=["-O3", "--use_fast_math"])
