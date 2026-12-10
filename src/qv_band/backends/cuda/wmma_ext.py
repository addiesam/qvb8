"""The WMMA attention kernels (backends/cuda/cuda_attn/qvattn_cuda.cu) for cards before sm_80, where Triton's tl.dot has
no tensor-core path and runs ~50x slower. The card type decides (backend caps wmma_kernels): no switch. Kernels that
cannot be built are an error; they are never replaced by slower ones."""
from __future__ import annotations

import os

import torch

from qv_band.backends import device as qdev

_EXT: dict = {}


def head_dim_of(config) -> int:
    return getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads


def ext(device):
    """The compiled module for `device`, or None on a card that does not use them."""
    idx = torch.device(device).index
    if idx is None:                                      # "cuda" = the current card, not card 0
        idx = qdev.current_device()
    if idx not in _EXT:
        e = None
        if qdev.HW.wmma_kernels:
            from qv_band.common.jit_ext import load_cuda_ext
            d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda_attn")
            e = load_cuda_ext("qvattn_cuda", [os.path.join(d, "qvattn_cuda.cu")], cflags=["-O3"],
                              cuda_cflags=["-O3", "--use_fast_math"], device=idx)
        _EXT[idx] = e
    return _EXT[idx]


def load_kernels(devices) -> None:
    """Build or load the kernels of every card of a model while it starts, so a failure stops the start."""
    for d in sorted({str(d) for d in devices}):
        ext(d)
