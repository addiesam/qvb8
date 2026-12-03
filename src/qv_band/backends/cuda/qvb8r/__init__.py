"""The CUDA kernels that read qvb8r weights, and the CPU embedding reader and encoder built with them."""
import os


def ext():
    """The extension for the current GPU, built on first use and cached per source / GPU arch / torch
    (common/jit_ext.py): no setup step."""
    from qv_band.common.jit_ext import load_cuda_ext
    here = os.path.dirname(__file__)
    # per current card (jit_ext caches per device); no --use_fast_math: fmaf(id, tau, min) and its fp16 rounding
    # must match the certification
    return load_cuda_ext("qvb8r_cuda", [os.path.join(here, "qvb8r_cuda.cu"), os.path.join(here, "qvb8r_cpu.cpp")],
                         cflags=["-O3", "-fopenmp"], cuda_cflags=["-O3"], ldflags=["-fopenmp"])
