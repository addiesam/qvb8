"""The CPU side of qvb8r, built on its own with the C++ compiler (no GPU toolkit): the encoder and its histograms
(pack tools), cut points (TP cutting) and embedding rows read in host memory. The same source as the CUDA build
(backends/cuda/qvb8r/qvb8r_cpu.cpp), so both give the same bytes. Every Backend hands it out (Backend.qvb8r_codec)."""
import os

_HERE = os.path.dirname(__file__)
_SRC = os.path.join(os.path.dirname(os.path.dirname(_HERE)), "cuda", "qvb8r", "qvb8r_cpu.cpp")


def ext():
    from qv_band.common.jit_ext import load_cpu_ext
    return load_cpu_ext("qvb8r_cpu", [_SRC, os.path.join(_HERE, "qvb8r_cpu_bind.cpp")],
                        cflags=["-O3", "-fopenmp"], ldflags=["-fopenmp"])
