"""What formats/qvbq uses on CUDA (Backend.qvbq_kernels). An object, not this module: layers keep it, and a layer
must stay copyable and picklable."""
from types import SimpleNamespace

from qv_band.backends.cuda.qvbq.fp4_mm import fp4_matmul_for
from qv_band.backends.cuda.qvbq.sm70 import dequant_expert, small_matmul
from qv_band.backends.cuda.qvbq.triton_mm import matmul_kernel, moe_align


def matmul_kernel_for(*ws):
    """The kernel for these weights, decided once when the layer is built: the hardware FP4 path when every weight is
    an NVFP4 recipe on a card with NVFP4 cores and the run asked for it (QV_QVBQ_FP4=1); the Triton decode kernel
    otherwise. A start-up choice, never a runtime switch (rules.md)."""
    return fp4_matmul_for(*ws) or matmul_kernel()


KERNELS = SimpleNamespace(dequant_expert=dequant_expert, matmul_kernel=matmul_kernel,
                          matmul_kernel_for=matmul_kernel_for, moe_align=moe_align,
                          small_matmul=small_matmul)
