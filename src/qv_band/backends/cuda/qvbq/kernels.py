"""What formats/qvbq uses on CUDA (Backend.qvbq_kernels). An object, not this module: layers keep it, and a layer
must stay copyable and picklable."""
from types import SimpleNamespace

from qv_band.backends.cuda.qvbq.sm70 import dequant_expert, small_matmul
from qv_band.backends.cuda.qvbq.triton_mm import matmul_kernel, moe_align

KERNELS = SimpleNamespace(dequant_expert=dequant_expert, matmul_kernel=matmul_kernel, moe_align=moe_align,
                          small_matmul=small_matmul)
