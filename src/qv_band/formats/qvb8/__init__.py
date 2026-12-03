"""QVB8: per-row virtual-band packs. Calibration/pack writer (pack*.py, source_detect.py) and
readers (module.py, embedding.py, backends_experts.py, ...). The kernels are in backends/<hardware>/qvb8."""
from .module import QVBandLinearV8
__all__ = ["QVBandLinearV8"]
