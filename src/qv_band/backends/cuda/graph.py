"""CUDA step graph. On one machine it is exactly one torch.cuda.CUDAGraph.
A host step inside the captured code (backends.device.host_step: a cross-machine gloo collective) splits it:
graph, host step, graph, ... -- the computation and the NCCL inside a machine stay captured. All pieces share one
memory pool and replay in capture order; a tensor a host step reads or writes is held by that step, so its address
stays its own."""
from __future__ import annotations

import contextlib

import torch

from qv_band.backends import device as _device


class CudaGraph:
    def __init__(self):
        self.parts = []                    # CUDAGraph pieces and host callables, in order
        self._pool = None
        self.collectives, self.number = False, None      # set by parallel/guard

    @contextlib.contextmanager
    def capture(self, stream=None, pool=None, capture_error_mode: str = "global"):
        if _device.capturing():
            raise RuntimeError("CudaGraph.capture inside another capture")
        if stream is None:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
        self._pool, self._mode = pool, capture_error_mode
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch._C._host_emptyCache()       # as torch.cuda.graph: a cached pinned block freed inside a capture asserts
        with torch.cuda.stream(stream):
            self._begin()
            _device._CAPTURE.graph = self
            try:
                yield self
            finally:
                _device._CAPTURE.graph = None
                self._open.capture_end()
        if self.collectives and _device.graph_captured is not None:
            _device.graph_captured(self)

    def _begin(self):
        self._open = torch.cuda.CUDAGraph()
        kw = {"capture_error_mode": self._mode}
        if self._pool is not None:
            kw["pool"] = self._pool
        self._open.capture_begin(**kw)
        self.parts.append(self._open)

    def host_step(self, fn):
        """Called by backends.device.host_step during capture: end this piece, keep fn, start the next piece."""
        self._open.capture_end()
        if self._pool is None:
            self._pool = self._open.pool()
        self.parts.append(fn)
        self._begin()

    def pool(self):
        return self.parts[0].pool()

    def replay(self):
        if self.number is not None:
            _device.graph_replays(self)
        self.run()

    def run(self):
        for part in self.parts:
            if isinstance(part, torch.cuda.CUDAGraph):
                part.replay()
            else:
                part()
