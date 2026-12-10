"""XPU step graph: torch.xpu.XPUGraph, the same pieces as backends/cuda/graph.CudaGraph (a host step inside the captured
code -- a cross-machine collective -- splits it: graph, host step, graph, ...; one memory pool, replayed in order)."""
from __future__ import annotations

import contextlib

import torch

from qv_band.backends import device as _device


class XpuGraph:
    def __init__(self):
        self.parts = []                    # XPUGraph pieces and host callables, in order
        self._pool = None
        self.collectives, self.number = False, None      # set by parallel/guard

    @contextlib.contextmanager
    def capture(self, stream=None, pool=None, capture_error_mode: str = "global"):
        if _device.capturing():
            raise RuntimeError("XpuGraph.capture inside another capture")
        if stream is None:
            stream = torch.xpu.Stream()
            stream.wait_stream(torch.xpu.current_stream())
        self._pool = pool
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
        with torch.xpu.stream(stream):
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
        self._open = torch.xpu.XPUGraph()
        if self._pool is not None:
            self._open.capture_begin(pool=self._pool)
        else:
            self._open.capture_begin()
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
            if isinstance(part, torch.xpu.XPUGraph):
                part.replay()
            else:
                part()
