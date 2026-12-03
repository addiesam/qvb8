"""Runtime calls for shared code, fixed when the process starts.

    from qv_band.backends import device as qdev
    qdev.synchronize(dev); qdev.empty_cache(); free, total = qdev.memory(dev); s = qdev.Stream(dev) ...

The same arguments as the torch.cuda function of the same purpose. At import this module looks up, ONCE, the
accelerator torch found on this machine (torch.cuda / torch.xpu / torch.npu, or none) and every function below calls
that runtime module directly: there is no per-call device-type test. One process drives one kind of hardware (a
mixed cluster = one process per machine, see design_doc/design.md section 3).

The Backend object of a device (bind_*, graphs, page-locking) is backends.open(dev); `get` is the same call.

host_step(fn): how shared code runs a step that needs the host (a network collective) inside a step that may be
captured: outside a capture it just runs fn; inside one, the graph cuts there and replays fn between the pieces.
"""
from __future__ import annotations

import threading

import torch

from qv_band.backends.base import detect, device_kind  # noqa: F401  (re-exported)

_CAPTURE = threading.local()          # the step graph being captured on this thread, if any


def host_step(fn) -> None:
    """Run fn() now, or, inside a graph capture, record it as a host step of that graph."""
    graph = getattr(_CAPTURE, "graph", None)
    if graph is None:
        fn()
    else:
        graph.host_step(fn)


def capturing() -> bool:
    return getattr(_CAPTURE, "graph", None) is not None


def captured_graph():
    """The step graph being captured on this thread, or None."""
    return getattr(_CAPTURE, "graph", None)


# Set by parallel/guard when several ranks run together: called for a graph that holds collectives.
graph_captured = None                 # (graph), after its capture
graph_replays = None                  # (graph), before every replay


def get(device=None):
    """The Backend for a device (default: this machine's accelerator, else the CPU)."""
    from qv_band.backends import open
    return open(device)


# -- the accelerator of this process, looked up once ----------------------------------------------------------------
_acc = detect()
RT = torch.get_device_module(_acc.type) if _acc is not None else None    # torch.cuda / torch.xpu / torch.npu / None
KIND = _acc.type if _acc is not None else "cpu"
OutOfMemoryError = torch.OutOfMemoryError


def __getattr__(name):
    """HW: this process's Backend. Resolved once, on first use, then a plain module attribute. Not at import: asking
    a CUDA card its generation initialises CUDA, which would break the fork workers of the pack builder."""
    if name != "HW":
        raise AttributeError(name)
    hw = get()
    if KIND == "cuda":
        kinds = {type(get(f"cuda:{i}")).__name__ for i in range(RT.device_count())}
        if len(kinds) > 1:
            raise RuntimeError(f"cards of different generations in one process ({sorted(kinds)}): run one process "
                               "per generation (CUDA_VISIBLE_DEVICES)")
    globals()["HW"] = hw
    return hw


def _d(dev):
    return dev.device if isinstance(dev, torch.Tensor) else dev


def is_available() -> bool:
    return RT is not None


if RT is not None:
    def synchronize(dev=None):            RT.synchronize(_d(dev))
    def empty_cache():                    RT.empty_cache()
    def allocated(dev=None):              return RT.memory_allocated(_d(dev))
    def reserved(dev=None):               return RT.memory_reserved(_d(dev))
    def peak(dev=None):                   return RT.max_memory_allocated(_d(dev))
    def reset_peak(dev=None):             RT.reset_peak_memory_stats(_d(dev))
    def current_stream(dev=None):         return RT.current_stream(_d(dev))
    def Stream(device=None, **kw):        return RT.Stream(device=_d(device), **kw)
    def stream(s):                        return RT.stream(s)
    def Event(**kw):                      return RT.Event(**kw)
    def set_device(dev):                  RT.set_device(_d(dev))
    def device_ctx(dev):                  return RT.device(_d(dev))
    def current_device():                 return RT.current_device()
    def device_count():                   return RT.device_count()
    def properties(dev=None):             return RT.get_device_properties(_d(dev))
    def pool_handle():                    return RT.graph_pool_handle()
    def manual_seed_all(seed):            RT.manual_seed_all(seed)

    if hasattr(RT, "mem_get_info"):
        _shared = {}

        def memory(dev=None):
            """(free, total). Where CPU and GPU share one memory (the dev GPU) the driver's free leaves out the file cache,
            which the kernel gives back when asked: free is then what the host can still hand out."""
            d = _d(dev)
            free, total = RT.mem_get_info(d)
            key = str(d)
            if key not in _shared:
                _shared[key] = bool(getattr(RT.get_device_properties(d), "is_integrated", False))
            if _shared[key]:
                import psutil
                free = max(free, min(total, psutil.virtual_memory().available))
            return free, total
    else:
        def memory(dev=None):
            total = RT.get_device_properties(_d(dev)).total_memory
            return total - RT.memory_reserved(_d(dev)), total

    if hasattr(RT, "set_per_process_memory_fraction"):
        def set_memory_fraction(fraction, dev=None):
            RT.set_per_process_memory_fraction(fraction, _d(dev))
            return True
    else:
        def set_memory_fraction(fraction, dev=None):
            return False

    # what this runtime lacks is a fixed no-op, chosen here once
    ipc_collect = getattr(RT, "ipc_collect", lambda: None)
    memory_snapshot = getattr(RT, "memory_snapshot", lambda: [])
    capturing_stream = getattr(RT, "is_current_stream_capturing", lambda: False)
    memory_stats = getattr(RT, "memory_stats", lambda dev=None: {})
    _prof = getattr(RT, "profiler", None)
    profiler_start = _prof.start if _prof is not None else (lambda: None)
    profiler_stop = _prof.stop if _prof is not None else (lambda: None)

    def host_register(ptr, nbytes, flags=0):
        return get().host_register(ptr, nbytes, flags)

    def host_unregister(ptr):
        get().host_unregister(ptr)
else:                                     # CPU only: nothing to wait for, no device memory
    def _none(*a, **k):                   return None
    synchronize = empty_cache = reset_peak = set_device = manual_seed_all = ipc_collect = _none
    profiler_start = profiler_stop = host_unregister = _none
    def allocated(dev=None):              return 0
    reserved = peak = allocated
    def current_stream(dev=None):         return None
    def Stream(device=None, **kw):        return None
    def Event(**kw):                      return None
    def stream(s):
        import contextlib
        return contextlib.nullcontext()
    device_ctx = stream
    def current_device():                 return 0
    def device_count():                   return 0
    def memory(dev=None):                 return get("cpu").memory()
    def set_memory_fraction(f, dev=None): return False
    def memory_stats(dev=None):           return {}
    def memory_snapshot():                return []
    def capturing_stream():               return False
    def host_register(ptr, nbytes, flags=0): return -1
    def properties(dev=None):             raise RuntimeError("no accelerator on this machine")
    def pool_handle():                    raise RuntimeError("no accelerator on this machine")


def runtime(dev=None):
    """torch's runtime module of this process's accelerator (None on a CPU-only machine)."""
    return RT
