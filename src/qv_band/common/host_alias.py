"""A pinned host-RAM buffer seen as a CUDA tensor (UVA): kernels, copy_ and indexing work on it unchanged, every access
goes over PCIe (a the dev GPU shares one memory: no cost). Used where a buffer must be far larger than the card can spare
(the static decode KV ids, --kv-host). The pinned allocation lives as long as any view of the returned tensor does."""
from __future__ import annotations

import ctypes

import torch

_CODE = {torch.uint8: (1, 8), torch.int8: (0, 8), torch.float16: (2, 16), torch.bfloat16: (4, 16), torch.float32: (2, 32)}


class _Dev(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _Type(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _Tensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _Dev), ("ndim", ctypes.c_int32), ("dtype", _Type),
                ("shape", ctypes.POINTER(ctypes.c_int64)), ("strides", ctypes.POINTER(ctypes.c_int64)),
                ("byte_offset", ctypes.c_uint64)]


class _Managed(ctypes.Structure):
    _fields_ = [("dl_tensor", _Tensor), ("manager_ctx", ctypes.c_void_p), ("deleter", ctypes.c_void_p)]


_LIVE: dict[int, tuple] = {}                       # struct address -> (pinned tensor, struct, shape, strides): freed by the deleter
_Deleter = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


@_Deleter
def _release(addr):                                # torch drops the last view of the alias: now the pinned memory may go
    _LIVE.pop(addr, None)


_api = ctypes.pythonapi
_api.PyCapsule_New.restype = ctypes.py_object
_api.PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]


def host_tensor(shape, dtype, device) -> torch.Tensor:
    """Zero-filled pinned host memory of this shape, as a tensor on `device` (a CUDA device)."""
    dev = torch.device(device)
    host = torch.zeros(tuple(shape), dtype=dtype, device="cpu", pin_memory=True)
    if dev.type != "cuda":
        return host
    code, bits = _CODE[dtype]
    shp = (ctypes.c_int64 * host.dim())(*host.shape)
    st = (ctypes.c_int64 * host.dim())(*host.stride())
    m = _Managed()
    m.dl_tensor = _Tensor(host.data_ptr(), _Dev(2, dev.index or 0), host.dim(), _Type(code, bits, 1), shp, st, 0)
    m.manager_ctx = None
    m.deleter = ctypes.cast(_release, ctypes.c_void_p).value
    cap = _api.PyCapsule_New(ctypes.addressof(m), b"dltensor", None)
    _LIVE[ctypes.addressof(m)] = (host, m, shp, st)       # the pinned allocation lives until the deleter runs
    return torch.from_dlpack(cap)
