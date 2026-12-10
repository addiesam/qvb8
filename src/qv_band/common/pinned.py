"""Page-locked host copies that cost exactly their bytes (torch's pin_memory() rounds every size up to a power of two)."""
from __future__ import annotations

import torch

from qv_band.backends import device as qdev

_PIN_FAIL_SAID = False


def pin_exact(t: "torch.Tensor") -> "torch.Tensor":
    """A pinned host copy of `t` that costs exactly its bytes. torch's pin_memory() goes through the caching host allocator:
    every size is rounded up to a power of two (a 0.6 GiB block takes 1 GiB) and freed blocks are kept by the allocator for
    good (measured on the V100: 3.0 GiB of blocks -> 5.0 GiB RSS, still 5.0 after del). Here: ordinary host memory, page-
    locked with cudaHostRegister, unlocked when the returned tensor goes (a view that outlives it is then just pageable)."""
    import weakref
    if t.is_pinned() or not qdev.is_available() or t.numel() == 0:
        return t
    base = torch.empty(t.numel() * t.element_size(), dtype=torch.uint8)
    out = base.view(t.dtype).view(t.shape)
    out.copy_(t.detach().to("cpu"))
    rc = qdev.host_register(base.data_ptr(), base.numel(), 0)
    if rc != 0:
        global _PIN_FAIL_SAID
        if not _PIN_FAIL_SAID:
            _PIN_FAIL_SAID = True
            print(f"[pinned] page-locking failed (error {rc}, {base.numel()} bytes): kept pageable", flush=True)
        return out
    weakref.finalize(out, _unregister, base)      # `base` stays alive until it is unlocked
    return out


def _unregister(base):
    qdev.host_unregister(base.data_ptr())
