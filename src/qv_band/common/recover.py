"""After a request failed: give back what it held, so the next request starts with the same free memory, and end the
process when its device no longer computes.

A Python traceback keeps every frame of the failed call alive, and with the frames their tensors. Dropping the
exception is not enough while something still points at it (a job record, another error raised from it)."""
from __future__ import annotations

import gc
import os
import sys
import time
import traceback

import torch

EXIT_CODE = 75                                   # "temporary failure": the launcher starts the service again


def is_oom(e: BaseException | None) -> bool:
    """Out of memory on a card or on the host, also one that another process or machine reported as text."""
    if e is None:
        return False
    if isinstance(e, (torch.OutOfMemoryError, MemoryError)):
        return True
    text = str(e).lower()
    return "out of memory" in text or "outofmemoryerror" in text or "can't allocate memory" in text


def clear_frames(e: BaseException | None) -> None:
    """Drop the local variables of every finished frame of `e` and of the errors behind it."""
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        traceback.clear_frames(e.__traceback__)
        e = e.__cause__ or e.__context__


def restart_wanted(reason: str) -> None:
    """Tell the launcher that this process ends because of an error and must be started again (QV_RESTART_FLAG is a
    file path the launcher sets; without it nothing is written)."""
    path = os.environ.get("QV_RESTART_FLAG")
    if path:
        with open(path, "a") as f:              # the first line is the cause, later ones often its result
            f.write(reason + "\n")


def end_process(reason: str) -> None:
    """This process cannot serve any more."""
    print(f"{reason}: this service must start again", file=sys.__stdout__, flush=True)
    restart_wanted(reason)
    os._exit(EXIT_CODE)


def free_memory(e: BaseException | None = None) -> None:
    """Give a finished request's memory back to the card and the system. e: the error it ended with."""
    from qv_band.backends import device as qdev
    clear_frames(e)
    gc.collect()
    qdev.empty_cache()


def _does_not_compute(device) -> str | None:
    try:
        if (torch.ones(1, device=device) + 1).item() == 2:
            return None
        return "wrong result"
    except Exception as e:                       # noqa: BLE001 -- any error is the answer
        return None if is_oom(e) else f"{type(e).__name__}: {e}"


def check_devices() -> None:
    """After a request failed, and got its error. Some errors break the device for the rest of this process (Intel:
    DEVICE_LOST; CUDA: an illegal memory access or a failed assert in a kernel), so every later request would fail too.
    Each device that this process opened does one small sum. When one fails twice, the process ends and its launcher
    starts it again. Being out of memory is not such an error. Not inside a guard region: the sum waits for the work
    that is already in the queue."""
    from qv_band.backends import started
    for device in started():
        if device.type == "cpu" or _does_not_compute(device) is None:
            continue
        time.sleep(1)                            # another thread may have been capturing a graph; the error is sent
        why = _does_not_compute(device)
        if why is not None:
            end_process(f"[recover] {device} no longer computes ({why[:200]})")
