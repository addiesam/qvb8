"""Many tensor files in one file: a bundle (a Hugging Face repo takes at most 20,000 files; Qwen4-35B-A3B has 20,992
expert tensors). A bundle holds the .qvband blobs of one folder's experts one after the other:

    8 bytes  magic b"QVBBNDL1"
    8 bytes  N, the number of blobs (uint64, little endian)
    N x 16   (offset, length) of each blob, from the start of the file (uint64 each)
    the blobs

A manifest "pack" entry names a member as  <folder>/<file>.bundle#<index>  (the index = the blob's place in the file;
for experts the expert's number). Everything that reads a pack file reads it through read_blob()/size(), which also take
a plain file path: a member is just another way a tensor file is stored, the blob inside is the same bytes.
"""
from __future__ import annotations

import os
import struct

MAGIC = b"QVBBNDL1"
HEAD = struct.Struct("<8sQ")
SLOT = struct.Struct("<QQ")
_INDEX: dict[str, list[tuple[int, int]]] = {}


def split(path: str) -> tuple[str, int | None]:
    """(file, member index) of a bundle member path, (path, None) for a plain file."""
    f, sep, i = str(path).rpartition("#")
    return (f, int(i)) if sep and f.endswith(".bundle") and i.isdigit() else (str(path), None)


def _index(f: str):
    got = _INDEX.get(f)
    if got is None:
        with open(f, "rb") as fh:
            magic, n = HEAD.unpack(fh.read(HEAD.size))
            if magic != MAGIC:
                raise ValueError(f"{f}: not a qvb8 bundle (magic {magic!r})")
            raw = fh.read(SLOT.size * n)
        got = _INDEX[f] = [SLOT.unpack_from(raw, k * SLOT.size) for k in range(n)]
    return got


def read_blob(path: str) -> bytes:
    """The bytes of a tensor file: the whole file, or the member of a bundle."""
    f, i = split(path)
    if i is None:
        with open(f, "rb") as fh:
            return fh.read()
    off, ln = _index(f)[i]
    fd = os.open(f, os.O_RDONLY)
    try:
        out = os.pread(fd, ln, off)
    finally:
        os.close(fd)
    if len(out) != ln:
        raise ValueError(f"{f}: member {i} is cut short ({len(out)} of {ln} bytes)")
    return out


_POOL = None


def _warm(f: str) -> None:
    try:
        fd = os.open(f, os.O_RDONLY)
    except OSError:
        return
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_SEQUENTIAL)
        while os.read(fd, 8 << 20):              # read to the end and drop the bytes: the page cache keeps them
            pass
    finally:
        os.close(fd)


def prefetch(paths, readers: int = 16) -> None:
    """Start reading these tensor files (a bundle: the whole file) into the page cache on background threads and return
    at once. One reader of a cold disk gets ~1.3 GB/s where 16 at once get 5 GB/s: the build of one layer's experts then
    finds the next layers' files in memory instead of waiting for them one file at a time."""
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(readers, thread_name_prefix="pack-read")
    for f in sorted({split(p)[0] for p in paths}):
        _POOL.submit(_warm, f)


def size(path: str) -> int:
    """The size of a tensor file (a member: its blob)."""
    f, i = split(path)
    return os.path.getsize(f) if i is None else _index(f)[i][1]
