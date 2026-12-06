"""This rank's share of a pack's weights: linears, the embedding (moved unchanged from run/tp_qwen35.py)."""
from __future__ import annotations

import hashlib
import json
import os

import torch
import torch.nn as nn

from qv_band.formats.qvb8.embedding import QVBandEmbeddingV8
from qv_band.parallel.linear import ColumnParallelLinear, RowParallelLinear


def _get(model: nn.Module, dotted: str):
    m = model
    for p in dotted.split("."):
        m = getattr(m, p)
    return m


def _set(model: nn.Module, dotted: str, value):
    parent, _, leaf = dotted.rpartition(".")
    setattr(_get(model, parent) if parent else model, leaf, value)


EMB_PLACE = os.environ.get("QV_TP_EMB", "vram")       # vram (default): a copy on every card; ram: one per machine


def _shared_embedding(path, dtype, tp, device=None):
    """The (replicated) embedding. Default (QV_TP_EMB=vram): the packed table on each card, rows looked up there
    (fastest: no host round trip; ~1 GB per card for a 248k x 5120 QVB8 table). QV_TP_EMB=ram: ONE copy in host
    RAM per machine (card 0 decodes the pack into /dev/shm -- RAM, never disk; every card maps the same pages)."""
    emb = None
    if path.endswith(".qvb8r"):                   # ram: one copy per process (its tables are not shared yet)
        from qv_band.formats.qvb8r.module import QVBandEmbeddingV8R
        return QVBandEmbeddingV8R.from_packfile(
            path, out_dtype=dtype, device=device if EMB_PLACE == "vram" and device is not None else "cpu")
    if EMB_PLACE == "vram" and device is not None:
        return QVBandEmbeddingV8.from_packfile(path, out_dtype=dtype, device=device)
    shm = "/dev/shm/qvemb_" + hashlib.sha1(f"{os.path.realpath(path)}|{os.path.getmtime(path)}|{dtype}".encode()
                                           ).hexdigest()[:16]
    # one copy per MACHINE: its first card writes it (several machines: each has its own /dev/shm)
    local, local_world = int(os.environ.get("LOCAL_RANK", "0")), int(os.environ.get("LOCAL_WORLD_SIZE", tp.world))
    if tp.world <= 1:
        return QVBandEmbeddingV8.from_packfile(path, out_dtype=dtype, device="cpu")
    if local_world <= 1:                          # alone on this machine: nothing to share; still meet the barriers
        tp.barrier()
        emb = QVBandEmbeddingV8.from_packfile(path, out_dtype=dtype, device="cpu")
        tp.barrier()
        return emb
    if local == 0:
        emb = QVBandEmbeddingV8.from_packfile(path, out_dtype=dtype, device="cpu")
        meta = {}
        for name, b in emb.named_buffers():
            f = f"{shm}.{name}"
            nb = b.numel() * b.element_size()
            m = torch.from_file(f, shared=True, size=max(nb, 1), dtype=torch.uint8)
            if nb:
                m.copy_(b.contiguous().view(-1).view(torch.uint8))
            meta[name] = (str(b.dtype).split(".")[-1], list(b.shape))
        meta = {"buffers": meta, "Q": emb.num_embeddings, "P": emb.embedding_dim}
        with open(shm + ".json", "w") as fh:
            json.dump(meta, fh)
    tp.barrier()
    meta = json.load(open(shm + ".json"))
    if emb is None:
        emb = QVBandEmbeddingV8.__new__(QVBandEmbeddingV8)
        torch.nn.Module.__init__(emb)
        emb.num_embeddings, emb.embedding_dim, emb._out_dtype = meta["Q"], meta["P"], dtype
    for name, (dt, shape) in meta["buffers"].items():
        dt = getattr(torch, dt)
        n = 1
        for x in shape:
            n *= x
        nb = n * torch.empty((), dtype=dt).element_size()
        m = torch.from_file(f"{shm}.{name}", shared=True, size=max(nb, 1), dtype=torch.uint8)
        t = m[:nb].view(dt).view(shape) if nb else torch.empty(shape, dtype=dt)
        emb.register_buffer(name, t, persistent=False)     # card 0's private copy is freed here
    emb._bind()
    tp.barrier()
    return emb


def _linear_share(path, kind, sel, tp, device):
    """This card's share of one linear, wrapped for its parallel kind (run/weight_load.py: every format)."""
    from qv_band.run.weight_load import load_weight as share_local
    # every format through the one loader (.qvb8r: cut in place; .qvband: a plain slice) -- so pre-cut share files
    # (QV_TP_SHARD_WRITE / QV_TP_SHARD_DIR) serve every pack
    if kind == "row":
        return RowParallelLinear(share_local(path, cols=sel, device=device), tp, _in_features(path))
    local = share_local(path, rows=sel, device=device)
    return ColumnParallelLinear(local, tp, _out_features(path), gather=(kind == "col_gather"))


def _hdr(path):
    from qv_band.formats.qvb8r import container as QF
    with open(path, "rb") as f:
        head = f.read(1 << 16)
    import json as _j
    import numpy as _np
    hl = int(_np.frombuffer(head, _np.uint32, 1, 8)[0])
    return _j.loads(head[12:12 + hl]) if hl <= len(head) - 12 else QF.read(path)


_MAN = {}


def _qp(path):
    """(Q, P) of a weight file: the .qvb8r header, else the pack manifest beside it (cached per pack)."""
    if path.endswith(".qvb8r"):
        h = _hdr(path)
        return int(h["Q"]), int(h["P"])
    import json as _j
    from qv_band.common.pack_path import pack_root
    d, base = pack_root(path)                            # the pack folder and the file's name in its manifest
    if d not in _MAN:
        _MAN[d] = {e["pack"]: (int(e["Q"]), int(e["P"])) for e in
                   _j.load(open(os.path.join(d, "manifest.json")))["tensors"].values() if "Q" in e and "P" in e}
    return _MAN[d][base]


def _in_features(path):
    return _qp(path)[1]


def _out_features(path):
    return _qp(path)[0]
