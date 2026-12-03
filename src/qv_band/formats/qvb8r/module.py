"""qvb8r readers: QVBandLinearV8R (GPU, decodes the rANS-coded ids on the fly) and QVBandEmbeddingV8R (CPU rows).

QVBandLinearV8R.forward picks its kernel by token count M through one table (_PATHS), the way QVB8's module does:
  M = 1      gemv      fp32 band value
  M = 2..8   multi     fp32 band value (bf16 X read exactly)
  M = 9..16  tc        fp16 band value, WMMA (as QVB8's mma path), escape correction against fp16(band)
  M > 16     chunked   decode ~CHUNK_BYTES of rows at a time to the activation dtype and F.linear each chunk, so a
                       prefill never holds the whole dense weight (lm_head alone would be 2.5 GB)
Escapes (ids the band could not certify) are stored with their exact value and delta = exact - band; on the M <= 16
paths one kernel adds x[m, c] * delta to y[m, q]."""
from __future__ import annotations

from qv_band.backends import device as qdev
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import container as QF


WPB, TC_WARPS = 8, 16         # tiles per block of the gemv/multi/decode and the tc kernels (qvb8r_cuda.cu)


def _t(a, device):
    # copy: the arrays are read-only views into the file bytes, which are freed after load
    return torch.from_numpy(np.array(a, copy=True, order="C")).to(device)


_SHARED_ATTRS = ("out_features", "in_features", "T", "chunks", "chunks_bf16", "fp16_table_missing", "cert",
                 "bf16_certified")


def _shared(path) -> bool:
    from qv_band.run.weight_source import shared_host
    return shared_host(path)


class QVBandLinearV8R(nn.Module):
    # Rows of dense weight decoded per matmul in the M > 16 path. A whole tensor in ONE decode + ONE F.linear gives the
    # same fp16 results as QVB8's path (cuBLAS picks its kernel, and so its accumulation order, per matmul SHAPE: 32 MB
    # row chunks made the results differ by an ulp here and there although every weight is bit-identical) and fewer,
    # larger GEMMs (MiniMax-H3 denoise 101 s -> 81 s). Every layer tensor of the 27B (<= 178 MB) and of MiniMax-H3
    # (<= 308 MB) is one chunk; lm_head (2.5 GB) still is not.
    CHUNK_BYTES = int(os.environ.get("QVB8R_CHUNK_MB", "0")) << 20   # decoded-weight chunk of an M > 16 pass (a full 16 GB card: lower it); 0: the hardware's own
    # Opt-in per module (enable_bf16_gemm, set by loaders of bf16-native models), as QVB8's: a bf16 activation with M > 8
    # decodes the band to bf16 and runs bf16 GEMMs -- the model's own precision, with bf16's range. Only for a pack whose
    # certificate covers bf16 (restore "fp16+bf16"): the fp16 path below would clamp a bf16 stream at 65504, and a bf16
    # network (MiniMax-H3 DiT: massive activations) turns NaN there.
    def _fact(name, default=False):               # changing one of these binds again
        def put(self, v):
            if v != self.__dict__.get("_" + name, default):
                if self.__dict__.get("_binding") is not None:
                    raise RuntimeError(f"{self._where}: {name} was fixed by the execution plan")
                self.__dict__["_" + name] = v
                if "_fwd" in self.__dict__:
                    self._bind()
        return property(lambda self: self.__dict__.get("_" + name, default), put)
    bf16_gemm, bf16_certified, fp16_table_missing = map(_fact, ("bf16_gemm", "bf16_certified", "fp16_table_missing"))
    run_dtype = _fact("run_dtype", None)          # fp32 inputs are computed and returned in it (swap/run_dtype.py)
    del _fact

    def _bind(self):
        """Fix the forward for this process's hardware. It does not depend on where the weight rests."""
        binding = self.__dict__.get("_binding")
        self.__dict__["_fwd"] = qdev.HW.bind_qvb8r_linear(self) if binding is None else \
            qdev.HW.use_qvb8r_plan(self, binding)

    def plan(self, binding):
        """Use the functions that the execution plan chose (core.Binding); its facts must be those of this weight."""
        have = dict(cert=self.bf16_certified, missing=self.fp16_table_missing)
        if binding.hardware != qdev.HW.caps.name or any(binding.facts[k] != v for k, v in have.items()):
            raise RuntimeError(f"{self._where}: the execution plan does not fit this weight or hardware")
        self.__dict__["_bf16_gemm"] = binding.facts["gemm"]
        self.__dict__["_binding"] = binding
        self._bind()
        return self

    def forward(self, x):
        return self._fwd(self, x)

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("_fwd", "_plan", "_binding")}

    def __setstate__(self, state):
        state = dict(state)
        for fact in ("bf16_gemm", "bf16_certified", "fp16_table_missing", "run_dtype"):
            if fact in state:                     # a share file from before these were properties
                state["_" + fact] = state.pop(fact)
        super().__setstate__(state)
        self._bind()


    def __init__(self, d: dict, bias=None, device="cuda", path: str | None = None, rows=None, cols=None):
        """rows / cols: keep only these output rows ([(r0, r1), ...]) x input columns ((c0, c1)) -- a Tensor Parallel
        share cut in place from the stream (cut.py, no re-encoding). The caller cuts the bias."""
        super().__init__()
        self.path = path
        self._cut = (rows, cols)
        esc_keep = None
        if rows is not None or cols is not None:
            from .cut import cut_dict
            full_esc = d["esc_idx"]
            d, esc_keep = cut_dict(d, rows, cols)
            if d is None:
                raise ValueError(f"qvb8r: cannot cut {path} in place: {esc_keep}")
        tab, tiles, words, off = QF.runtime_tables(d)
        Q, P = int(d["Q"]), int(d["P"])
        self.out_features, self.in_features, self.T = Q, P, int(d["T"])
        dev = device
        # device="disk": a skeleton whose buffers are None -- the weights stay in the file at `path` and a disk-mode
        # BlockStreamer rebuilds them (rebuild_buffers) for each visit to the card. Nothing lands in host RAM.
        self.on_disk = dev == "disk"
        # Every tensor is a (non-persistent) buffer, as in QVBandLinearV8: module.to(), and loaders that place
        # buffers per card (pipeline placement), move them like any other module's.
        if self.on_disk:
            dev = "cpu"                      # the bias (small) is created on the host; the streamer places it
            buf = lambda name, a: self.register_buffer(name, None, persistent=False)
        else:
            buf = lambda name, a: self.register_buffer(name, _t(a, dev), persistent=False)
        buf("words", words.view(np.int32)); buf("off", off)
        buf("states", d["states"].view(np.int64)); buf("tiles", tiles)
        buf("drow", d["drow"].astype(np.int32))
        buf("tab", tab.view(np.int32)); buf("perm", d["perm"])
        blocks8 = QF.blocks_for(tiles, WPB)
        buf("blocks8", blocks8); buf("blocks16", QF.blocks_for(tiles, TC_WARPS))
        buf("min_s", d["min_s"]); buf("tau_s", d["tau_s"])
        self.cert = d.get("cert", {})
        self.bf16_certified = self.cert.get("restore") == "fp16+bf16"
        # Two escape tables (formats/qvb8/escape_split.py): the file holds the bf16 table (the full list); the fp16 table
        # comes ONLY from escape_tables.json (validated, nothing computed). fp16 paths (gemv, multi, tc, _chunked, dense
        # fp16) use the fp16 table; _chunked_bf16 and dense(bf16) the bf16 one. No file on an fp16+bf16 pack: one table
        # (the full list, exact values) and an fp16 forward refuses.
        ei_b = d["esc_idx"].astype(np.int64)
        ev_b = np.asarray(d["esc_val"], np.float32)
        need = np.ones(len(ei_b), bool)
        self.fp16_table_missing = False
        self._where = str(path)
        if self.bf16_certified:
            from qv_band.formats.qvb8.escape_split import fp16_list_for, select_fp16
            lst = fp16_list_for(path)
            if lst is None:
                self.fp16_table_missing = True
            else:
                need = select_fp16(ei_b if esc_keep is None else np.asarray(full_esc, np.int64), lst, str(path))
                if esc_keep is not None:
                    need = need[esc_keep]
        d = dict(d, esc_idx=ei_b[need], esc_val=ev_b[need], esc_delta=np.asarray(d["esc_delta"], np.float32)[need])
        ei = d["esc_idx"].astype(np.int64)
        # the kernel correction (fix_escapes) groups the escapes by output q (CSR, sorted by q then c): one thread per
        # (m, q) sums its group in this fixed order -- bit-reproducible, no atomics
        o = np.argsort(ei, kind="stable"); es = ei[o]
        uq, cnt = np.unique(es // P, return_counts=True)
        buf("esc_uq", uq.astype(np.int64)); buf("esc_ptr", np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64))
        buf("esc_c", es % P)
        buf("esc_delta", d["esc_delta"][o])
        # the tc path multiplies fp16(band): its correction is exact - fp16(band); band = exact - delta (fp32)
        ev = d["esc_val"][o].astype(np.float32)
        band = ev - d["esc_delta"][o].astype(np.float32)
        buf("esc_delta16", ev - band.astype(np.float16).astype(np.float32))
        buf("esc_flat", ei); buf("esc_val", d["esc_val"])
        buf("esc_flat_bf16", ei_b); buf("esc_val_bf16", ev_b)
        self.bias = None if bias is None else nn.Parameter(bias.detach().to(dev), requires_grad=False)
        # M > 16: chunks of whole blocks (~CHUNK_BYTES of decoded weight each) and the escapes inside each.
        # Per chunk: (first block, blocks, first sorted row, rows, [o0, o1) into chunk_orows, [e0, e1) into chunk_e*)
        inv = np.empty(Q, np.int64); inv[d["perm"]] = np.arange(Q)
        rows_per_block = [int(tiles[t0:t0 + n, 2].sum()) for _, t0, n in blocks8]
        first_row = [int(tiles[t0, 1]) for _, t0, n in blocks8]
        budget = max(1, (self.CHUNK_BYTES or qdev.HW.qvb8r_chunk_mb << 20) // (2 * P)); self.chunks = []; b = 0
        orows, spans = [], []; o0 = 0
        while b < len(blocks8):
            e, rows = b, 0
            while e < len(blocks8) and (e == b or rows + rows_per_block[e] <= budget):
                rows += rows_per_block[e]; e += 1
            base = first_row[b]
            orows.append(d["perm"][base:base + rows].astype(np.int64))
            spans.append((b, e - b, base, rows, o0, o0 + rows))
            o0 += rows; b = e

        def chunk_escapes(e_idx, e_val):
            """Each chunk's escapes (flat in the chunk's sorted rows) and its [e0, e1) range."""
            sp = inv[e_idx // P] if len(e_idx) else np.zeros(0, np.int64)
            flat, vals, rng, e0 = [], [], [], 0
            for (_, _, base, rows, _, _) in spans:
                sel = np.nonzero((sp >= base) & (sp < base + rows))[0]
                flat.append((sp[sel] - base) * P + e_idx[sel] % P); vals.append(e_val[sel])
                rng.append((e0, e0 + len(sel))); e0 += len(sel)
            return (np.concatenate(flat).astype(np.int64) if flat else np.zeros(0, np.int64),
                    np.concatenate(vals).astype(np.float32) if vals else np.zeros(0, np.float32), rng)
        f16, v16, r16 = chunk_escapes(ei, d["esc_val"])
        fb, vb, rb = chunk_escapes(ei_b, ev_b)
        self.chunks = [sp + r for sp, r in zip(spans, r16)]             # fp16 table ranges (_chunked)
        self.chunks_bf16 = [sp + r for sp, r in zip(spans, rb)]         # bf16 table ranges (_chunked_bf16)
        buf("chunk_orows", np.concatenate(orows))
        buf("chunk_eflat", f16); buf("chunk_evals", v16)
        buf("chunk_eflat_bf16", fb); buf("chunk_evals_bf16", vb)
        self._bind()

    @classmethod
    def ref(cls, path: str, bias=None):
        """Header-only stand-in (as device="disk" but without reading the arrays): shape, path, bias; no buffers."""
        h = QF.read_header(path)
        m = cls.__new__(cls)
        nn.Module.__init__(m)
        m.path, m._cut, m.on_disk, m.is_ref = path, (None, None), True, True
        m.out_features, m.in_features, m.T = int(h["Q"]), int(h["P"]), int(h["T"])
        m.cert = h.get("cert", {})
        m.bf16_certified = m.cert.get("restore") == "fp16+bf16"
        m.fp16_table_missing = False
        for n in ("words", "off", "states", "tiles", "drow", "tab", "perm", "blocks8", "blocks16", "min_s", "tau_s",
                  "esc_uq", "esc_ptr", "esc_c", "esc_delta", "esc_delta16", "esc_flat", "esc_val", "esc_flat_bf16",
                  "esc_val_bf16", "chunk_orows", "chunk_eflat", "chunk_evals", "chunk_eflat_bf16", "chunk_evals_bf16"):
            m.register_buffer(n, None, persistent=False)
        m.chunks, m.chunks_bf16 = [], []
        m.bias = None if bias is None else nn.Parameter(bias.detach().to("cpu"), requires_grad=False)
        m._bind()
        return m

    def rebuild_buffers(self) -> dict:
        """Disk mode: read this module's file again and return its buffers as host (pageable) tensors -- the same bytes a
        resident load builds. The file's pages are dropped from the page cache afterwards."""
        import os
        tmp = type(self)(QF.read(self.path), device="cpu", path=self.path, rows=self._cut[0], cols=self._cut[1])
        from qv_band.run.weight_source import keeps_page_cache
        if not keeps_page_cache(self.path):
            fd = os.open(self.path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        # a header-only module (ref) learns the table layout here (same file, same values every visit)
        for a in ("chunks", "chunks_bf16", "fp16_table_missing", "T"):
            if hasattr(tmp, a):
                setattr(self, a, getattr(tmp, a))
        return dict(tmp._buffers)

    @classmethod
    def from_packfile(cls, path: str, *, bias=None, tau: float | None = None, device: str = "cuda",
                      blob: bytes | None = None, rows=None, cols=None):
        """`tau` is accepted for call-site compatibility and ignored: each file carries its own certified tau.
        rows / cols: load only a Tensor Parallel share, cut in place (cut.py).
        device="ref": a reference only (header read, nothing else): a Tensor Parallel loader cuts each card's share
        from the file afterwards, so the table is read once, by the cut."""
        if device == "ref":
            m = cls.ref(path, bias=bias)
            if rows is not None or cols is not None:     # a Tensor Parallel share still in its file: cut on each visit
                from .cut import can_cut
                why = can_cut(m.in_features, cols)
                if why:
                    raise ValueError(f"qvb8r: cannot cut {path} in place: {why}")
                rl = [rows] if isinstance(rows, tuple) and len(rows) == 2 and not isinstance(rows[0], (tuple, list)) else rows
                m._cut = (None if rl is None else [tuple(r) for r in rl], None if cols is None else tuple(cols))
                if rl is not None:
                    m.out_features = int(sum(b - a for a, b in rl))
                if cols is not None:
                    m.in_features = int(cols[1]) - int(cols[0])
            return m
        cut = rows is not None or cols is not None
        shared = device == "cpu" and blob is None and _shared(path)
        if shared:                              # dram:shared -- attach to the owner's copy, or become the owner
            from qv_band.swap import shared_host as SH
            rl = None if rows is None else ([rows] if isinstance(rows, tuple) and len(rows) == 2
                                            and not isinstance(rows[0], (tuple, list)) else list(rows))
            key = SH.cut_key(rl, cols)
            got = SH.claim(path, key)            # attached copy, or None: this process owns (loads + publishes) it
            if got is not None:
                bufs, attrs = got
                m = cls.ref(path, bias=bias)
                m.on_disk = m.is_ref = False
                m._cut = (rl, None if cols is None else tuple(cols))
                for k_, v_ in attrs.items():
                    setattr(m, k_, [tuple(c) for c in v_] if k_ in ("chunks", "chunks_bf16") else v_)
                for k_, v_ in bufs.items():
                    m._buffers[k_] = v_
                return m
        d = QF.read_last(path) if cut and blob is None else QF.read(path, blob)
        m = cls(d, bias=bias, device=device, path=path, rows=rows, cols=cols)
        if shared:                              # the owner: one pinned DRAM copy every other process attaches to
            SH.publish(m, path, key, {a: getattr(m, a) for a in _SHARED_ATTRS if hasattr(m, a)})
        return m

    # decode metadata: the kernels read these as fp32; a dtype cast (module.to(torch.bfloat16), pipe.to(...)) must never narrow them
    _FP32_BUFFERS = ("min_s", "tau_s", "esc_val", "esc_delta", "esc_delta16", "chunk_evals",
                     "esc_val_bf16", "chunk_evals_bf16")

    def _apply(self, fn, recurse=True):
        """module.to(...) / .half() / .bfloat16(): everything follows (a bias changes dtype), the fp32 metadata only changes DEVICE.
        (They are taken out of the module while fn runs: casting them to bf16 and back would keep the dtype but lose the bits.)"""
        keep = {n: self._buffers[n] for n in self._FP32_BUFFERS if self._buffers.get(n) is not None}
        for n in keep:
            self._buffers[n] = None
        try:
            out = super()._apply(fn, recurse)
        finally:
            ref = self._buffers.get("words")
            dev = ref.device if ref is not None else next(iter(keep.values())).device if keep else None
            for n, b in keep.items():
                self._buffers[n] = b.to(dev)
        return out

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}"

    # -- kernel paths ------------------------------------------------------------------------------------------
    def _core(self, blocks):
        return (self.words, self.off, self.states, self.tiles, blocks, self.tab, self.perm, self.min_s, self.tau_s,
                self.drow)


    def dense(self, dtype=torch.bfloat16):
        """The exact weight (Q, P) in `dtype` (escapes applied) -- for audits / re-packing, never on the hot path."""
        code = {torch.float16: 0, torch.bfloat16: 1}.get(dtype, 2)
        W = qdev.HW.qvb8r_kernels().decode(*self._core(self.blocks8), self.in_features, code, 0, self.blocks8.shape[0], -1, 0)
        if dtype == torch.float16 and self.fp16_table_missing:
            from qv_band.formats.qvb8.escape_split import fp16_missing_error
            raise fp16_missing_error(self._where)
        ef, ev = (self.esc_flat_bf16, self.esc_val_bf16) if dtype == torch.bfloat16 else (self.esc_flat, self.esc_val)
        if ef.numel():
            W.view(-1).index_copy_(0, ef, ev.to(W.dtype))      # not W[ef] = ...: that breaks Intel GPUs
        return W.to(dtype)


class QVBandEmbeddingV8R(nn.Module):
    """Packed rows, decoded where the table rests (`device`): a kernel on the card, or C++/OpenMP in host RAM. Both give
    the same bits. Which one is fixed when the module is built or moved. Looked-up rows stay on the table's card; from
    host RAM they go to the device of the ids."""

    _TABLES = ("words", "off", "states", "tiles", "tab", "inv", "row_tile", "min_s", "tau_s", "drow", "esc_ptr",
               "esc_col", "esc_val")

    def __init__(self, d: dict, out_dtype=torch.bfloat16, device="cuda", path: str | None = None):
        super().__init__()
        tab, tiles, words, off = QF.runtime_tables(d)
        Q, P = int(d["Q"]), int(d["P"])
        self.num_embeddings, self.embedding_dim, self._out_dtype = Q, P, out_dtype
        inv = np.empty(Q, np.int32); inv[d["perm"]] = np.arange(Q, dtype=np.int32)
        row_tile = np.empty(Q, np.int32)
        for t, (_, r0, nr) in enumerate(tiles):
            row_tile[r0:r0 + nr] = t
        ei = d["esc_idx"].astype(np.int64)
        ev = np.asarray(d["esc_val"], np.float32)
        cert = d.get("cert", {})
        # output dtype fixed here: the bf16 table for bf16 output, else the fp16 table (formats/qvb8/escape_split.py)
        if out_dtype == torch.float16 and cert.get("restore") == "fp16+bf16":       # bf16 / fp32 output: the full list
            from qv_band.formats.qvb8.escape_split import fp16_list_for, select_fp16, fp16_missing_error
            lst = fp16_list_for(path)
            if lst is None:
                raise fp16_missing_error(str(path))
            need = select_fp16(ei, lst, str(path))
            ei, ev = ei[need], ev[need]
        er = ei // P; o = np.argsort(er, kind="stable")
        ptr = np.zeros(Q + 1, np.int64); np.add.at(ptr, er + 1, 1); ptr = np.cumsum(ptr)
        C = lambda a: torch.from_numpy(np.array(a, copy=True, order="C"))
        c = (C(words.view(np.int32)), C(off), C(d["states"].view(np.int64)), C(tiles), C(tab.view(np.int32)),
                   C(inv), C(row_tile), C(d["min_s"]), C(d["tau_s"]), C(d["drow"].astype(np.int32)), C(ptr),
                   C((ei % P)[o].astype(np.int32)),
                   C(ev[o]))
        for name, t in zip(self._TABLES, c):
            self.register_buffer(name, t.to(device), persistent=False)
        self._bind()

    def _apply(self, fn, recurse=True):
        keep = {n: self._buffers[n] for n in ("min_s", "tau_s", "esc_val")}      # fp32: they only change device
        for n in keep:
            self._buffers[n] = None
        try:
            out = super()._apply(fn, recurse)
        finally:
            for n, b in keep.items():
                self._buffers[n] = b.to(self.words.device)
        self._bind()
        return out

    def _bind(self):
        if self.words.device.type == "cpu":
            self._lookup = self._in_ram
        else:
            self.__dict__["_rows"] = qdev.get(self.words.device).bind_qvb8r_embedding(self)
            self._lookup = self._on_card

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("_lookup", "_rows")}

    def __setstate__(self, state):
        super().__setstate__(state)
        self._bind()

    @property
    def device(self):
        return self.words.device

    def _tables(self):
        return [self._buffers[n] for n in self._TABLES]

    def _on_card(self, ids):
        rows = ids.reshape(-1).to(self.words.device, torch.int64).contiguous()
        return self._rows(self, rows).to(self._out_dtype)

    def _in_ram(self, ids):
        rows = ids.reshape(-1).to("cpu", torch.int64).contiguous()
        y = qdev.HW.qvb8r_codec().embed_rows(                # rows read on the CPU: the same code on every machine
            rows, *self._tables(), self.embedding_dim)
        return y.to(self._out_dtype).to(ids.device)

    @classmethod
    def from_packfile(cls, path: str, *, out_dtype=torch.bfloat16, tau: float | None = None, device: str = "cuda",
                      blob: bytes | None = None):
        return cls(QF.read(path, blob), out_dtype=out_dtype, device=device, path=path)

    def extra_repr(self):
        return f"{self.num_embeddings}, {self.embedding_dim}, packed rows on {self.device}"

    @property
    def weight(self):
        """Dense (Q, P) table on `device`, for callers that need all of it (as QVBandEmbeddingV8.weight).
        Decoded in row chunks, so memory never holds the whole table in fp32."""
        out = torch.empty(self.num_embeddings, self.embedding_dim, dtype=self._out_dtype, device=self.device)
        step = max(1, (64 << 20) // (4 * self.embedding_dim))
        for r0 in range(0, self.num_embeddings, step):
            rows = torch.arange(r0, min(r0 + step, self.num_embeddings), dtype=torch.int64, device=self.device)
            out[r0:r0 + len(rows)] = self._lookup(rows)
        return out

    def forward(self, ids):
        return self._lookup(ids).reshape(*ids.shape, self.embedding_dim)
