"""nn.Linear backed by a QVB8 per-row virtual-band pack.

    lin = QVBandLinearV8.from_packfile(path, device="cuda")
    y = lin(x)            # x: (..., P) -> (..., Q)

It reads and holds the weight. Its forward comes from the hardware backend (backends/<hardware>).
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import numpy as np
import os

import torch
import torch.nn as nn
import torch.nn.functional as F




FP32_METADATA = ("min_s", "tau_s", "esc_vals", "esc_vals_bf16")


def apply_keeping_fp32_metadata(module: nn.Module, fn, recurse=True):
    """nn.Module._apply with the fp32 decode metadata of `module` protected: taken out while `fn` runs (dtype casts, device moves),
    put back as the SAME values on whatever device the packed ids ended up on."""
    keep = {n: module._buffers[n] for n in FP32_METADATA if module._buffers.get(n) is not None}
    for n in keep:
        module._buffers[n] = None
    try:
        out = nn.Module._apply(module, fn, recurse)
    finally:
        ref = module._buffers.get("ids")
        dev = ref.device if ref is not None else (next(iter(keep.values())).device if keep else None)
        for n, b in keep.items():
            module._buffers[n] = b.to(dev)
    return out


class QVBandLinearV8(nn.Module):
    # Opt-in, per module: a bf16 caller with M > 8 decodes the band straight
    # to bf16 and runs ONE bf16 GEMM (bias fused in the cuBLASLt epilogue,
    # bf16 out). Set by loaders of models whose native precision is bf16
    # (diffusion transformers). Off by default so every other caller (LLM
    # prefill, Sonic) keeps the certified fp16 path unchanged.
    # True only when the pack certifies |orig - bf16(band)| <= tau (header
    # restore code 3, `--restore bf16`). The bf16 GEMM runs ONLY then: on an
    # fp16-only pack it would put a few hundred weights at up to ~1.04 tau,
    # outside the certificate (tech_doc/restore_precision_policy.md, rule 1).
    # True for an fp16+bf16 pack loaded without escape_tables.json: an fp16 forward raises (no fp16 table)
    def _fact(name):                              # setting one of these binds again: the forward depends on them
        def put(self, v):
            if bool(v) == self.__dict__.get("_" + name, False):
                return
            self._not_planned(name)
            self.__dict__["_" + name] = bool(v)
            if "ids" in self.__dict__.get("_buffers", {}):
                self._bind()
        return property(lambda self: self.__dict__.get("_" + name, False), put)
    bf16_gemm, bf16_certified, fp16_table_missing = map(_fact, ("bf16_gemm", "bf16_certified", "fp16_table_missing"))
    del _fact

    @property
    def run_dtype(self):
        """The dtype that fp32 inputs are computed and returned in (swap/run_dtype.py). None: fp32."""
        return self.__dict__.get("_run_dtype")

    @run_dtype.setter
    def run_dtype(self, dtype):
        if dtype not in (None, torch.float16, torch.bfloat16):
            raise ValueError(f"run_dtype must be fp16, bf16 or None, not {dtype}")
        if dtype == self.run_dtype:
            return
        self._not_planned("run_dtype")
        self.__dict__["_run_dtype"] = dtype
        if "ids" in self.__dict__.get("_buffers", {}):
            self._bind()
    """y = x @ W^T (+ bias), W resident in VRAM ONLY as the bit-packed
    virtual-band index (+ min_s/tau_s/escapes) -- never a decoded weight.
    The fp32 value min_s + idx*tau_s is narrowed to fp16 (the one restore
    precision this format defines) and multiplied in the same kernel on every
    forward call, so nothing dense is cached in between. The certified bound is
    |fp16(min_s + idx*tau_s) - w| <= tau for every element, escapes included.

    Two escape tables (formats/qvb8/escape_split.py):
      esc_idx / esc_vals            the fp16 table -- every fp16 / fp32 path (GEMV, fp16 decode, experts)
      esc_idx_bf16 / esc_vals_bf16  the bf16 table -- only the paths that round the weight to bf16
                                    (mma with bf16 activations, decode_bf16). The same tensors when the pack
                                    has no bf16-only escapes.
    """

    def __init__(self, *, min_s, nbits, bit_off, ids, Q, P, tau_s,
                 esc_idx, esc_vals, bias=None, esc_idx_bf16=None, esc_vals_bf16=None,
                 binding=None):
        super().__init__()
        if binding is not None:                  # the execution plan has decided (core.Binding)
            self.__dict__.update(_binding=binding, _bf16_certified=binding.facts["cert"],
                                 _bf16_gemm=binding.facts["gemm"], _fp16_table_missing=binding.facts["missing"])
        self.in_features = int(P)
        self.out_features = int(Q)
        # Per-row bucket step: each row's is sized against its own peak
        # magnitude so one outlier row cannot shrink every other row's
        # bucket. A buffer, not a scalar, and it follows .to(device).
        self.register_buffer("tau_s", tau_s, persistent=False)
        self.register_buffer("min_s", min_s, persistent=False)
        self.register_buffer("nbits", nbits, persistent=False)
        self.register_buffer("bit_off", bit_off, persistent=False)
        self.register_buffer("ids", ids, persistent=False)
        # escapes sorted by flat position (q*P + c): the correction kernels add each output's escapes in this order,
        # one thread per output, so the result is bit-reproducible (qvb8_fix_escapes / qvb8_mma_fix_escapes)
        def _sorted(ei, ev):
            if ei.numel() > 1 and not bool((ei[1:] >= ei[:-1]).all()):
                o = torch.argsort(ei, stable=True); ei, ev = ei.index_select(0, o), ev.index_select(0, o)
            return ei, ev
        esc_idx, esc_vals = _sorted(esc_idx, esc_vals)
        if esc_idx_bf16 is None:
            esc_idx_bf16, esc_vals_bf16 = esc_idx, esc_vals
        else:
            esc_idx_bf16, esc_vals_bf16 = _sorted(esc_idx_bf16, esc_vals_bf16)
        self.register_buffer("esc_idx", esc_idx, persistent=False)
        self.register_buffer("esc_vals", esc_vals, persistent=False)
        self.register_buffer("esc_idx_bf16", esc_idx_bf16, persistent=False)
        self.register_buffer("esc_vals_bf16", esc_vals_bf16, persistent=False)
        self.bias = None if bias is None else nn.Parameter(bias,
                                                           requires_grad=False)
        self._bind()
    def escapes(self, dtype=torch.float16):
        """(esc_idx, esc_vals) for a decode that rounds the weight to `dtype`: the bf16 table for bf16, else fp16."""
        if dtype == torch.bfloat16:
            return self.esc_idx_bf16, self.esc_vals_bf16
        if dtype == torch.float16 and self.fp16_table_missing:
            from qv_band.formats.qvb8.escape_split import fp16_missing_error
            raise fp16_missing_error(getattr(self, "_where", "QVBandLinearV8"))
        return self.esc_idx, self.esc_vals

    def row_subset(self, rows: torch.Tensor) -> "QVBandLinearV8":
        """A linear holding only output rows `rows` (1-D LongTensor on this
        module's device), sharing this module's packed `ids` buffer.

        Rows of a QVB8 pack are independent -- each carries its own min_s,
        tau_s, bit width and bit offset -- so a subset needs only those four
        per-row vectors sliced, and ZERO extra weight memory. Used to run a
        cheap draft head over a restricted vocabulary (the full model still
        verifies every draft, so this changes acceptance, never output).
        Escapes are remapped to the new row numbering.
        """
        rows = rows.to(self.min_s.device).long()
        P = self.in_features
        remap = torch.full((self.out_features,), -1, dtype=torch.long,
                           device=rows.device)
        remap[rows] = torch.arange(rows.numel(), device=rows.device)

        def sub(esc_idx, esc_vals):
            if not esc_idx.numel():
                return esc_idx, esc_vals
            q = esc_idx // P
            keep = remap[q] >= 0
            return remap[q[keep]] * P + esc_idx[keep] % P, esc_vals[keep]
        esc_idx, esc_vals = sub(self.esc_idx, self.esc_vals)
        same = self.esc_idx_bf16 is self.esc_idx
        ei_b, ev_b = (None, None) if same else sub(self.esc_idx_bf16, self.esc_vals_bf16)
        m = type(self)(
            min_s=self.min_s[rows], nbits=self.nbits[rows],
            bit_off=self.bit_off[rows], ids=self.ids,
            Q=int(rows.numel()), P=P, tau_s=self.tau_s[rows],
            esc_idx=esc_idx, esc_vals=esc_vals, bias=None,
            esc_idx_bf16=ei_b, esc_vals_bf16=ev_b)
        m.bf16_certified = self.bf16_certified
        m.fp16_table_missing = self.fp16_table_missing
        m.run_dtype = self.run_dtype
        return m

    @classmethod
    def from_packfile(cls, path: str, *, bias=None, tau: float | None = None,
                      device: str = "cuda", blob: bytes | None = None, binding=None):
        """binding: the functions the execution plan chose. `tau` is accepted for call-site compatibility (the loaders pass the
        manifest's) and ignored: every pack carries its own certified tau."""
        if blob is None:
            from qv_band.formats.qvb8.bundle import read_blob          # a file, or a member of a bundle
            blob = read_blob(path)
        dev = torch.device(device)
        b = None
        esc_bf16 = (None, None)
        fp16_missing = False
        if bias is not None:
            b = (bias.detach() if isinstance(bias, torch.Tensor)
                 else torch.tensor(bias)).to(dev)
        if blob[:4] != b"QVBD":
            from qv_band.formats.qvb8.decode import unpack_tensor
            (min_s, tau_s, nb, bit_off, buf, Q, P, _tau,
             esc_idx, esc_vals) = unpack_tensor(blob)
        else:
            # The pack container (formats/qvb8/pack_container.py). Only the
            # formula calc_method (min_s + idx*tau_s) is read; a table pack is a
            # pre-unification file and must be re-packed.
            from qv_band.formats.qvb8.pack_container import (
                calc_method_of, unpack_formula, _CALC_TABLE)
            if calc_method_of(blob) == _CALC_TABLE:
                raise NotImplementedError(
                    "qvb8 table (calc_method=1) packs are not read by "
                    "QVBandLinearV8; this is a pre-unification file, re-pack it.")
            from qv_band.formats.qvb8.escape_split import fp16_list_for
            d = unpack_formula(blob, skip_bit_decode=True, fp16_list=fp16_list_for(path), where=str(path))
            min_s, tau_s, nb, bit_off, buf = (
                d["min_s"], d["tau_s"], d["nbits"], d["bit_off"], d["buf"])
            Q, P = d["Q"], d["P"]
            if d["esc_idx_fp16"] is None:
                # fp16+bf16 pack without escape_tables.json: one table (the full list, exact values); an fp16 forward
                # refuses (fp16_table_missing), a bf16 run is unchanged
                esc_idx, esc_vals = d["esc_idx"], d["esc_vals"]
                fp16_missing = True
            else:
                esc_idx, esc_vals = d["esc_idx_fp16"], d["esc_vals_fp16"]
                if d["esc_idx_fp16"] is not d["esc_idx"]:
                    esc_bf16 = (torch.from_numpy(d["esc_idx"].astype(np.int64)).to(dev),
                                torch.from_numpy(d["esc_vals"].astype(np.float32)).to(dev))
        mod = cls(
            min_s=torch.from_numpy(min_s.astype(np.float32)).to(dev),
            nbits=torch.from_numpy(nb.astype(np.uint8)).to(dev),
            bit_off=torch.from_numpy(bit_off.astype(np.int64)).to(dev),
            ids=torch.from_numpy(buf).to(dev),
            Q=Q, P=P, tau_s=torch.from_numpy(tau_s.astype(np.float32)).to(dev),
            esc_idx=torch.from_numpy(esc_idx.astype(np.int64)).to(dev),
            esc_vals=torch.from_numpy(esc_vals.astype(np.float32)).to(dev),
            bias=b, esc_idx_bf16=esc_bf16[0], esc_vals_bf16=esc_bf16[1],
            binding=binding)
        mod.bf16_certified = blob[:4] == b"QVBD" and d.get("restore") == "fp16+bf16"
        mod.fp16_table_missing = fp16_missing
        mod._where = str(path)
        return mod

    # What a saved or copied module must not carry: the functions belong to the hardware of the process that bound them.
    _BOUND = ("_fwd", "_plan", "_binding", "_run_on", "_rb_cache", "_mma_cache", "_mma_extra")

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k not in self._BOUND}

    def __setstate__(self, state):
        state = {k: v for k, v in state.items() if k not in self._BOUND}
        for fact in ("bf16_gemm", "bf16_certified", "fp16_table_missing"):
            if fact in state:                    # a share file from before these were properties: plain attributes
                state["_" + fact] = bool(state.pop(fact))
        super().__setstate__(state)
        self._bind()

    def _apply(self, fn, recurse=True):
        # Module.to(dtype) converts every floating buffer. The decode metadata (min_s / tau_s, and the exact escape values) is
        # fp32 and must stay bit-exact: the kernels read it as float, and casting it to bf16 -- even if it is cast back to fp32
        # afterwards -- leaves each row's min / step rounded to 8 mantissa bits, i.e. weights off by up to ~tau (a diffusion
        # pipeline casting its text encoder to bf16 did exactly that). Only the DEVICE follows.
        out = apply_keeping_fp32_metadata(self, fn, recurse)
        self._bind()
        return out

    def _bind(self):
        """Fix the forward function: that of the device set by backends.run_on (weights kept on the host and
        uploaded for each visit), else of the device the pack is on. Called when the module is built and whenever it
        moves (_apply); forward never looks it up. Code that replaces _buffers directly does not come through here:
        it must call backends.run_on when it is set up."""
        if self._buffers.get("ids") is None:      # parked: the buffers come back later, the binding stays
            return
        from qv_band.backends import open as open_backend
        dev = self.__dict__.get("_run_on") or self.ids.device
        be, binding = open_backend(dev), self.__dict__.get("_binding")
        self.__dict__["_fwd"] = be.use_plan(self, binding) if binding is not None and \
            binding.hardware == be.caps.name else be.bind_linear(self)

    def plan(self, binding):
        """Use the functions that the execution plan chose (core.Binding); its facts must be those of this weight."""
        have = dict(cert=self.bf16_certified, gemm=self.bf16_gemm, missing=self.fp16_table_missing)
        if any(binding.facts[k] != v for k, v in have.items()):
            raise RuntimeError(f"{getattr(self, '_where', 'qvb8 linear')}: the execution plan does not fit this weight")
        self.__dict__["_binding"] = binding
        self._bind()
        return self

    def _not_planned(self, name):
        if self.__dict__.get("_binding") is not None:
            raise RuntimeError(f"{getattr(self, '_where', 'qvb8 linear')}: {name} was fixed by the execution plan")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._fwd(self, x)


def enable_bf16_gemm(model: nn.Module) -> tuple[int, int]:
    """Put every bf16-certified QVBandLinearV8 in `model` on the bf16 GEMM.

    The one switch every loader calls (diffusion transformers, embedding,
    reranker, LLMs). Packs are calibrated for fp16 AND bf16 first; the dtype
    that runs depends on the GPU (tech_doc/restore_precision_policy.md). Only
    modules whose pack carries the bf16 certificate (header restore code 3)
    are switched; an fp16-only pack stays on its certified fp16 path. Returns
    (switched, packed_linears) so the caller can log a pack that is fp16-only.
    """
    from qv_band.formats.qvb8r.module import QVBandLinearV8R        # qvb8r: the same ids, rANS-coded; same bf16 policy
    n = tot = 0
    for m in model.modules():
        if isinstance(m, (QVBandLinearV8, QVBandLinearV8R)):
            tot += 1
            if m.bf16_certified:
                m.bf16_gemm = True
                n += 1
    return n, tot


def footprint_report(module) -> dict:
    """What a packed module actually costs, and whether it is worth it.

    A QVB8 pack is meant to be SMALLER resident memory than the dense weights
    it replaces. It can fail at that, silently, and the failure is not obvious
    from the load log: the pipeline loads, the image comes out, and the only
    symptom is a peak far above what "compressed" implies.

    The reason is the escape set. Values outside the per-row virtual band are
    stored verbatim and listed by position, and each one costs an int64 index
    plus an fp32 value -- 12 bytes, against the 2 bytes of the plain fp16
    weight it is standing in for. So a band tight enough that most values
    escape is not a compressed model at all; it is a dense model in a format
    three times more expensive than dense.

    Measured on Z-Image-Turbo (6.15B params), identical code, one flag apart:

        tau=1e-3   ids  8.02 GB   escapes  0.03 GB (     5M)   1.31 B/param
        tau=1e-4   ids  8.46 GB   escapes 36.82 GB (6137M)   7.36 B/param

    6.137 of 6.15 billion weights escaped at tau=1e-4: peak VRAM 52.5 GB,
    against 13.1 GB for tau=1e-3. Same pictures.

    So this reports the ratio and lets the CALLER decide -- a 2.0 bytes/param
    yardstick is the dense-fp16 line, below which the pack is doing its job.
    Measuring is cheap (a walk over buffers that are already resident) and it
    is the only way to notice before allocating the memory rather than after.
    """
    import torch
    from qv_band.formats.qvb8.module import QVBandLinearV8 as _Lin

    ids = escapes = meta = 0
    n_esc = n_params = n_lin = 0
    for _, m in module.named_modules():
        if not isinstance(m, _Lin):
            continue
        n_lin += 1
        n_params += m.out_features * m.in_features
        ids += m.ids.numel() * m.ids.element_size()
        tabs = [m.esc_idx, m.esc_vals]
        if m.esc_idx_bf16.data_ptr() != m.esc_idx.data_ptr():      # a separate bf16 table costs its own memory
            tabs += [m.esc_idx_bf16, m.esc_vals_bf16]
        for t in tabs:
            if torch.is_tensor(t):
                n_esc += t.numel()
                escapes += t.numel() * t.element_size()
        for t in (m.min_s, m.tau_s, m.nbits, m.bit_off):
            if torch.is_tensor(t):
                meta += t.numel() * t.element_size()
    total = ids + escapes + meta
    return {
        'linears': n_lin,
        'params': n_params,
        'escape_count': n_esc,
        'ids_bytes': ids,
        'escape_bytes': escapes,
        'meta_bytes': meta,
        'total_bytes': total,
        'bytes_per_param': (total / n_params) if n_params else 0.0,
        'escape_ratio': (n_esc / n_params) if n_params else 0.0,
    }
