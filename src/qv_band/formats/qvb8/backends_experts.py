"""QVB8 CPU / expert-stack backends.

The CPU and MoE-expert readers the format registry (common/formats.py) offers for QVB8: same constructor keywords
and `from_packfile` signature as QVBandLinearV8, so nothing downstream has to know which reader it holds.
"""
from __future__ import annotations


from qv_band.backends import device as qdev
import os

import numpy as np
import torch
import torch.nn as nn

from qv_band.formats.qvb8.module import QVBandLinearV8


def _blob_shape(blob: bytes) -> tuple[int, int]:
    """(Q, P) from the header alone, for either container (QVBD or the legacy standalone QVB8 blob)."""
    if blob[:4] == b"QVBD":
        from qv_band.formats.qvb8.pack_container import _unpack_header
        return _unpack_header(blob)[:2]
    from qv_band.formats.qvb8.pack import read_header
    return read_header(blob)[:2]


TABLE_ROWS = 256                      # token rows with their own entry in the kernel table; more rows use the last one


def run_loop(experts, hidden_states, top_k_index, top_k_weights):
    return experts._forward_loop(hidden_states, top_k_index, top_k_weights)


# --expert-host N (a server flag, ai_engine/cli/kv_offload.py; QV_EXPERT_HOST=N): the last N experts of every layer (on this card) keep their packed ids in pinned host
# RAM. Few rows (a decode / verify step, a CUDA graph): the kernels read them straight over PCIe (one address space: the
# stack's bit offsets point at the host buffer). Many rows: they would read the same host expert once per token, so the
# host ids are first copied to a card buffer shared by all layers (one copy per layer and call) and read there.
HOST_STAGE_ROWS = 8                      # more token rows than this: stage the host experts on the card first
_SCRATCH: dict = {}


def host_expert_ids() -> frozenset:
    """The global expert ids (QV_EXPERT_HOST="1,5,15,23,100-127") that live in host RAM, in every layer."""
    out = set()
    for part in (os.environ.get("QV_EXPERT_HOST") or "").replace(" ", "").split(","):
        if part:
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return frozenset(out)


def _stage(s, role):
    """Point the host experts of stack s at the shared card buffer (copied now): their bit offsets move by `shift` bits.
    Returns the shift, to undo after the kernel (the same stream, so it runs after the launch)."""
    key = (s["ids"].device, role)                     # one buffer per projection, grown to the largest layer's host ids
    buf = _SCRATCH.get(key)
    if buf is None or buf.numel() < s["ids_host"].numel():
        _SCRATCH.pop(key, None)
        buf = _SCRATCH[key] = torch.empty(s["ids_host"].numel(), dtype=torch.uint8, device=s["ids"].device)
    buf[: s["ids_host"].numel()].copy_(s["ids_host"], non_blocking=True)
    shift = (buf.data_ptr() - s["ids_host"].data_ptr()) * 8
    s["bit_off"][s["cold"]] += shift
    return shift


MAX_GRID_Y = 65535          # CUDA's limit of grid.y (and z): the fused kernel puts one (token, expert) pair per row


def run_fused(experts, hidden_states, top_k_index, top_k_weights):
    """The fused kernel; more (token, expert) pairs than one launch holds go in token chunks (a long prefill)."""
    n = max(1, MAX_GRID_Y // max(1, top_k_index.shape[-1]))
    if hidden_states.shape[0] <= n:
        return _run_fused(experts, hidden_states, top_k_index, top_k_weights)
    return torch.cat([_run_fused(experts, hidden_states[a:a + n], top_k_index[a:a + n], top_k_weights[a:a + n])
                      for a in range(0, hidden_states.shape[0], n)])


def _run_fused(experts, hidden_states, top_k_index, top_k_weights):
    g, d = experts._stk
    staged = (g.get("ids_host") is not None and hidden_states.shape[0] > HOST_STAGE_ROWS
              and not qdev.capturing_stream())                              # (a CUDA graph step: always read over PCIe)
    if staged:
        sg, sd = _stage(g, "gate_up"), _stage(d, "down")
    try:
        return qdev.HW.qvb8_kernels().moe_experts(
            hidden_states.contiguous(), top_k_index.contiguous(),
            top_k_weights.float(),
            g["ids"], g["min_s"], g["tau_s"], g["nbits"], g["bit_off"], g["Q"], g["P"],
            d["ids"], d["min_s"], d["tau_s"], d["nbits"], d["bit_off"], d["Q"], d["P"],
            g["esc"], g["esc_vals"], d["esc"], d["esc_vals"])
    finally:
        if staged:
            g["bit_off"][g["cold"]] -= sg
            d["bit_off"][d["cold"]] -= sd


def run_grouped(experts, hidden_states, top_k_index, top_k_weights):
    """Few tokens, many experts shared between them (a verify step): the grouped tensor-core kernel with a plan built
    on the card, so a CUDA graph can hold it. One expert's tokens fit its span: 8 * nt >= the token rows."""
    rows = hidden_states.shape[0]
    return experts._forward_grouped_dev(hidden_states, top_k_index, top_k_weights, 2 if rows <= 16 else 4 if rows <= 32 else 8)


def loop_kernel(hardware: str):
    """The kernel of every hardware: one GEMM per expert that gets tokens. The input dtype is free (the kernels convert
    it); the key says fp16."""
    from qv_band.core import Kernel, KernelKey
    return Kernel(KernelKey("experts", "qvb8", hardware, "fp16"), "one GEMM per expert", run_loop)


class QVBandExpertsV8(nn.Module):
    """MoE expert stack backed by QVB8 packs.

    Holds one QVBandLinearV8 per expert per projection and runs HF's own
    routing maths over them (the fused decode path is build_stack below).
    """

    def __init__(self, gate_up_experts, down_experts, *, num_experts: int,
                 act_fn=None):
        super().__init__()
        # Validate the expert lists up front. Without it a short
        # list is only caught when routing happens to select a missing
        # expert, as a bare "IndexError: index 2 is out of range" from the
        # ModuleList -- no mention of experts, the stack, or how many were
        # expected. from_packfiles already checks its packfile maps, but
        # this constructor is public and is what a caller building experts
        # by hand reaches.
        gate_up_experts = list(gate_up_experts)
        down_experts = list(down_experts)
        if len(gate_up_experts) != num_experts:
            raise ValueError(f"expected {num_experts} gate_up_proj experts, "
                             f"got {len(gate_up_experts)}")
        if len(down_experts) != num_experts:
            raise ValueError(f"expected {num_experts} down_proj experts, "
                             f"got {len(down_experts)}")
        self.num_experts = int(num_experts)
        self.gate_up_experts = nn.ModuleList(gate_up_experts)
        self.down_experts = nn.ModuleList(down_experts)
        self.act_fn = act_fn if act_fn is not None else nn.SiLU()
        # Stacked layout for the fused decode kernel (see build_stack): None =
        # not built yet, False = cannot be used for this stack.
        self._stk = None
        self.first_expert = 0
        self.run = (run_loop, run_loop)             # the function for each number of token rows; prepare() fixes it
        self.plan_line = "not prepared"             # what prepare() chose, for the start log

    @classmethod
    def from_packfiles(cls, gate_up_packfiles: dict[int, str],
                       down_packfiles: dict[int, str], *,
                       num_experts: int, act_fn=None, first_expert: int = 0,
                       device: str = "cuda",
                       tau: float | None = None) -> "QVBandExpertsV8":
        """`tau` is accepted for call-site compatibility and ignored (every
        pack carries its own certified tau)."""
        missing_gu = [e for e in range(num_experts) if e not in gate_up_packfiles]
        missing_dn = [e for e in range(num_experts) if e not in down_packfiles]
        if missing_gu or missing_dn:
            raise ValueError(
                f"QVBandExpertsV8 requires every expert packed -- missing "
                f"gate_up: {missing_gu[:10]}, down: {missing_dn[:10]}")
        def one(path):                               # a .qvb8r file: its ids as a QVB8 table (lossless; the fused
            if path.endswith(".qvb8r"):              # expert kernel reads QVB8 only)
                from qv_band.formats.qvb8r.to_qvb8 import load_linear_any
                return load_linear_any(path, device).to(device)
            return QVBandLinearV8.from_packfile(path, device=device)
        gu = [one(gate_up_packfiles[e]) for e in range(num_experts)]
        dn = [one(down_packfiles[e]) for e in range(num_experts)]
        out = cls(gu, dn, num_experts=num_experts, act_fn=act_fn)
        out.first_expert = int(first_expert)          # the global id of local expert 0 (--expert-host lists global ids)
        out.prepare()                                # refused (loop kept) when the experts are not on a CUDA card
        return out

    # -- fused decode path ------------------------------------------------
    def fused_problem(self) -> str | None:
        """Why the fused kernel cannot run these experts, or None. Reads facts only."""
        if "silu" not in type(self.act_fn).__name__.lower():
            return f"the activation is {type(self.act_fn).__name__}, not SiLU"
        gu, dn = list(self.gate_up_experts), list(self.down_experts)
        for mods in (gu, dn):
            if not mods:
                return "there are no experts"
            first = mods[0]
            if not (first.ids.is_cuda or first.ids.is_pinned()):      # (a host expert: --expert-host)
                return "the experts are not on a CUDA card"
            if any(m.esc_idx.numel() and m.fp16_table_missing for m in mods):
                return "the pack has no fp16 escape table"
            if any((m.out_features, m.in_features) != (first.out_features, first.in_features) for m in mods):
                return "the experts have different shapes"
            if first.in_features % 8:
                return f"the experts' width {first.in_features} is not a multiple of 8"
        if (gu[0].out_features, gu[0].in_features) != (2 * dn[0].in_features, dn[0].out_features):
            return "the gate/up and down shapes do not fit together"
        return None

    def build_stack(self) -> bool:
        """Concatenate every expert's packed ids into ONE buffer per
        projection, with per-row metadata laid out (expert, row), so a single
        grouped kernel can serve any set of selected experts (see
        qvb8_moe_experts_forward in qvb8_cuda.cu). Each expert module keeps
        working: its `ids` becomes a VIEW of the stacked buffer and the original
        allocation is freed, so the peak extra memory is one expert.

        Returns False (nothing is built) when fused_problem() has a reason. Cached."""
        if self._stk is not None:
            return self._stk is not False
        self._stk = False
        if self.fused_problem():
            return False
        gu, dn = list(self.gate_up_experts), list(self.down_experts)

        def stack(mods):
            dev, Q, P = mods[0].ids.device, int(mods[0].out_features), int(mods[0].in_features)
            want = host_expert_ids() if dev.type == "cuda" else frozenset()
            cold = [i for i in range(len(mods)) if self.first_expert + i in want]      # local indices in host RAM
            iscold = set(cold)
            n_cold = len(cold)
            offs, total, total_c = [0] * len(mods), 0, 0
            for i, m in enumerate(mods):
                sz = (m.ids.numel() + 15) // 16 * 16
                if i in iscold:
                    offs[i] = total_c
                    total_c += sz
                else:
                    offs[i] = total
                    total += sz
            ids_all = torch.zeros(total + 64, dtype=torch.uint8, device=dev)
            ids_host = torch.zeros(total_c + 64, dtype=torch.uint8, pin_memory=True) if n_cold else None
            for i, m in enumerate(mods):
                n = m.ids.numel()
                dst = ids_host if i in iscold else ids_all
                dst[offs[i]:offs[i] + n].copy_(m.ids)
                m.ids = dst[offs[i]:offs[i] + n]            # view; frees the original
            # a host expert's bit offsets reach its own buffer from the card buffer's address (one address space)
            shift = (ids_host.data_ptr() - ids_all.data_ptr()) * 8 if n_cold else 0
            bo = [m.bit_off + o * 8 + (shift if i in iscold else 0) for i, (m, o) in enumerate(zip(mods, offs))]
            return dict(
                ids_host=ids_host, cold=torch.tensor(cold, dtype=torch.long, device=dev),
                ids=ids_all,
                min_s=torch.stack([m.min_s for m in mods]).contiguous(),
                tau_s=torch.stack([m.tau_s for m in mods]).contiguous(),
                nbits=torch.stack([m.nbits for m in mods]).contiguous(),
                bit_off=torch.stack(bo).contiguous(),
                Q=Q, P=P,
                # the escapes the small-row kernels of one linear use (the fp16 table): (expert * Q + row) * P + column
                esc=torch.cat([m.esc_idx.to(torch.int64) + e * Q * P for e, m in enumerate(mods)]).contiguous(),
                esc_vals=torch.cat([m.esc_vals.float() for m in mods]).contiguous())
        self._stk = (stack(gu), stack(dn))
        return True


    def prepare(self) -> None:
        """Once the experts are on their card (backends.prepare, or the first from_packfiles on a card): build the
        stack when the fused kernel can run these experts, and fix the kernel for each number of token rows.
        building it early changes nothing there."""
        from qv_band.backends import open as open_backend
        from qv_band.core import KernelTable, OpSpec, PlanError, WeightInfo
        self.build_stack()
        be = open_backend(self._stk[0]["ids"].device if self._stk else self.gate_up_experts[0].ids.device)
        why, first = self.fused_problem(), self.gate_up_experts[0]
        kernels = be.expert_kernels()
        key, table = kernels[0].key, KernelTable(kernels)
        spec = OpSpec("experts", "experts", "fp16", "fp16", (self.num_experts, first.out_features, first.in_features))
        choices, _, problems = table.choose(spec, key, WeightInfo("experts", "qvb8", spec.shape, 0,
                                                       {"fused": why, "host": bool(self._stk and self._stk[0].get("ids_host") is not None)}),
                                            TABLE_ROWS)
        if problems:
            raise PlanError(problems)
        self.run = table.functions(key, choices, TABLE_ROWS)
        self.plan_line = f"{key}; {', '.join(map(str, choices))}" + (f" (no fused kernel: {why})" if why else "")

    @classmethod
    def fused_max_tokens(cls, device) -> int:
        return qdev.HW.moe_fused_max_tokens

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor) -> torch.Tensor:
        rows = max(1, min(top_k_index.shape[0], len(self.run) - 1))
        return self.run[rows](self, hidden_states, top_k_index, top_k_weights)

    MOE_NT = 16                       # token groups of 8 per span: a span holds at most 8 * MOE_NT tokens

    def _grouped_meta(self):
        """Row order, tile widths and escape runs of the stack for the grouped kernel (built once, a few MB): rows
        of one width sit together in `perm` so most 16-row tiles take the fixed-width decode."""
        if getattr(self, "_gm", None) is None:
            g, d = self._stk
            out = []
            for s in (g, d):
                E, Q, P = s["nbits"].shape[0], s["Q"], s["P"]
                nb = s["nbits"].to(torch.int32)
                perm = torch.sort(nb, dim=1, stable=True).indices.to(torch.int32).contiguous()
                srt = torch.gather(nb, 1, perm.long())
                T = (Q + 15) // 16
                pad = T * 16 - Q
                hi = torch.nn.functional.pad(srt, (0, pad), value=0).view(E, T, 16)
                lo = torch.nn.functional.pad(srt, (0, pad), value=1 << 20).view(E, T, 16)
                mx, mn = hi.amax(-1), lo.amin(-1)
                tile_nb = torch.where(mx == mn, mx, torch.zeros_like(mx)).to(torch.int32).contiguous()
                rows = s["esc"] // P
                n = rows.numel()
                brk = torch.ones(n, dtype=torch.bool, device=rows.device)
                if n > 1:
                    brk[1:] = rows[1:] != rows[:-1]
                starts = torch.cat([torch.nonzero(brk).view(-1), torch.full((1,), n, device=rows.device)]).contiguous()
                out.append((perm, tile_nb, starts))
            self._gm = out
        return self._gm

    def _forward_grouped(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                         top_k_weights: torch.Tensor) -> torch.Tensor:
        """Many tokens: one grouped GEMM per projection that decodes the qvb8 weights in registers into the tensor-core
        mma (no fp16 weight copy), over the tokens sorted by expert."""
        k_ = qdev.HW.qvb8_kernels()
        dev, (T, k) = hidden_states.device, top_k_index.shape
        flat = top_k_index.reshape(-1).long()                 # the kernels read int64 expert ids
        hidden_states = hidden_states.contiguous()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat + 1, minlength=self.num_experts + 1).tolist()   # the one host sync
        tok = order // k
        xs = k_.moe_gather(hidden_states, tok)
        blk, spans, espan, start = 8 * self.MOE_NT, [], [], counts[0]
        for e in range(self.num_experts):
            c = counts[e + 1]
            espan.append((start, c))
            for a in range(0, c, blk):
                spans.append((e, start + a, min(blk, c - a), 0))
            start += c
        spans = torch.tensor(spans, dtype=torch.int32).to(dev)
        espan = torch.tensor(espan, dtype=torch.int32).to(dev)
        (gp, gt, gs), (dp, dt, ds) = self._grouped_meta()
        g, d = self._stk

        def run(x, s, perm, tile, starts):
            return k_.moe_grouped(x, s["ids"], s["min_s"].reshape(-1), s["nbits"].reshape(-1),
                                  s["bit_off"].reshape(-1), s["tau_s"].reshape(-1), perm.reshape(-1),
                                  tile.reshape(-1), spans, s["esc"], s["esc_vals"], starts, espan,
                                  s["P"], s["Q"], self.MOE_NT)
        h = self._act(k_, run(xs, g, gp, gt, gs), g["Q"] // 2, hidden_states)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=dev)
        return k_.moe_combine(run(h, d, dp, dt, ds), inv, top_k_weights.contiguous(), flat, T)

    def grouped_ok(self) -> bool:
        """Whether the grouped tensor-core kernel can serve these experts: a stack, widths the mma tiles take (multiples
        of 128), an sm80+ card."""
        if not self._stk:
            return False
        g, d = self._stk
        return g["P"] % 128 == 0 and d["P"] % 128 == 0 and g.get("ids_host") is None   # (host experts: the fused kernel only)

    def _act(self, k_, y, inter, like):
        """h = act(gate) * up in fp16 for the down GEMM. SiLU (every model so far) is one fused kernel; another
        activation takes the same roundings through torch ops."""
        if isinstance(self.act_fn, nn.SiLU):
            return k_.moe_act(y, inter, like)
        gate, up = y.half().to(like.dtype).chunk(2, -1)
        return (self.act_fn(gate) * up).clamp(-65504, 65504).half()

    def _forward_grouped_dev(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                             top_k_weights: torch.Tensor, nt: int = 2) -> torch.Tensor:
        """The grouped kernel with the routing plan built ON the card (no host sync, so a CUDA graph can hold it): one
        span per expert (at most 8 * nt tokens each: the caller has at most that many rows), empty ones exit."""
        k_ = qdev.HW.qvb8_kernels()
        dev, (T, k) = hidden_states.device, top_k_index.shape
        flat = top_k_index.reshape(-1).long()                 # the kernels read int64 expert ids
        hidden_states = hidden_states.contiguous()
        order = torch.argsort(flat, stable=True)
        counts = torch.zeros(self.num_experts + 1, dtype=torch.long, device=dev).index_add_(      # bincount syncs the host
            0, flat + 1, torch.ones_like(flat))
        cnt, start = counts[1:], counts[0] + torch.cumsum(counts[1:], 0) - counts[1:]
        e = torch.arange(self.num_experts, device=dev)
        zero = torch.zeros_like(e)
        spans = torch.stack([e, start, cnt, zero], 1).to(torch.int32).contiguous()
        espan = torch.stack([start, cnt], 1).to(torch.int32).contiguous()
        tok = order // k
        xs = k_.moe_gather(hidden_states, tok)
        (gp, gt, gs), (dp, dt, ds) = self._grouped_meta()
        g, d = self._stk

        def run(x, s, perm, tile, starts):
            return k_.moe_grouped(x, s["ids"], s["min_s"].reshape(-1), s["nbits"].reshape(-1),
                                  s["bit_off"].reshape(-1), s["tau_s"].reshape(-1), perm.reshape(-1),
                                  tile.reshape(-1), spans, s["esc"], s["esc_vals"], starts, espan,
                                  s["P"], s["Q"], nt)
        h = self._act(k_, run(xs, g, gp, gt, gs), g["Q"] // 2, hidden_states)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=dev)
        return k_.moe_combine(run(h, d, dp, dt, ds), inv, top_k_weights.contiguous(), flat, T)

    @staticmethod
    def _call(mod, x):
        """mod(x); an expert whose ids are in host RAM (--expert-host) is read from a card copy made for this call
        (the copy carries the same 64 spare bytes after the ids that a stacked expert has behind it)."""
        if mod.ids.is_cuda:
            return mod(x)
        host = mod.ids
        tmp = torch.zeros(host.numel() + 64, dtype=torch.uint8, device=x.device)
        tmp[: host.numel()].copy_(host, non_blocking=True)
        mod.ids = tmp[: host.numel()]
        try:
            return mod(x)
        finally:
            mod.ids = host

    def _forward_loop(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor,
                      top_k_weights: torch.Tensor) -> torch.Tensor:
        """Run routed experts with one sorted routing plan.

        The old path built an ``E x top_k x tokens`` one-hot tensor, reduced it
        for every expert, and then ran ``where`` for every hit.  That is a
        sizeable temporary allocation for wide MoE stacks.  Sorting the
        flattened expert ids once replaces those repeated reductions with
        one stable partition; each expert still receives its own independent
        output and the same top-k weighted index_add.
        """
        if qdev.HW.moe_grouped_min_rows and self.grouped_ok():          # (0 on a backend without the grouped kernel)
            return self._forward_grouped(hidden_states, top_k_index, top_k_weights)
        final = torch.zeros_like(hidden_states)
        n_tokens, top_k = top_k_index.shape
        flat_expert = top_k_index.reshape(-1)
        flat_weight = top_k_weights.reshape(-1)
        token_ids = torch.arange(n_tokens, device=hidden_states.device,
                                 dtype=torch.long).repeat_interleave(top_k)
        order = torch.argsort(flat_expert, stable=True)
        sorted_expert = flat_expert.index_select(0, order)
        # expert -1 = a skipped pair (an expert-parallel card's experts of other cards, a padding row): sorted first,
        # counted in bin 0 and passed over
        counts = torch.bincount(sorted_expert + 1, minlength=self.num_experts + 1)
        # ONE GPU->CPU sync for the whole routing plan, not one per expert.
        # `int(counts[e])` inside the loop below was a separate device sync
        # per expert: a 128-expert, 40-layer MoE decode step paid ~5120
        # synchronisations for ONE token, and every one of them drains the
        # pipeline and blocks the next kernel launch. That is the difference
        # between the MoE running at full speed and at roughly half. One
        # `.tolist()` here moves the same counts to the host once and the
        # loop below then reads plain Python ints.
        counts_host = counts.tolist()
        start = counts_host[0]
        for e in range(self.num_experts):
            count = counts_host[e + 1]
            if count == 0:
                continue
            end = start + count
            sel = order[start:end]
            tok = token_ids.index_select(0, sel)
            cur = hidden_states.index_select(0, tok)
            gate, up = self._call(self.gate_up_experts[e], cur).chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            h = self._call(self.down_experts[e], h)
            h = h * flat_weight.index_select(0, sel)[:, None]
            final.index_add_(0, tok, h.to(final.dtype))
            start = end
        return final
