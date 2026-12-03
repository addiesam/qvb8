"""QVB8 CPU / expert-stack backends.

The CPU and MoE-expert readers the format registry (common/formats.py) offers for QVB8: same constructor keywords
and `from_packfile` signature as QVBandLinearV8, so nothing downstream has to know which reader it holds.
"""
from __future__ import annotations


from qv_band.backends import device as qdev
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


def run_fused(experts, hidden_states, top_k_index, top_k_weights):
    g, d = experts._stk
    return qdev.HW.qvb8_kernels().moe_experts(
        hidden_states.contiguous(), top_k_index.contiguous(),
        top_k_weights.float(),
        g["ids"], g["min_s"], g["tau_s"], g["nbits"], g["bit_off"], g["Q"], g["P"],
        d["ids"], d["min_s"], d["tau_s"], d["nbits"], d["bit_off"], d["Q"], d["P"],
        g["esc"], g["esc_vals"], d["esc"], d["esc_vals"])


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
        self.run = (run_loop, run_loop)             # the function for each number of token rows; prepare() fixes it
        self.plan_line = "not prepared"             # what prepare() chose, for the start log

    @classmethod
    def from_packfiles(cls, gate_up_packfiles: dict[int, str],
                       down_packfiles: dict[int, str], *,
                       num_experts: int, act_fn=None,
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
        gu = [QVBandLinearV8.from_packfile(gate_up_packfiles[e], device=device)
              for e in range(num_experts)]
        dn = [QVBandLinearV8.from_packfile(down_packfiles[e], device=device)
              for e in range(num_experts)]
        out = cls(gu, dn, num_experts=num_experts, act_fn=act_fn)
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
            if not first.ids.is_cuda:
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
            offs, total = [], 0
            for m in mods:
                offs.append(total)
                total += (m.ids.numel() + 15) // 16 * 16
            ids_all = torch.zeros(total + 64, dtype=torch.uint8, device=dev)
            for off, m in zip(offs, mods):
                n = m.ids.numel()
                ids_all[off:off + n].copy_(m.ids)
                m.ids = ids_all[off:off + n]            # view; frees the original
            return dict(
                ids=ids_all,
                min_s=torch.stack([m.min_s for m in mods]).contiguous(),
                tau_s=torch.stack([m.tau_s for m in mods]).contiguous(),
                nbits=torch.stack([m.nbits for m in mods]).contiguous(),
                bit_off=torch.stack([m.bit_off + o * 8 for m, o in zip(mods, offs)]).contiguous(),
                Q=Q, P=P,
                # the escapes the small-row kernels of one linear use (the fp16 table): (expert * Q + row) * P + column
                esc=torch.cat([m.esc_idx.to(torch.int64) + e * Q * P for e, m in enumerate(mods)]).contiguous(),
                esc_vals=torch.cat([m.esc_vals.float() for m in mods]).contiguous())
        self._stk = (stack(gu), stack(dn))
        return True


    def prepare(self) -> None:
        """Once the experts are on their card (backends.prepare, or the first from_packfiles on a card): build the
        stack when the fused kernel can run these experts, and fix the kernel for each number of token rows.
        generation/int8_moe asks for the same stack first and reuses it, so building it early changes nothing there."""
        from qv_band.backends import open as open_backend
        from qv_band.core import KernelTable, OpSpec, PlanError, WeightInfo
        be = open_backend(self.gate_up_experts[0].ids.device)
        self.build_stack()
        why, first = self.fused_problem(), self.gate_up_experts[0]
        kernels = be.expert_kernels()
        key, table = kernels[0].key, KernelTable(kernels)
        spec = OpSpec("experts", "experts", "fp16", "fp16", (self.num_experts, first.out_features, first.in_features))
        choices, _, problems = table.choose(spec, key, WeightInfo("experts", "qvb8", spec.shape, 0, {"fused": why}),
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
        final = torch.zeros_like(hidden_states)
        n_tokens, top_k = top_k_index.shape
        flat_expert = top_k_index.reshape(-1)
        flat_weight = top_k_weights.reshape(-1)
        token_ids = torch.arange(n_tokens, device=hidden_states.device,
                                 dtype=torch.long).repeat_interleave(top_k)
        order = torch.argsort(flat_expert, stable=True)
        sorted_expert = flat_expert.index_select(0, order)
        counts = torch.bincount(sorted_expert, minlength=self.num_experts)
        # ONE GPU->CPU sync for the whole routing plan, not one per expert.
        # `int(counts[e])` inside the loop below was a separate device sync
        # per expert: a 128-expert, 40-layer MoE decode step paid ~5120
        # synchronisations for ONE token, and every one of them drains the
        # pipeline and blocks the next kernel launch. That is the difference
        # between the MoE running at full speed and at roughly half. One
        # `.tolist()` here moves the same counts to the host once and the
        # loop below then reads plain Python ints.
        counts_host = counts.tolist()
        start = 0
        for e in range(self.num_experts):
            count = counts_host[e]
            if count == 0:
                continue
            end = start + count
            sel = order[start:end]
            tok = token_ids.index_select(0, sel)
            cur = hidden_states.index_select(0, tok)
            gate, up = self.gate_up_experts[e](cur).chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            h = self.down_experts[e](h)
            h = h * flat_weight.index_select(0, sel)[:, None]
            final.index_add_(0, tok, h.to(final.dtype))
            start = end
        return final
