"""TP for mixture-of-experts blocks (Qwen3.5/3.6 MoE, e.g. Qwen3.6-35B-A3B): EXPERT PARALLEL, one expert = one PM.

A QVB8 MoE pack stores every expert as its own tables (gate_up_proj#expertN, down_proj#expertN), so an expert is a
natural partial matrix: card r holds the whole experts of its range [e0, e1) (uneven ranges by --tp-weights),
nothing is cut inside an expert.

Per block, every card:
  1. routes all tokens (router replicated: 256 x hidden, tiny) -- same top-k on every card;
  2. runs ITS experts for the tokens routed to them (other experts' weights are 0 for it);
  3. runs its share of the shared expert (columns of gate/up, rows of down: as a dense MLP);
  4. adds sigmoid(shared_gate(x)) * shared_partial -- the gate is a per-token scalar, so it distributes over the
     partial sums -- and ALL-REDUCES ONCE: sum over cards = routed experts + gated shared expert.

One all-reduce per MoE block, the same count as a dense MLP.
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import os
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from qv_band.formats.qvb8r.to_qvb8 import load_linear_any
from qv_band.parallel.group import split_weighted
from qv_band.parallel.share import column, row
from qv_band.run.expert_parallel import expert_range as _ep_range, localize, route_softmax_topk


class TPMoeBlock(nn.Module):
    def __init__(self, router, experts, e0, n_local, top_k, shared_gate_up, shared_down, shared_gate, tp,
                 hidden):
        super().__init__()
        self.router, self.experts = router, experts
        self.e0, self.n_local, self.top_k = e0, n_local, top_k
        self.sg, self.su = shared_gate_up                       # column shares of shared gate_proj, up_proj
        self.sd = shared_down                                    # row share (local part; no reduce here)
        self.shared_gate = shared_gate
        self.tp, self.hidden = tp, hidden

    def forward(self, h):
        shp = h.shape
        x = h.reshape(-1, self.hidden)
        top, idx = route_softmax_topk(self.router(x), self.top_k)       # run/expert_parallel.py: the common EP routing
        loc, w = localize(idx, top, self.e0, self.n_local)
        y = self.experts(x, loc, w) if self.n_local > 0 else torch.zeros_like(x)
        if self.sd is not None:
            sh = self.sd(F.silu(self.sg(x)) * self.su(x))
            y = y + torch.sigmoid(self.shared_gate(x)) * sh
        return self.tp.all_reduce(y).reshape(shp)


def _shard_path(path, rank):
    """An expert file of this card: from $QV_EP_SHARD_DIR/rank<R>/ when the pack was pre-split (scripts/tools/split_pack_ep.py),
    else from the pack folder."""
    d = os.environ.get("QV_EP_SHARD_DIR")
    if d:
        p = os.path.join(d, f"rank{rank}", os.path.basename(path))
        if os.path.exists(p):
            return p
    return path


def expert_range(num_experts, tp, weights=None):
    return _ep_range(num_experts, tp.rank, tp.world, weights)


def _shared_range(cfg, tp, weights):
    """This card's columns of the shared expert."""
    return split_weighted(cfg.shared_expert_intermediate_size, tuple(weights) if weights else (1,) * tp.world, tp.rank, unit=128)


def _files(pack, man, prefix) -> dict:
    """{layer: {name in its MoE block: file}}"""
    out, pat = {}, re.compile(re.escape(prefix) + r"layers\.(\d+)\.mlp\.(.+)")
    for key, ent in man.items():
        if m := pat.match(key):
            out.setdefault(int(m.group(1)), {})[m.group(2)] = os.path.join(pack, ent["pack"])
    return out


def moe_bytes(pack, man, cfg, tp, weights=None, prefix="model.language_model.", keep=None) -> int:
    """About how many bytes this card's part of the blocks needs: its experts, its share of the shared expert, and the
    routers and gates. keep(layer): whether this rank holds that layer (None: every layer)."""
    (e0, e1), (s0, s1) = expert_range(cfg.num_experts, tp, weights), _shared_range(cfg, tp, weights)
    total = 0.0
    for li, files in _files(pack, man, prefix).items():
        if keep is not None and not keep(li):
            continue
        for name, path in files.items():
            if "#expert" in name:
                part = e0 <= int(name.rsplit("#expert", 1)[1]) < e1
            else:
                part = (s1 - s0) / cfg.shared_expert_intermediate_size if name.startswith("shared_expert.") else 1
            total += part * os.path.getsize(path)
    return int(total)


def build_moe_blocks(model, pack, man, cfg, tp, device, weights=None, prefix="model.language_model.",
                     verbose=False, keep=None):
    """Replace every layer's HF MoE block (on meta) by a TPMoeBlock with this card's experts and shared share.
    keep(layer): whether this rank holds that layer (None: every layer; the others are another rank's)."""
    from qv_band.formats.qvb8.backends_experts import QVBandExpertsV8
    E, H = cfg.num_experts, cfg.hidden_size
    (e0, e1), (s0, s1) = expert_range(E, tp, weights), _shared_range(cfg, tp, weights)
    for li, files in sorted(_files(pack, man, prefix).items()):
        if keep is not None and not keep(li):
            continue
        def lin(name):
            return load_linear_any(files[name], device)
        router = lin("gate.weight").to(device)
        shared_gate = lin("shared_expert_gate.weight").to(device)
        sg = column(lin("shared_expert.gate_proj.weight"), [(s0, s1)], tp, device)
        su = column(lin("shared_expert.up_proj.weight"), [(s0, s1)], tp, device)
        sd = row(lin("shared_expert.down_proj.weight"), (s0, s1), tp, device).local
        gu = {e - e0: _shard_path(files[f"experts.gate_up_proj#expert{e:03d}"], tp.rank) for e in range(e0, e1)}
        dn = {e - e0: _shard_path(files[f"experts.down_proj#expert{e:03d}"], tp.rank) for e in range(e0, e1)}
        experts = QVBandExpertsV8.from_packfiles(gu, dn, num_experts=e1 - e0, device=device) if e1 > e0 else None
        blk = TPMoeBlock(router, experts, e0, e1 - e0, cfg.num_experts_per_tok, (sg, su), sd, shared_gate, tp, H)
        model.model.layers[li].mlp = blk
        if verbose and li % 10 == 0:
            print(f"[tp{tp.rank}] MoE layer {li}: experts {e0}..{e1 - 1}, shared cols {s0}..{s1}, "
                  f"VRAM {qdev.allocated(device) / 1e9:.2f} GB", flush=True)
    return e0, e1
