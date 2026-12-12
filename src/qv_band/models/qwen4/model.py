"""Qwen4 MoE (model_type qwen4_moe) forward for the engine: no HF modeling, no HF generate.

Structure (config.json text_config): 40 layers = 10 x (3 Gated-DeltaNet + 1 sparse attention), each followed by a
MoE (256 experts top-8 + a gated shared expert); the hidden state is 4 gated-residual streams wide (8192) between
blocks; a hashed n-gram embedding is injected before layer 1; a final mixer reduces the streams for the head.

Mechanisms (framework kinds):
  gated residual     layers/gated_residual.py
  sparse attention   layers/sparse_attention.py (indexer: blocks of 4, top 512 blocks = 2048 tokens + unfinished block)
  n-gram embedding   layers/ngram_embedding.py (one packed table, one gather)
  Gated-DeltaNet     fla chunk / recurrent kernels
  linears, experts   formats/qvb8 (QVBandLinearV8, QVBandExpertsV8: fused kernel for small token counts)
  weights            run/pack_weights.Weights (checkpoint names; dense bundle or the certified qvb8 restore)

RAGGED BATCH: forward(rows) takes several requests (rows of different lengths, each with its own state); every linear,
router and expert runs once over all their tokens; only the token-mixing parts (Gated-DeltaNet scan + conv, attention,
the n-gram conv) run per request.

STATE of one request: pos; per Gated-DeltaNet layer the conv inputs [conv_dim, K-1] and the recurrent state
[Hv, Dk, Dv] fp32; per attention layer K / V [Hk, cap, D] (n valid) and the indexer state; the n-gram ids + conv
rows; "h" = the 4-stream hidden of the last token(s) (the MTP drafter's input).
The maths follows the reference op for op in the model dtype.
"""
from __future__ import annotations

import json
import math
import os
from qv_band.formats.qvb8 import bundle

import torch
import torch.nn.functional as F

from qv_band.backends import device as qdev
from qv_band.layers.gated_residual import GatedResidual
from qv_band.layers.ngram_embedding import NGramTable, PLEInject
from qv_band.layers.sparse_attention import (IndexState, SparseIndexer, attend_selected, causal_attention,
                                              masked_attention, rms1, rope_partial, dense_fits, selected_attention_gathered)
from qv_band.run.pack_weights import Weights
from qv_band.models.qwen4.static import StaticMixin

LM = "model.language_model."


def _lin(mod, x):
    return mod(x).to(x.dtype)


def tp_of(c):
    """(tp, rank, world) of this card: c["tp"] is parallel/threads.ThreadTP or parallel/group.TPGroup, or None."""
    tp = c.get("tp")
    return (tp, tp.rank, tp.world) if tp is not None and tp.world > 1 else (None, 0, 1)


def _reduce(tp, y):
    """The sum of every card's partial result (row-parallel outputs); unchanged on one card."""
    return y if tp is None else tp.all_reduce(y)


class Rope:
    """cos / sin of the rotated channels (partial rotary) for given positions, in the model dtype. Text positions:
    the three mrope grids are equal, so this is the plain rotation."""

    def __init__(self, head_dim, partial, theta, dtype, device, mrope_section=(11, 11, 10)):
        dim = int(head_dim * partial)
        self.inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        self.dt = dtype
        # interleaved mrope: frequency i reads the H position when i % 3 == 1 (i < 3 * sec[1]), W when i % 3 == 2
        # (i < 3 * sec[2]), else T (reference recomposition_frequencies)
        n = self.inv.shape[0]
        axis = torch.zeros(n, dtype=torch.long)
        for d, off in ((1, 1), (2, 2)):
            axis[off: mrope_section[d] * 3: 3] = d
        self.axis = axis.to(device)
        self._on = {}                                                       # (inv, axis) per card (layer split)

    def _at(self, dev):
        if dev == self.inv.device:
            return self.inv, self.axis
        if dev not in self._on:
            self._on[dev] = (self.inv.to(dev), self.axis.to(dev))
        return self._on[dev]

    def __call__(self, pos):
        """pos [T] (text: the three axes equal) or [3, T] (T / H / W positions: image tokens) -> cos, sin [T, dim]."""
        inv, axis = self._at(pos.device)
        if pos.dim() == 1:
            f = pos.float()[:, None] * inv[None]
        else:
            f3 = pos.float()[:, :, None] * inv[None, None]                      # [3, T, n]
            f = f3.gather(0, axis.view(1, 1, -1).expand(1, f3.shape[1], -1))[0]
        emb = torch.cat([f, f], -1)
        return emb.cos().to(self.dt), emb.sin().to(self.dt)


def pos_map(st):
    """Token index -> rotary position of one request: the index (+ the request's offset after images); [3, T] while a
    token lies in the prompt's image part (st["img3"]: the 3-D positions of the prompt, set by the vision adapter)."""
    P, delta = st.get("img3"), int(st.get("delta", 0))
    if P is None:
        return (lambda idx: idx + delta) if delta else (lambda idx: idx)

    def f(idx):
        Pd = P if P.device == idx.device else P.to(idx.device)            # (layer split: another card)
        inside = idx < Pd.shape[1]
        out = (idx + delta).view(1, -1).expand(3, -1).clone()
        if bool(inside.any()):
            j = idx[inside]
            out[:, inside] = Pd[:, j]
        return out
    return f


# ------------------------------------------------------------------------------------------------- layers
class GDN:
    def __init__(self, W, p, c):
        """Tensor parallel: this card's key heads [k0, k1) and their value heads (whole groups); out_proj by its input
        columns, the cards' partial outputs summed."""
        from qv_band.parallel.group import split_even
        a = p + "linear_attn."
        HkF, HvF, self.Dk, self.Dv = c["lin_k_heads"], c["lin_v_heads"], c["lin_k_dim"], c["lin_v_dim"]
        self.tp, r, w = tp_of(c)
        g = HvF // HkF
        k0, k1 = split_even(HkF, w, r)
        v0, v1 = k0 * g, k1 * g
        self.Hk, self.Hv = k1 - k0, v1 - v0
        self.kd, self.vd = self.Hk * self.Dk, self.Hv * self.Dv
        self.conv_dim, self.K, self.eps = 2 * self.kd + self.vd, c["conv"], c["eps"]
        kdF = HkF * self.Dk
        Dk, Dv = self.Dk, self.Dv
        chans = [(k0 * Dk, k1 * Dk), (kdF + k0 * Dk, kdF + k1 * Dk), (2 * kdF + v0 * Dv, 2 * kdF + v1 * Dv)]
        self.g_chans, self.g_conv = chans, 2 * kdF + HvF * Dv              # this card's global places (parallel/shares.py)
        self.g_v, self.g_HvF = (v0, v1), HvF
        if w == 1:
            self.in_qkv, self.in_q = W.linear(a + "in_proj_qkv.weight"), None
        else:                                      # q, k, v rows of this card: three row ranges of in_proj_qkv
            self.in_qkv = None                     # (attributes, not a list: the loader loads the linears it sees)
            self.in_q, self.in_k, self.in_v = (W.linear(a + "in_proj_qkv.weight", rows=rr) for rr in chans)
        vr = (v0 * Dv, v1 * Dv) if w > 1 else None
        self.in_z = W.linear(a + "in_proj_z.weight", rows=vr)
        hr = (v0, v1) if w > 1 else None
        self.in_b, self.in_a = W.linear(a + "in_proj_b.weight", rows=hr), W.linear(a + "in_proj_a.weight", rows=hr)
        self.out = W.linear(a + "out_proj.weight", cols=vr)
        cw = W.dense(a + "conv1d.weight").reshape(-1, self.K)
        if w > 1:
            cw = torch.cat([cw[x:y] for x, y in chans])
        self.conv_w = cw.reshape(self.conv_dim, 1, self.K).contiguous()
        self.dt_bias = W.dense(a + "dt_bias", torch.float32)[v0:v1].contiguous()
        self.A = (-W.dense(a + "A_log", torch.float32).exp())[v0:v1].contiguous()
        self.norm_w = W.dense(a + "norm.weight")

    def proj_qkv(self, x):
        if self.in_q is None:
            return _lin(self.in_qkv, x)
        return torch.cat([_lin(self.in_q, x), _lin(self.in_k, x), _lin(self.in_v, x)], -1)

    def mark(self, tree):
        """export: this card's state with its global places (any card count restores it, parallel/shares.py)."""
        from qv_band.parallel.shares import part
        return {"conv": part(tree["conv"], 0, self.g_chans, self.g_conv), "rec": part(tree["rec"], 0, [self.g_v], self.g_HvF)}

    def unmark(self, tree):
        from qv_band.parallel.shares import take
        if not isinstance(tree.get("conv"), dict):
            return tree
        return {"conv": take(tree["conv"], self.g_chans), "rec": take(tree["rec"], [self.g_v])}

    def new_state(self, dt, dev):
        return {"conv": torch.zeros(self.conv_dim, self.K - 1, dtype=dt, device=dev),
                "rec": torch.zeros(self.Hv, self.Dk, self.Dv, dtype=torch.float32, device=dev)}

    def scan_inputs(self, qkv_rows, st):
        """conv over [state | new] -> (q, k, v) for one request; conv state advances."""
        x = torch.cat([st["conv"], qkv_rows.t()], 1)                       # [C, K-1+T]
        st["conv"] = x[:, -(self.K - 1):].clone()
        y = F.silu(F.conv1d(x.unsqueeze(0), self.conv_w, groups=self.conv_dim))[0].t()   # [T, C]
        T = y.shape[0]
        q, k, v = torch.split(y, [self.kd, self.kd, self.vd], -1)
        rep = self.Hv // self.Hk
        q = q.reshape(1, T, self.Hk, self.Dk).repeat_interleave(rep, 2)
        k = k.reshape(1, T, self.Hk, self.Dk).repeat_interleave(rep, 2)
        return q, k, v.reshape(1, T, self.Hv, self.Dv)

    def __call__(self, x, lens, states, record=False):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
        qkv, z = self.proj_qkv(x), _lin(self.in_z, x)
        beta = torch.sigmoid(_lin(self.in_b, x))
        g = self.A * F.softplus(_lin(self.in_a, x).float() + self.dt_bias)
        outs, a = [], 0
        for T, st in zip(lens, states):
            sl = slice(a, a + T)
            if record:                                                     # a speculative verify: rollback inputs
                st["undo"] = (st["conv"].clone(), st["rec"].clone(), qkv[sl], g[sl], beta[sl])
            q, k, v = self.scan_inputs(qkv[sl], st)
            fn = fused_recurrent_gated_delta_rule if T == 1 or record else chunk_gated_delta_rule
            o, st["rec"] = fn(q, k, v, g=g[sl].unsqueeze(0), beta=beta[sl].unsqueeze(0),
                              initial_state=st["rec"].unsqueeze(0), output_final_state=True,
                              use_qk_l2norm_in_kernel=True)
            st["rec"] = st["rec"][0]
            outs.append(o[0])
            a += T
        o = torch.cat(outs, 0)                                              # [N, Hv, Dv]
        of = o.float()
        of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + self.eps)
        o = (self.norm_w * of.to(x.dtype)) * torch.sigmoid(z.view_as(o).float())     # gate: sigmoid (output_gate_type)
        return _reduce(self.tp, _lin(self.out, o.to(x.dtype).reshape(x.shape[0], -1)))

    def keep(self, st, keep):
        """Roll a verify back to its first `keep` tokens: rescan them from the saved state (exact, sequential)."""
        from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
        conv, rec, qkv, g, beta = st.pop("undo")
        if keep == qkv.shape[0]:
            return
        st["conv"], st["rec"] = conv, rec
        if keep == 0:
            return
        q, k, v = self.scan_inputs(qkv[:keep], st)
        _, r = fused_recurrent_gated_delta_rule(q, k, v, g=g[:keep].unsqueeze(0), beta=beta[:keep].unsqueeze(0),
                                                initial_state=st["rec"].unsqueeze(0), output_final_state=True,
                                                use_qk_l2norm_in_kernel=True)
        st["rec"] = r[0]


class KVBuf:
    """K / V of one attention layer and request: [Hk, cap, D], n valid (capacity doubles)."""
    __slots__ = ("k", "v", "n")

    def __init__(self, k=None, v=None, n=0):
        self.k, self.v, self.n = k, v, n

    def append(self, k, v):                                                # k, v [Hk, T, D]
        T = k.shape[1]
        if self.k is None or self.n + T > self.k.shape[1]:
            cap = max(256, 1 << math.ceil(math.log2(self.n + T)))
            nk = torch.empty(k.shape[0], cap, k.shape[2], dtype=k.dtype, device=k.device)
            nv = torch.empty_like(nk)
            if self.n:
                nk[:, :self.n].copy_(self.k[:, :self.n]); nv[:, :self.n].copy_(self.v[:, :self.n])
            self.k, self.v = nk, nv
        self.k[:, self.n:self.n + T].copy_(k)
        self.v[:, self.n:self.n + T].copy_(v)
        self.n += T

    def clone(self):
        if self.k is None:
            return KVBuf()
        return KVBuf(self.k[:, :self.n].clone(), self.v[:, :self.n].clone(), self.n)

    def truncate(self, n):
        self.n = n

    def dense(self):
        return self.k[:, : self.n], self.v[:, : self.n]

    def gather(self, idx):
        """idx [T, P] (-1 = none) -> K, V [T, P, Hk, D]."""
        i = idx.clamp(min=0)
        return self.k[:, i].permute(1, 2, 0, 3), self.v[:, i].permute(1, 2, 0, 3)

    def nbytes(self):
        return 0 if self.k is None else 2 * self.k.numel() * self.k.element_size()


class QSA:
    def __init__(self, W, p, c):
        """Tensor parallel: this card's query heads [h0, h1) and the KV heads they read (whole GQA groups, or a part of
        one group: that KV head is then on several cards); o_proj by its input columns, the partial outputs summed.
        The indexer is small: every card computes it whole, so every card selects the same tokens."""
        from qv_band.parallel.group import split_even
        a = p + "self_attn."
        HF, HkF, self.D, self.eps = c["heads"], c["kv_heads"], c["head_dim"], c["eps"]
        self.tp, r, w = tp_of(c)
        g = HF // HkF
        h0, h1 = split_even(HF, w, r)
        g0, g1 = h0 // g, (h1 - 1) // g + 1
        self.H, self.Hk = h1 - h0, g1 - g0
        self.g_kv = (g0, g1)                                               # this card's global KV heads (parallel/shares.py)
        if self.H % self.Hk or (self.H // self.Hk != g and self.Hk != 1):
            raise ValueError(f"Qwen4 TP: {w} cards do not split {HF} query / {HkF} KV heads into whole groups")
        D = self.D
        sp = w > 1
        self.q = W.linear(a + "q_proj.weight", rows=(h0 * 2 * D, h1 * 2 * D) if sp else None)
        self.k = W.linear(a + "k_proj.weight", rows=(g0 * D, g1 * D) if sp else None)
        self.v = W.linear(a + "v_proj.weight", rows=(g0 * D, g1 * D) if sp else None)
        self.o = W.linear(a + "o_proj.weight", cols=(h0 * D, h1 * D) if sp else None)
        self.qn, self.kn = 1.0 + W.dense(a + "q_norm.weight", torch.float32), 1.0 + W.dense(a + "k_norm.weight", torch.float32)
        self.ix_proj = W.linear(a + "indexer.index_qk_proj.weight")
        self.ix = SparseIndexer(c["ix_heads"], c["ix_dim"], c["ix_ratio"], c["ix_budget"], c["eps"],
                                1.0 + W.dense(a + "indexer.q_layernorm.weight", torch.float32),
                                1.0 + W.dense(a + "indexer.k_layernorm.weight", torch.float32))
        self.scale = self.D ** -0.5
        self.kv_kind = c.get("kv_cache", "bf16")                         # bf16: KVBuf; qvb8: kv/block_qkv.BlockQKV
        self.dt, self.dev = c["dtype"], c["device"]

    def mark(self, tree):
        """export: the KV per GLOBAL head (qvb8: each head's blocks in the wire format, kv/pages.py; bf16: its rows), so
        any card count restores it (parallel/shares.py); the indexer state is the same on every card."""
        from qv_band.parallel.shares import heads
        kv, g0 = tree["kv"], self.g_kv[0]
        if "_kvq8" in kv:
            from qv_band.kv.pages import wire_heads
            per = [wire_heads(w) for w in kv["blocks"]] if kv["blocks"] else None
            one = lambda t, i: None if t is None else t[i:i + 1]
            hs = {g0 + i: {"_kvq8": kv["_kvq8"], "H": 1, "D": kv["D"], "tk": one(kv["tk"], i), "tv": one(kv["tv"], i),
                           "blocks": [per[0][i], per[1][i]] if per else []} for i in range(kv["H"])}
        else:
            one = lambda t, i: None if t is None else t[i:i + 1]
            hs = {g0 + i: {"_kv16": kv["_kv16"], "k": one(kv["k"], i), "v": one(kv["v"], i)} for i in range(self.Hk)}
        return {"kv": heads(hs), "ix": tree["ix"]}

    def unmark(self, tree):
        from qv_band.parallel.shares import take_heads
        kv = tree["kv"]
        if "_heads" not in kv:
            return tree
        hs = take_heads(kv, *self.g_kv)
        cat = lambda key: None if hs[0][key] is None else torch.cat([h[key] for h in hs], 0)
        if "_kvq8" in hs[0]:
            from qv_band.kv.pages import wire_join
            blocks = [wire_join([h["blocks"][j] for h in hs]) for j in range(2)] if hs[0]["blocks"] else []
            kv = {"_kvq8": hs[0]["_kvq8"], "H": len(hs), "D": hs[0]["D"], "tk": cat("tk"), "tv": cat("tv"), "blocks": blocks}
        else:
            kv = {"_kv16": hs[0]["_kv16"], "k": cat("k"), "v": cat("v")}
        return {"kv": kv, "ix": tree["ix"]}

    def new_state(self):
        if self.kv_kind == "qvb8":
            from qv_band.kv.block_qkv import BlockQKV
            return {"kv": BlockQKV(self.Hk, self.D, self.dt, self.dev), "ix": IndexState()}
        return {"kv": KVBuf(), "ix": IndexState()}

    def __call__(self, x, lens, states, pos0s, rope, record=False, pmaps=None):
        """pmaps: per row, token index -> rotary position (model.pos_map); None = the index."""
        N = x.shape[0]
        self.rope = rope
        qg = _lin(self.q, x).view(N, self.H, 2 * self.D)
        q, gate = qg[..., : self.D], qg[..., self.D:].reshape(N, -1)
        q = rms1(q, self.qn, self.eps)
        k = rms1(_lin(self.k, x).view(N, self.Hk, self.D), self.kn, self.eps)
        v = _lin(self.v, x).view(N, self.Hk, self.D)
        iqk = _lin(self.ix_proj, x)
        Hi, Di = self.ix.Hi, self.ix.Di
        iq = rms1(iqk[:, : Hi * Di].view(N, Hi, Di), self.ix.q_w1, self.eps)
        iraw = iqk[:, Hi * Di:]
        outs, a = [], 0
        for r_, (T, st, p0) in enumerate(zip(lens, states, pos0s)):
            sl = slice(a, a + T)
            pos = torch.arange(p0, p0 + T, device=x.device)
            pm = pmaps[r_] if pmaps is not None else (lambda i: i)
            rp = lambda ps, pm=pm: rope(pm(ps))
            st["rp"] = rp                                                  # (keep(): the indexer re-extends with it)
            cos, sin = rp(pos)
            qq = rope_partial(q[sl], cos[:, None], sin[:, None])
            kk = rope_partial(k[sl], cos[:, None], sin[:, None])
            iqq = rope_partial(iq[sl], cos[:, None], sin[:, None])
            kv = st["kv"]
            if record:                                                     # a speculative verify: rollback inputs
                ix = st["ix"]
                st["undo"] = (kv.n, 0 if ix.blocks is None else ix.blocks.shape[0],
                              None if ix.raw is None else ix.raw.clone(), iraw[sl], p0)
            self.ix.extend(st["ix"], iraw[sl], p0, rp)
            kv.append(kk.transpose(0, 1), v[sl].transpose(0, 1))
            if self.kv_kind == "qvb8" and T > 16:                          # (Volta: the WMMA twin of the kernel)
                # a prompt chunk on the qvb8 store: attention on the ids (paper II), the selection as a block bitmap; no
                # dense or gathered copy of the context (backends/cuda/sel_ids_attn)
                sb = self.ix.select_bits(st["ix"], iqq, pos)
                if sb is None:
                    K, V = kv.dense()
                    o = causal_attention(qq, K, V, self.scale)            # (context <= the indexer budget: all keys)
                else:
                    from qv_band.layers.bind import kernels
                    o = kernels("sparse attention prefill", ["attn.selected_ids"], qq.dtype).selected_ids(
                        qq, kv, sb[0], sb[1], pos, self.scale, self.ix.ratio)
                outs.append(o.reshape(T, -1))
                a += T
                continue
            sel = self.ix.select(st["ix"], iqq, pos)
            # a prompt chunk: the selection as a mask on tensor cores; a few rows (decode / verify): gather the selection
            if sel is not None and T <= 16:
                Ks, Vs = kv.gather(sel)
                o = attend_selected(qq, Ks, Vs, sel, self.scale)
            elif sel is not None and not dense_fits(qq.device, kv.n, self.Hk, self.D, qq.element_size()):
                o = selected_attention_gathered(kv, qq, sel, self.scale)           # a context too long to decode densely on this card: the selection only
            else:
                K, V = kv.dense()
                o = causal_attention(qq, K, V, self.scale) if sel is None else masked_attention(qq, K, V, sel, self.scale)
            outs.append(o.reshape(T, -1))
            a += T
        o = torch.cat(outs, 0) * torch.sigmoid(gate)
        return _reduce(self.tp, _lin(self.o, o))

    def keep(self, st, keep):
        """Roll a verify back to its first `keep` tokens: K / V by count, the indexer re-extended from its saved state."""
        n0, nb0, raw0, iraw, p0 = st.pop("undo")
        kv, ix = st["kv"], st["ix"]
        if n0 + keep == kv.n:
            return
        kv.truncate(n0 + keep)
        ix.blocks = None if nb0 == 0 else ix.blocks[:nb0]
        ix.raw = raw0
        if keep:
            self.ix.extend(ix, iraw[:keep], p0, st.get("rp", self.rope))


class MoE:
    def __init__(self, W, p, c, device):
        """Tensor parallel: routed experts [e0, e1) on this card (expert parallel; QV_EP_WEIGHTS for uneven cards),
        the shared expert split by its hidden units; router replicated; one sum of the cards' outputs."""
        from qv_band.parallel.group import split_even
        from qv_band.run.expert_parallel import ep_weights, expert_range
        m = p + "mlp."
        self.topk = c["topk"]
        self.tp, r, w = tp_of(c)
        ep_w = ep_weights()
        self.e0, self.e1 = expert_range(c["n_experts"], r, w, ep_w) if w > 1 else (0, c["n_experts"])
        self.router = W.dense(m + "gate.weight")
        I = int(W.mani[m + "shared_expert.gate_proj.weight"]["Q"]) if m + "shared_expert.gate_proj.weight" in W.mani \
            else W.dense(m + "shared_expert.gate_proj.weight").shape[0]
        ir = split_even(I, w, r) if w > 1 else None
        self.sg = W.linear(m + "shared_expert.gate_proj.weight", rows=ir)
        self.su = W.linear(m + "shared_expert.up_proj.weight", rows=ir)
        self.sd = W.linear(m + "shared_expert.down_proj.weight", cols=ir)
        self.sgate = W.linear(m + "shared_expert_gate.weight")
        self.prefix = m + "experts."
        self.experts = None                                                 # loaded after the linears

    def __call__(self, x, active=None):
        """active [N] bool (static slots: padding / idle rows False): those rows use no expert (index -1, weight 0)."""
        from qv_band.layers.bind import kernels
        fk = kernels("MoE router", ["moe.route_topk", "moe.silu_mul", "moe.shared_add"], x.dtype)
        shared = _lin(self.sd, fk.silu_mul(_lin(self.sg, x), _lin(self.su, x)))
        logits = F.linear(x, self.router)
        # softmax, top-k, renormalise; expert -1 = a skipped pair (both expert paths pass over it): experts of other
        # cards, idle / padding rows. One kernel (backends: moe.route_topk)
        w, idx = fk.route_topk(logits, self.topk, self.e0, self.e1, active)
        y = self.experts(x, idx, w)
        return _reduce(self.tp, fk.shared_add(y, _lin(self.sgate, x), shared))     # y + sigmoid(gate) * shared


class Layer:
    def __init__(self, W, c, i, device, prefix=None, kind=None):
        p = prefix or f"{LM}layers.{i}."
        self.i, self.kind = i, kind or c["layer_types"][i]
        self.attn_hc = GatedResidual(W, p + "attn_hyper_connection.", c["hc"], c["hidden"], c["eps"])
        self.mlp_hc = GatedResidual(W, p + "mlp_hyper_connection.", c["hc"], c["hidden"], c["eps"])
        self.mixer = GDN(W, p, c) if self.kind == "linear_attention" else QSA(W, p, c)
        self.moe = MoE(W, p, c, device)


# ------------------------------------------------------------------------------------------------- model
def config_of(pack):
    raw = json.load(open(os.path.join(pack, "config.json")))
    t = raw["text_config"]
    rp = t.get("rope_parameters") or {}
    return raw, {
        "hidden": t["hidden_size"], "layers": t["num_hidden_layers"], "layer_types": t["layer_types"],
        "heads": t["num_attention_heads"], "kv_heads": t["num_key_value_heads"], "head_dim": t["head_dim"],
        "eps": t["rms_norm_eps"], "hc": t["hc_count"], "conv": t["linear_conv_kernel_dim"],
        "lin_k_heads": t["linear_num_key_heads"], "lin_v_heads": t["linear_num_value_heads"],
        "lin_k_dim": t["linear_key_head_dim"], "lin_v_dim": t["linear_value_head_dim"],
        "ix_heads": t["indexer_n_heads"], "ix_dim": t["indexer_head_dim"], "ix_ratio": t["indexer_compress_ratio"],
        "ix_budget": t["indexer_budget"], "topk": t["num_experts_per_tok"], "n_experts": t["num_experts"],
        "rope_theta": rp.get("rope_theta", 1e7), "partial": rp.get("partial_rotary_factor", t.get("partial_rotary_factor", 0.25)),
        "ple_layers": [j - 1 for j in t.get("ple_layer_ids", [])], "ngram": t["ngram_size"],
        "heads_per_ngram": t["heads_per_ngram"], "ple_kernel": t["ple_conv_kernel_size"],
        "eos": t["eos_token_id"][0] if isinstance(t["eos_token_id"], list) else t["eos_token_id"],
        "vocab": t["vocab_size"], "max_pos": t.get("max_position_embeddings", 1 << 20),
        "mtp_layers": t.get("mtp_num_hidden_layers", 0),
    }


class Qwen4Model(StaticMixin):
    def __init__(self, pack, device="cuda", dtype=torch.bfloat16, ngram_device=None, kv_cache="bf16", tp=None):
        from qv_band.formats.qvb8.backends_experts import QVBandExpertsV8
        from qv_band.formats.qvb8.embedding import QVBandEmbeddingV8
        from qv_band.run.start_plan import plain_bytes
        self.pack, self.device, self.dt = pack, device, dtype
        self.raw, c = config_of(pack)
        if kv_cache not in ("bf16", "qvb8"):
            raise ValueError(f"Qwen4: --kv-cache bf16 or qvb8 (got {kv_cache!r})")
        c.update(dtype=dtype, device=device, kv_cache=kv_cache, tp=tp)
        self.tp, rank, world = tp_of(c)
        # layer split over the cards of this process (--pipeline, run/placement.py): each card its layers' weights and
        # states; embedding, head, final mixer, MTP and vision on the last card (placement.main)
        from qv_band.run import placement as _pl
        pdevs = _pl.requested()
        if pdevs and self.tp is not None:
            raise ValueError("Qwen4: --pipeline and tensor parallel together are not supported")
        self.pl = _pl.build(pdevs, pack, pack, c["layers"]) if pdevs else None
        if self.pl is not None:
            device = self.device = self.pl.main
            c["device"] = device
            print(f">>> qwen4 layer split: {self.pl.describe()}", flush=True)
        self.cfg = c
        # Gated-DeltaNet prefill kernels of this hardware (fla's chunk kernels spill and reserve ~4 GB on sm70): the same
        # installer the hybrid HF models use (backends/base.py NAMED "hybrid.gdn_prefill")
        import types
        from qv_band.layers.bind import kernels
        with qdev.device_ctx(device):
            qdev.HW.load_kernels([device])
            kernels("hybrid layers", ["hybrid.gdn_prefill"], dtype).gdn_prefill(
                types.SimpleNamespace(linear_key_head_dim=c["lin_k_dim"], linear_value_head_dim=c["lin_v_dim"]), dtype)
        W = Weights(pack, device, dtype, later=True)
        self.W = W
        self.Ws = {str(device): W}

        def W_of(d):
            if str(d) not in self.Ws:
                self.Ws[str(d)] = Weights(pack, d, dtype, later=True)
            return self.Ws[str(d)]
        dev_of = (lambda i: self.pl.card_of_layer(i)) if self.pl is not None else (lambda i: device)
        self.rope = Rope(c["head_dim"], c["partial"], c["rope_theta"], dtype, device)
        # layers on other machines (--pipeline HOST:PORT,local --pipeline-split s: QV_LAYERS_HERE / QV_STAGES): only the
        # layers [lo, hi) are built here; a stage worker (",only") holds nothing else
        here = _pl.layers_here()
        lo, hi, self.only = (here[0], here[1] or c["layers"], here[2]) if here else (0, c["layers"], False)
        self.layers = []
        for i in range(lo, hi):
            d = dev_of(i)
            L = Layer(W_of(d), dict(c, device=d), i, d)
            L.dev = d
            self.layers.append(L)
        self.L = {L.i: L for L in self.layers}                # layer index -> layer (a part holds a range)
        if not self.only:
            self.mixer = GatedResidual(W, LM + "hyper_connection_mixer.", c["hc"], c["hidden"], c["eps"], inject=False)
            self.lm_head = W.linear("lm_head.weight")
        # n-gram injection: one table of every shard (layers/ngram_embedding.NGramTable)
        self.ple = {}
        ng_dev = ngram_device or device
        for li in [x for x in c["ple_layers"] if x in self.L]:
            pre = f"{LM}layers.{li}.ple."
            Wp = W_of(dev_of(li))
            ng_dev = ngram_device or dev_of(li)
            shard_keys = sorted((k for k in W.mani if k.startswith(pre + "ple_embedding.ngram_embedding.shard_")),
                                key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]))
            # tensor parallel: this card's shards of the table (rows); a lookup sums the cards' rows
            from qv_band.parallel.group import split_even
            s0, s1 = split_even(len(shard_keys), world, rank) if world > 1 else (0, len(shard_keys))
            row0 = sum(int(W.mani[k]["Q"]) for k in shard_keys[:s0])
            table = NGramTable([os.path.join(pack, W.mani[k]["pack"]) for k in shard_keys[s0:s1]], ng_dev, dtype,
                               row0=row0, tp=self.tp)
            self.ple[li] = PLEInject(Wp, pre, table, c["hc"], c["hidden"], c["eps"], c["ngram"], c["heads_per_ngram"],
                                     c["ple_kernel"], c["eos"], dtype)
        # experts: one packed stack per layer
        stacks = []
        for L in self.layers:
            f = {}
            for proj in ("gate_up_proj", "down_proj"):
                blk = f"{L.moe.prefix}{proj}#expert"
                f[proj] = {int(k.rsplit("#expert", 1)[1]): os.path.join(pack, v["pack"])
                           for k, v in W.mani.items() if k.startswith(blk)}
            stacks.append(f)
        ex_bytes = sum(bundle.size(p) for L, f in zip(self.layers, stacks) for d in f.values()
                       for e, p in d.items() if L.moe.e0 <= e < L.moe.e1)
        plain = plain_bytes(os.path.join(pack, "model.safetensors"),
                            lambda key: device if key.startswith(LM) and ".visual." not in key else None, dtype)
        for d, Wd in self.Ws.items():                      # each card: the start check of its linears, then load them
            here = [L for L in self.layers if str(L.dev) == d]
            holders = ([L.mixer for L in here] + [L.moe for L in here] + [hc for L in here for hc in (L.attn_hc, L.mlp_hc)]
                       + [P for li, P in self.ple.items() if str(dev_of(li)) == d]
                       + ([self, self.mixer] if d == str(device) and not self.only else []))
            exb = sum(bundle.size(p) for L, f in zip(self.layers, stacks) if str(L.dev) == d for dd in f.values()
                      for e, p in dd.items() if L.moe.e0 <= e < L.moe.e1)
            ngb = sum(P.table.nbytes() for li, P in self.ple.items()
                      if str(dev_of(li)) == d and P.table.on_card(d))                     # host RAM / disk: not on the card
            Wd.load_linears(holders, tp, {"experts": exb, "plain weights, whole": plain.get(device, 0) if d == str(device)
                                          else 0, "n-gram table": ngb})
        ahead = 4                                         # layers whose expert files the disk reads while one is built
        mine = [[p for d in f.values() for e, p in d.items() if L.moe.e0 <= e < L.moe.e1] for L, f in zip(self.layers, stacks)]
        for k in range(ahead):
            if k < len(mine):
                bundle.prefetch(mine[k])
        for n, (L, f) in enumerate(zip(self.layers, stacks)):
            if n + ahead < len(mine):
                bundle.prefetch(mine[n + ahead])
            e0, e1 = L.moe.e0, L.moe.e1                   # this card's experts, numbered from 0
            # experts: where the hardware has no grouped kernel (V100) the fused kernel serves prefill rows up to this many
            # instead of the per-expert loop (host-bound). Measured on V100 with this model's 256 small experts: 387 vs 154
            # tok/s at 2048 rows. Set on the backend of THIS layer's card (the one its experts plan will open).
            from qv_band.backends import open as _open_backend
            _open_backend(L.dev).moe_loop_rows = 4096
            # The expert stack's own file extension picks the reader (the same idea as
            # run_inference's mixed-pack path): a .qvbq stack is NVFP4 (QVBQExperts,
            # in-kernel E2M1 decode), a .qvband stack is qvb8 (QVBandExpertsV8). qwen4's
            # MoE hands the experts card-local ids (idx - e0), which QVBQExperts matches
            # only when it holds expert 0 of the whole model, so NVFP4 experts run
            # single-card (every expert resident on one card).
            _gu0 = f["gate_up_proj"].get(e0) or next(iter(f["gate_up_proj"].values()))
            if os.path.splitext(_gu0)[1].lstrip(".") == "qvbq":
                from qv_band.formats.qvbq import QVBQExperts
                if e0 != 0 or e1 != c["n_experts"]:
                    raise NotImplementedError(
                        f"qwen4: NVFP4 (qvbq) experts are wired for single-card use only "
                        f"(this card would hold experts [{e0}, {e1}) of {c['n_experts']}); "
                        f"run without expert parallel, or repack the experts as qvb8")
                L.moe.experts = QVBQExperts.from_packfiles(
                    f["gate_up_proj"], f["down_proj"], num_experts=c["n_experts"],
                    act_fn=None, device=L.dev, experts=None, dtype=dtype)
            else:
                L.moe.experts = QVBandExpertsV8.from_packfiles(
                    {e - e0: f["gate_up_proj"][e] for e in range(e0, e1)},
                    {e - e0: f["down_proj"][e] for e in range(e0, e1)},
                    num_experts=e1 - e0, device=L.dev, first_expert=e0)
        ek = LM + "embed_tokens.weight"
        if self.only:
            self.embed = None
        elif ek in W.mani:
            from qv_band.common.formats import get_format             # the file's own reader (.qvband / .qvb8r)
            ep = os.path.join(pack, W.mani[ek]["pack"])
            self.embed = get_format(os.path.splitext(ep)[1][1:]).embedding.from_packfile(ep, out_dtype=dtype, device=device)
        else:
            w = W.dense(ek)
            self.embed = lambda ids: F.embedding(ids, w)
        self.mtp = None
        self.spec_width, self.spec_max_draft = 0, 0       # set by the Target when the MTP drafts
        self.keep_tokens = False                           # set by the Target with n-gram drafts (n-gram_with_mtp)
        self.capture, self.caps = [], {}                   # layers whose outputs an observer reads (Target.set_capture)
        from qv_band.engine.target_stage import StageClient, stages_from_env
        st_ = stages_from_env() if not self.only else []
        if st_ and (self.tp is not None or lo != st_[-1][2]):
            raise ValueError(f"Qwen4: remote stages {st_} must end where this machine's layers start ({lo}), no TP")
        self.stages = [StageClient(addr, a, b) for addr, a, b in st_]
        self.part_states = {}                              # a stage worker: its requests' states, by sid
        qdev.empty_cache()

    # --- requests
    def new_state(self):
        st = {"pos": 0, "h": None}
        if self.stages:
            from qv_band.engine.target_stage import StageRef
            st["_stage"] = [StageRef(c) for c in self.stages]          # the request's state on each stage
        for L in self.layers:
            st[L.i] = L.mixer.new_state(self.dt, L.dev) if L.kind == "linear_attention" else L.mixer.new_state()
        for li, P in self.ple.items():
            st[("ple", li)] = P.new_state(self.L[li].dev)
        if self.mtp is not None:
            st["mtp"] = self.mtp.new_state()
        return st

    def clone_state(self, st):
        """A deep copy (prefix store / reuse): tensors and state objects cloned at every level (sealed index blocks
        are shared: never written again)."""
        def cl(v):
            if isinstance(v, dict):
                return {k: cl(x) for k, x in v.items()}
            if isinstance(v, list):                       # e.g. the stage references: each clones its worker state
                return [cl(x) for x in v]
            return v.clone() if hasattr(v, "clone") else v
        return {k: cl(v) for k, v in st.items() if k not in ("h", "fed", "undo")}

    # --- the engine's shared prefix pool (--prefix-store shared): the state as a plain tree and back
    @staticmethod
    def _to_tree(v):
        from qv_band.kv.block_qkv import BlockQKV
        from qv_band.layers.ngram_embedding import PLEState
        if isinstance(v, dict):
            return {k: Qwen4Model._to_tree(x) for k, x in v.items() if k not in ("undo", "rp")}
        if isinstance(v, KVBuf):
            return {"_kv16": v.n, "k": None if v.k is None else v.k[:, : v.n], "v": None if v.v is None else v.v[:, : v.n]}
        if isinstance(v, BlockQKV):
            return {"_kvq8": v.nc, "H": v.H, "D": v.D, "tk": v.tk, "tv": v.tv, "blocks": v.export_closed()}
        if isinstance(v, IndexState):
            return {"_ix": 1, "blocks": v.blocks, "raw": v.raw}
        if isinstance(v, PLEState):
            return {"_ple": 1, "ctx": v.ctx, "conv": v.conv}
        return v

    def _from_tree(self, v, dev):
        from qv_band.kv.block_qkv import BlockQKV
        from qv_band.layers.ngram_embedding import PLEState
        t = lambda x: x.to(dev).clone() if torch.is_tensor(x) else x
        if isinstance(v, dict):
            if "_kv16" in v:
                return KVBuf(t(v["k"]), t(v["v"]), v["_kv16"])
            if "_kvq8" in v:
                b = BlockQKV(v["H"], v["D"], self.dt, dev)
                b.import_closed([{k: t(x) for k, x in w.items()} for w in v["blocks"]])
                b.tk, b.tv = t(v["tk"]), t(v["tv"])
                return b
            if "_ix" in v:
                return IndexState(t(v["blocks"]), t(v["raw"]))
            if "_ple" in v:
                return PLEState(t(v["ctx"]), t(v["conv"]))
            return {k: self._from_tree(x, dev) for k, x in v.items()}
        return t(v)

    def export_state(self, st):
        if self.stages:
            raise RuntimeError("--prefix-store shared with layers on another machine: not supported (the stage's part "
                               "of a prefix stays there); use the default prefix store")
        def one(k, v):
            t = self._to_tree(v)
            mx = getattr(self.L.get(k), "mixer", None) if isinstance(k, int) else None
            return mx.mark(t) if hasattr(mx, "mark") else t
        return {k: one(k, v) for k, v in st.items() if k not in ("h", "fed")}     # (the last forward's rows)

    def import_state(self, tree, device=None):
        """The pool's tree -> a live state on this process's cards (each layer's part on its own card)."""
        def dev_of(k):
            if isinstance(k, int):
                return self.L[k].dev
            if isinstance(k, tuple) and k[0] == "ple":
                return self.L[k[1]].dev
            return self.device
        def one(k, v):
            mx = getattr(self.L.get(k), "mixer", None) if isinstance(k, int) else None
            return self._from_tree(mx.unmark(v) if hasattr(mx, "unmark") else v, dev_of(k))
        st = {k: one(k, v) for k, v in tree.items()}
        st.setdefault("h", None)
        return st

    def state_nbytes(self, st):
        def nb(v):
            if isinstance(v, dict):
                return sum(nb(x) for x in v.values())
            if isinstance(v, torch.Tensor):
                return v.numel() * v.element_size()
            return (v.nbytes() + (v.host_nbytes() if hasattr(v, "host_nbytes") else 0)) if hasattr(v, "nbytes") and callable(v.nbytes) else 0
        return nb(st)         # (a stored prefix counts its host RAM too: the store's budget is host RAM)

    # --- forward
    def _run_layers(self, h, ids, states, lens, pos0s, pmaps, record):
        """This machine's layers over the rows (h [N, n*H] streams). Capture layers (set_capture): their outputs are
        kept in self.caps (layer index -> h [N, n*H])."""
        self.caps = {}
        for L in self.layers:
            if h.device != torch.device(L.dev):                            # layer split: the next card
                h = h.to(L.dev)
            if L.i in self.ple:
                ids_d = ids if ids[0].device == h.device else [t.to(h.device) for t in ids]
                h = h + self.ple[L.i](h, ids_d, [st[("ple", L.i)] for st in states], lens, record=record)
            x, inj = L.attn_hc.mix(h)
            sts = [st[L.i] for st in states]
            if L.kind == "linear_attention":
                y = L.mixer(x, lens, sts, record=record)
            else:
                y = L.mixer(x, lens, sts, pos0s, self.rope, record=record, pmaps=pmaps)
            h = GatedResidual.add(h, y, inj)
            x, inj = L.mlp_hc.mix(h)
            h = GatedResidual.add(h, L.moe(x), inj)
            if L.i in self.capture:
                self.caps[L.i] = h
        return h

    @torch.no_grad()
    def forward(self, rows, all_logits=False, record=False):
        """rows [(state, token ids)] -> logits fp32: of each row's last token [len(rows), vocab], or (all_logits) of
        every token [sum T, vocab]. record: a speculative verify (the states keep what a rollback needs)."""
        dev = self.device
        ids = [torch.as_tensor(r[1], dtype=torch.long, device=dev).view(-1) for r in rows]
        lens = [int(t.numel()) for t in ids]
        states = [r[0] for r in rows]
        pos0s = [st["pos"] for st in states]
        pmaps = [pos_map(st) for st in states]
        h = self.embed(torch.cat(ids)).to(self.dt)
        a = 0
        for r, T in zip(rows, lens):                   # image rows: (state, ids, (positions in the row, features))
            if len(r) > 2 and r[2] is not None:
                where, feats = r[2]
                h[a + torch.as_tensor(where, device=dev)] = feats.to(h.dtype)
            a += T
        h = h.repeat(1, self.cfg["hc"])
        for k, c in enumerate(self.stages):                 # the first layers run on other machines
            metas = [{"sid": st["_stage"][k].sid, "pos": st["pos"], "T": T, "record": bool(record),
                      "delta": int(st.get("delta", 0))} for st, T in zip(states, lens)]
            extra = {f"img3_{r}": st["img3"] for r, st in enumerate(states) if st.get("img3") is not None}
            h = c.forward(metas, h, torch.cat(ids), extra, device=dev).to(self.dt)
        h = self._run_layers(h, ids, states, lens, pos0s, pmaps, record)
        if h.device != torch.device(self.device):
            h = h.to(self.device)
        for st, T, t in zip(states, lens, ids):
            st["pos"] += T
            st["last_T"] = T
            if self.keep_tokens:                           # the request's tokens (n-gram drafts look them up)
                st["toks"] = t.clone() if st.get("toks") is None else torch.cat([st["toks"], t])
        ends = torch.tensor(lens, device=dev).cumsum(0) - 1
        a = 0
        for st, T, t in zip(states, lens, ids):                            # every token's streams: the MTP's input
            st["h"], st["fed"] = h[a:a + T], t
            if self.capture:                                               # an observer's rows (set_capture)
                st["cap"] = torch.cat([self._cap_rows(i, h, a, T).to(dev) for i in self.capture], -1)   # (layer split)
                st["cap_hash"] = (torch.cat([P.last_hash[a:a + T] for P in self.ple.values()], -1).int()
                                  if self.ple else None)                   # (the n-gram layer on another machine)
            a += T
        self.caps = {}
        sel = h if all_logits else h.index_select(0, ends)
        out, _ = self.mixer.mix(sel)
        return _lin(self.lm_head, out).float()

    def _cap_rows(self, i, h, a, T):
        """Captured rows a..a+T of layer i; i = n_layers: the final norm's output (what the head reads), in the
        streams' layout."""
        if i == self.cfg["layers"]:
            return self.mixer.mix(h[a:a + T])[0].repeat(1, self.cfg["hc"])
        return self.caps[i][a:a + T]

    # --- a stage worker's side (engine/target_stage.StageHost): this machine's layers for a main machine
    def part_forward(self, metas, h, ids, tensors):
        sts, lens, idl = [], [], []
        a = 0
        for r, m in enumerate(metas):
            st = self.part_states.get(int(m["sid"]))
            if st is None:
                if int(m["pos"]) != 0:
                    raise RuntimeError(f"stage: request {m['sid']} is unknown here but at position {m['pos']}")
                st = self.part_states[int(m["sid"])] = self.new_state()
            if int(m["pos"]) != st["pos"]:
                raise RuntimeError(f"stage: request {m['sid']} at {st['pos']} here, {m['pos']} on the main machine")
            st["delta"] = int(m.get("delta", 0))
            if f"img3_{r}" in tensors:
                st["img3"] = tensors[f"img3_{r}"]
            T = int(m["T"])
            sts.append(st); lens.append(T); idl.append(ids[a:a + T]); a += T
        h = self._run_layers(h.to(self.dt), idl, sts, lens, [st["pos"] for st in sts], [pos_map(st) for st in sts],
                             bool(metas[0].get("record")) if metas else False)
        for st, T in zip(sts, lens):
            st["pos"] += T
            st["last_T"] = T
        return h

    def part_keep(self, sid, keep):
        self.keep(self.part_states[sid], keep)

    def part_clone(self, src, dst):
        self.part_states[dst] = self.clone_state(self.part_states[src])

    def part_drop(self, sid):
        self.part_states.pop(sid, None)

    def part_reset(self):
        self.part_states.clear()

    # --- speculative rollback
    def keep(self, st, keep):
        """Of the last verify (forward(record=True)) keep the first `keep` tokens; the rest are rolled back."""
        n = st["last_T"]
        for k, c in enumerate(self.stages):
            c.call("keep", {"sid": st["_stage"][k].sid, "keep": int(keep)})
        for L in self.layers:
            L.mixer.keep(st[L.i], keep)
        for li, P in self.ple.items():
            P.keep(st[("ple", li)], keep)
        st["pos"] -= n - keep
        st["last_T"] = keep
        if st.get("toks") is not None:
            st["toks"] = st["toks"][: st["pos"]]
        if st.get("h") is not None:
            st["h"], st["fed"] = st["h"][:keep], st["fed"][:keep]
