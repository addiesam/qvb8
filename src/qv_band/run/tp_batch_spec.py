"""Several users at once WITH DFlash on a TP service: B sequence slots, each drafts its own block, ONE verify for all.

Every step: each drafting slot proposes T-1 tokens (its own DFlash context); all B slots then run T tokens through ONE
CUDA graph ([B, T] tokens: each weight read once for B*T rows); each slot keeps what its target agrees with
(n_accepted + 1 tokens) and commits only that: KV positions past it are masked and later overwritten, each DeltaNet
layer restores the state after its kept token from the per-token history, the conv window from the window history.
Output is exactly greedy decoding per slot (verified drafts only).

A slot that does not draft this step (no drafter, its acceptance paused, or just admitted) still runs in the shared
step with its last token followed by padding, and keeps 1 token. Free slots run padding (overwritten at the next
prefill). New requests are prefilled into a free slot with the chunked HF forward (as tp_graph.prefill_hf), which also
feeds that slot's drafter the prompt's target features.

Every card runs the same calls in the same order: card 0 broadcasts each admission, which slots draft, and the drafts
(the split drafter's collectives need every card to draft the same slots). Adaptive drafting per slot as tp_graph."""
from __future__ import annotations

import os

import time

import torch
import torch.nn.functional as F

from qv_band.engine.static_decode import StaticQKV

from qv_band.layers.bind import kernels
from qv_band.engine.spec import SpecPlanner
from qv_band.backends import device as qdev
from qv_band.run.tp_batch import BatchService
from qv_band.run.tp_graph import raw_last_tap, tap_features

PACK_TAU = float(os.environ.get("QV_STATE_TAU", "0") or 0) or None


class SpecBatchDecoder:
    def __init__(self, model, tcfg, device, B, max_len, T, capture_layers=()):
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
        self.M, self.model, self.cfg, self.dev = M, model, tcfg, device
        self.B, self.L, self.T = B, max_len, T
        self.caps = list(capture_layers)
        dt = torch.float16
        self.layers = list(model.model.layers)
        if any(getattr(l, "_mhc_settings", None) for l in self.layers):
            raise ValueError("mHC layers (SenseNova): the batched TP decoder does not run them (USERS=1 / tp_graph only)")
        from qv_band.run.tp_batch import layer_state
        self.state = layer_state(self.layers, B, max_len, T, dt, device)
        H = tcfg.hidden_size
        self.h_in = torch.zeros(B, T, H, dtype=dt, device=device)
        self.pos = torch.zeros(B, dtype=torch.long, device=device)
        self.keep = torch.ones(B, dtype=torch.long, device=device)
        self.tok_out = torch.zeros(B, T, dtype=torch.long, device=device)
        self.logits_out = None                    # [B, T, vocab] of the last run (sampling; allocated by the warm-up)
        self.first_logits = {}                    # slot -> the prompt's last logits (sampling the first token)
        self.feats = torch.zeros(B, T, max(1, len(self.caps)) * H, dtype=dt, device=device)
        self.bidx = torch.arange(B, device=device)
        self.tar = torch.arange(T, device=device)
        self.graphs, self.commit_graph = {}, None
        row_det = os.environ.get("QV_ROW_DETERMINISTIC", "1") == "1"       # bit-identical rows at any batch / T
        self._k = kernels("TP decode", ["tp.gdn_fused"] + (["tp.row_deterministic_norms"] if row_det else []), dt)
        if row_det:
            self._k.row_deterministic_norms(model)

    # ------------------------------------------------------------------ T tokens for every slot
    def _gdn(self, m, x, T, conv, rec, hn, hist):
        B = self.B
        mixed = m.in_proj_qkv(x).transpose(1, 2)                           # [B, C, T]
        z = m.in_proj_z(x).reshape(B, T, -1, m.head_v_dim)
        b, a = m.in_proj_b(x), m.in_proj_a(x)                              # [B, T, Hv]
        n = conv.shape[-1]
        w = torch.cat([conv, mixed.to(conv.dtype)], dim=-1)                # [B, C, n + T]
        hn[:, :, :n + T].copy_(w)
        out = F.conv1d(w, m.conv1d.weight, m.conv1d.bias, groups=w.shape[1])[:, :, -T:]
        mixed = F.silu(out).to(x.dtype).transpose(1, 2)                    # [B, T, C]
        q, k, v = torch.split(mixed, [m.key_dim, m.key_dim, m.value_dim], dim=-1)
        q = q.reshape(B, T, -1, m.head_k_dim)
        k = k.reshape(B, T, -1, m.head_k_dim)
        v = v.reshape(B, T, -1, m.head_v_dim)
        beta = b.sigmoid()
        g = -m.A_log.float().exp() * F.softplus(a.float() + m.dt_bias)
        r = m.num_v_heads // m.num_k_heads
        if r > 1:
            q, k = q.repeat_interleave(r, dim=2), k.repeat_interleave(r, dim=2)
        Hv = v.shape[2]
        tb = lambda t: t.float().transpose(0, 1).reshape(T, B * Hv, *t.shape[3:]).contiguous()   # [T, B*Hv, ...]
        o = self._k.gdn_fused(tb(q), tb(k), tb(v), g.float().transpose(0, 1).reshape(T, B * Hv).contiguous(),
                      beta.float().transpose(0, 1).reshape(T, B * Hv).contiguous(),
                      rec.view(B * Hv, m.head_k_dim, m.head_v_dim), hist[:T], PACK_TAU)       # [T, B*Hv, dv]
        o = o.to(x.dtype).view(T, B, Hv, m.head_v_dim).transpose(0, 1)                         # [B, T, Hv, dv]
        o = m.norm(o.reshape(-1, m.head_v_dim), z.reshape(-1, m.head_v_dim)).reshape(B, T, -1)
        return m.out_proj(o)

    def _attn(self, m, x, T, kv, cos, sin):
        B, hd = self.B, m.head_dim
        q, gate = torch.chunk(m.q_proj(x).view(B, T, -1, hd * 2), 2, dim=-1)
        gate = gate.reshape(B, T, -1)
        q = m.q_norm(q).transpose(1, 2)
        k = m.k_norm(m.k_proj(x).view(B, T, -1, hd)).transpose(1, 2)
        v = m.v_proj(x).view(B, T, -1, hd).transpose(1, 2)
        q, k = self.M.apply_rotary_pos_emb(q, k, cos, sin)
        kv.write(k, v, self.pos)
        o, _ = kv.attn(q, (self.pos - kv.lc).clamp(min=0).view(B, 1) + self.tar[None, :T] + 1, m.scaling)
        return m.o_proj(o.to(x.dtype).transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(gate))

    def _step(self, T):
        B = self.B
        h = self.h_in[:, :T]
        posT = (self.pos[:, None] + self.tar[None, :T]).clamp(max=self.L - 1)        # [B, T]
        cos, sin = self.model.model.rotary_emb(h, posT.view(1, B, T).expand(3, B, T))
        caps = {}
        from qv_band.run.tp_common import layer_step
        gdn = lambda m, x, st: self._gdn(m, x, T, *st[1:])
        attn = lambda m, x, st: self._attn(m, x, T, st[1], cos, sin)
        for i, (layer, st) in enumerate(zip(self.layers, self.state)):
            h = layer_step(layer, st, h, gdn, attn)
            if i in self.caps:
                caps[i] = h
        hn = self.model.model.norm(h)
        if len(self.layers) in self.caps:                    # drafter source "final_postnorm"
            caps[len(self.layers)] = hn
        if self.caps:
            self.feats[:, :T].copy_(torch.cat([caps[i] for i in self.caps], dim=-1))
        logits = self.model.lm_head(hn)
        self.tok_out[:, :T].copy_(logits.argmax(-1))
        if self.logits_out is None:
            self.logits_out = torch.empty(self.B, self.T, logits.shape[-1], dtype=torch.float32, device=self.dev)
        self.logits_out[:, :T].copy_(logits)

    def _commit(self):
        c = self.keep                                                      # [B], tokens kept per slot (1..T)
        B = self.B
        for st in self.state:
            if st[0] == "gdn":
                conv, rec, hn, hist = st[1:]
                n = conv.shape[-1]
                Hv = rec.shape[1]
                rec.copy_(hist.view(hist.shape[0], B, Hv, *rec.shape[2:])[c - 1, self.bidx])
                idx = (c[:, None] + torch.arange(n, device=self.dev)[None, :])[:, None, :].expand(B, hn.shape[1], n)
                conv.copy_(torch.gather(hn, 2, idx))
        self.pos.add_(c).clamp_(max=self.L - 1 - self.T)                  # free slots must stay in range
        for st in self.state:                                              # qvb8 KV: c keys kept, a full tail sealed
            if st[0] == "attn":
                st[1].set_len(self.pos)

    @torch.no_grad()
    def capture(self, warm=2):
        from qv_band.run.tp_common import capture_steps
        self.graphs, self.commit_graph = capture_steps(self.dev, self._step, {1, self.T}, warm, commit=self._commit)
        self.pos.zero_()

    @torch.no_grad()
    def run(self, tokens, T):
        """tokens: [B][T] ids (padding for slots that do not draft / are free). Returns tok_out [B][T]."""
        e = self.model.model.embed_tokens(torch.tensor(tokens, device=self.dev).view(self.B, T))
        self.h_in[:, :T].copy_(e.to(self.dev, non_blocking=True))
        g = self.graphs.get(T)
        if g is not None:
            g.replay()
        else:
            self._step(T)
        return self.tok_out[:, :T].tolist()

    @torch.no_grad()
    def commit(self, keep):
        self.keep.copy_(torch.tensor(keep, dtype=torch.long, device=self.dev))
        if self.commit_graph is not None:
            self.commit_graph.replay()
        else:
            self._commit()

    # ------------------------------------------------------------------ a new conversation into slot b
    @torch.no_grad()
    def prefill_slot(self, b, ids, drafter=None, chunk=int(os.environ.get("QV_TP_PREFILL_CHUNK", "512"))):
        from transformers import DynamicCache
        n = len(ids)
        assert n < self.L - 1 - self.T, f"prompt of {n} tokens: slot context is {self.L}"
        cache = DynamicCache(config=self.model.config)
        t = torch.tensor([ids], device=self.dev)
        last = None
        if drafter is not None:
            drafter._reset_state()
        raw_last_tap(self.model, self.caps)
        for p in range(0, n, chunk):
            out = self.model.model(input_ids=t[:, p:p + chunk], past_key_values=cache, use_cache=True,
                                   output_hidden_states=drafter is not None and bool(self.caps))
            last = out.last_hidden_state[:, -1:]
            if drafter is not None and self.caps:
                drafter.observe_features(p, tap_features(out, self.caps, self.model))
        lg = self.model.lm_head(last)[0, -1]
        self.first_logits[b] = lg.float()
        tok = int(lg.argmax())
        from qv_band.run.tp_common import load_slot_state
        load_slot_state(self.state, cache, b, n)
        del cache
        self.pos[b] = n
        if drafter is not None:
            drafter.reset(ids + [tok])
            drafter.pos = n + 1
        return tok


def _spec_step(bd, drafters, slots, active, draft_mask, tp, device, sp=None):
    """One shared step on every card: draft (slots in draft_mask), broadcast the drafts, verify all, commit.
    sp (card 0): per slot (temperature, top_k, top_p) or None (greedy). Card 0 decides what each slot keeps (greedy,
    or speculative sampling: engine/spec.verify_row) and broadcasts it. Returns per slot (new tokens, n_accepted,
    n_proposed), the same on every card."""
    from qv_band.engine.spec import accept, verify_row
    B, T, k = bd.B, bd.T, bd.T - 1
    last = slots["last"]
    sp = sp or [None] * B
    drafts, dls = [[] for _ in range(B)], [None] * B
    for b in range(B):
        if draft_mask[b]:
            d, dls[b] = drafters[b].propose(last[b], k, *(sp[b] or ()))
            d = list(d)[:k]
            drafts[b] = d if len(d) == k else []
    if tp.world > 1:                                                  # card 0's drafts on every card
        buf = torch.full((B, k + 1), -1, dtype=torch.long, device=device)
        for b in range(B):
            buf[b, 0] = len(drafts[b])
            if drafts[b]:
                buf[b, 1:] = torch.tensor(drafts[b], device=device)
        tp.broadcast(buf)
        drafts = [buf[b, 1:1 + int(buf[b, 0])].tolist() for b in range(B)]
    Tr = T if any(drafts) else 1
    toks = [[last[b]] + (drafts[b] if Tr > 1 and drafts[b] else [last[b]] * (Tr - 1)) for b in range(B)]
    tgt = bd.run(toks, Tr)
    res, keep, nxt = [None] * B, [1] * B, [0] * B
    for b in range(B):
        if sp[b] is not None and sp[b][0] > 0:
            n_acc, nxt[b] = verify_row(drafts[b], dls[b] if drafts[b] else None, bd.logits_out[b, :len(drafts[b]) + 1],
                                       *sp[b], getattr(drafters[b], "returns_probs", False))
        else:
            n_acc = accept(drafts[b], tgt[b])
            nxt[b] = tgt[b][n_acc]
        keep[b] = n_acc + 1
    if tp.world > 1:                                                  # card 0's decision on every card
        dec_ = torch.tensor(keep + nxt, dtype=torch.long, device=device)
        tp.broadcast(dec_)
        d_ = dec_.tolist()
        keep, nxt = d_[:B], d_[B:]
    for b in range(B):
        n_acc = keep[b] - 1
        res[b] = (drafts[b][:n_acc] + [nxt[b]], n_acc, len(drafts[b]))
    bd.commit(keep)
    for b in range(B):
        if active[b] and drafters[b] is not None:
            d = drafters[b]
            d.observe_features(d._ctx_end, bd.feats[b, :keep[b]])
            d.pos = d._ctx_end + 1
    return res


def forget(drafter) -> None:
    """After a failed request, on every card: an empty drafter (the cards stopped at different places)."""
    if drafter is not None:
        drafter._reset_state()


class SpecBatchService(BatchService):
    """BatchService where every slot has its own drafter. Rank 0 decides who drafts (engine/spec.SpecPlanner)."""

    def __init__(self, dec, drafters, eos, tp, device):
        super().__init__(dec, eos, tp, device)
        self.drafters, self.plan = drafters, SpecPlanner()
        self.sampling, self.t0 = None, 0.0                    # rank 0: of the step that runs

    size = property(lambda self: 3 * self.dec.B)

    def prefill(self, i, ids):
        return self.dec.prefill_slot(i, ids, self.drafters[i])

    def step(self, msg):
        B = self.dec.B
        mask, active, last = [bool(x) for x in msg[:B]], [bool(x) for x in msg[B:2 * B]], msg[2 * B:]
        return _spec_step(self.dec, self.drafters, {"last": last}, active, mask, self.tp, self.dev, self.sampling)

    def forget(self, slots) -> None:
        for i in slots:
            forget(self.drafters[i])

    def admitted(self, i) -> None:
        self.plan.forget(i)

    def message(self) -> list:
        B = self.dec.B
        active = [s is not None for s in self.slots]
        cand = [b for b in range(B) if active[b] and self.drafters[b] is not None]
        ks = dict(zip(cand, self.plan.plan_k([(b, self.dec.T - 1) for b in cand], whole=True)))   # the graphs: all drafts or none
        self.sampling = [s["job"].sampling if s is not None and s["job"].sampling[0] > 0 else None for s in self.slots]
        qdev.synchronize(self.dev)
        self.t0 = time.perf_counter()
        return [ks.get(b, 0) > 0 for b in range(B)] + active + [s["last"] if s is not None else 0 for s in self.slots]

    def results(self, out) -> dict:
        live = [b for b, s in enumerate(self.slots) if s is not None]
        drafted = any(out[b][2] for b in live)
        self.plan.observe(self.plan.vcost, self.dec.B * (self.dec.T if drafted else 1), time.perf_counter() - self.t0)
        for b in live:
            _, n_acc, n_prop = out[b]
            if n_prop:
                self.plan.feedback(b, n_acc, n_prop)
                st = self.slots[b]["job"].stats
                st.accepted, st.proposed = st.accepted + n_acc, st.proposed + n_prop
        return {b: out[b][0] for b in live}
