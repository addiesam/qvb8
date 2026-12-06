"""The checkpoint's own MTP drafter for Qwen4 (mtp.* tensors): one decoder layer (sparse attention + MoE, gated-residual
streams) that predicts the token after next.

Input of position j: the main model's 4-stream hidden h_j (before its final mixer) and the embedding of token j+1:
    x = fc_embedding(norm_e(embed(t_{j+1})))  added to every stream of  fc_hidden(norm_h(h_j))  (per stream)
then the layer, its own final mixer, the main model's lm_head -> logits of token j+2. Drafting k tokens feeds the
layer's own output streams back as the next h (the MTP was trained with several steps).

Its attention keeps its own K / V for every position (like the main layers): absorb() runs the layer over the pairs
the model has already seen (prompt chunks, accepted tokens) so the cache stays complete; a proposal adds the drafts
speculatively and rolls them back. Untrusted (engine invariant I4): any output leaves the result unchanged.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from qv_band.layers.gated_residual import GatedResidual, grouped_rms
from qv_band.layers.sparse_attention import rms1
from qv_band.run.pack_weights import Weights

POS_SHIFT = 0                      # attention position of pair j: j + POS_SHIFT (fixed by measured acceptance)
P_NGRAM = 0.8                      # the chance the planner assumes for a copied (n-gram) draft the MTP did not rate


class Qwen4MTP:
    def __init__(self, model, steps=3, ngram=False):
        """steps: MTP layer steps per proposal; ngram: n-gram drafts first (n-gram_with_mtp): the request's own earlier
        tokens after the place its last tokens occurred before, up to the block, the MTP filling what they leave."""
        from qv_band.formats.qvb8.backends_experts import QVBandExpertsV8
        from qv_band.models.qwen4.model import Layer
        m = model
        self.m, c = m, dict(m.cfg, tp=None)                # the drafter is whole on its card (card 0 drafts)
        W = Weights(m.pack, m.device, m.dt, later=True)       # (one start check of every linear, then load them)
        self.fc_e, self.fc_h = W.linear("mtp.fc_embedding.weight"), W.linear("mtp.fc_hidden.weight")
        self.ne = 1.0 + W.dense("mtp.pre_fc_norm_embedding.weight", torch.float32)
        self.nh = 1.0 + W.dense("mtp.pre_fc_norm_hidden.weight", torch.float32)
        self.layer = Layer(W, c, 0, m.device, prefix="mtp.layers.0.", kind="full_attention")
        files = {}
        for proj in ("gate_up_proj", "down_proj"):
            blk = f"mtp.layers.0.mlp.experts.{proj}#expert"
            files[proj] = {int(k.rsplit("#expert", 1)[1]): f"{m.pack}/{v['pack']}"
                           for k, v in W.mani.items() if k.startswith(blk)}
        import os
        from qv_band.formats.qvb8 import bundle
        ex_bytes = sum(bundle.size(p) for d in files.values() for p in d.values())
        self.mixer = GatedResidual(W, "mtp.hyper_connection_mixer.", c["hc"], c["hidden"], c["eps"], inject=False)
        L = self.layer
        W.load_linears([self, L.mixer, L.moe, L.attn_hc, L.mlp_hc, self.mixer], None, {"MTP experts": ex_bytes})
        self.layer.moe.experts = QVBandExpertsV8.from_packfiles(files["gate_up_proj"], files["down_proj"],
                                                                num_experts=c["n_experts"], device=m.device)
        self.n_s, self.H, self.eps = c["hc"], c["hidden"], c["eps"]
        self.steps, self.ngram = int(steps), bool(ngram)

    def linears(self):
        from qv_band.formats.qvb8.module import QVBandLinearV8
        out = [self.fc_e, self.fc_h]
        for holder in (self.layer.mixer, self.layer.moe, self.layer.attn_hc, self.layer.mlp_hc, self.mixer):
            out += [v for v in vars(holder).values() if isinstance(v, QVBandLinearV8)]
        return [x for x in out if isinstance(x, QVBandLinearV8)]

    def new_state(self):
        return {"att": self.layer.mixer.new_state(), "n": 0, "h": None, "fed": None}

    # --- one MTP step over pairs (h_j, t_{j+1}) of ONE request at positions p0..
    def _run(self, st, h, toks, p0, record=False, pm=None):
        dt = self.m.dt
        T = h.shape[0]
        e = rms1(self.m.embed(toks).to(dt), self.ne, self.eps)
        hn = grouped_rms(h, self.nh, self.H, self.eps)
        x = (self.fc_e(e).to(dt).unsqueeze(1) + self.fc_h(hn.view(T, self.n_s, self.H)).to(dt)).flatten(-2)
        L = self.layer
        a, inj = L.attn_hc.mix(x)
        y = L.mixer(a, [T], [st["att"]], [p0 + POS_SHIFT], self.m.rope, record=record, pmaps=[pm] if pm else None)
        x = GatedResidual.add(x, y, inj)
        a, inj = L.mlp_hc.mix(x)
        x = GatedResidual.add(x, L.moe(a), inj)
        return x

    def _logits(self, x):
        out, _ = self.mixer.mix(x)
        return self.m.lm_head(out).float()

    @torch.no_grad()
    def absorb(self, st):
        """After a main forward: queue its tokens' streams; run the layer over every pair whose next token is known
        (all but the newest position), so the MTP cache covers the whole context."""
        ms = st["mtp"]
        h, fed = st.pop("h"), st.pop("fed")
        if h is None:
            return
        if ms["h"] is not None:                                            # the queued newest position of last time
            h, fed = torch.cat([ms["h"], h]), torch.cat([ms["fed"], fed])
        if h.shape[0] > 1:
            from qv_band.models.qwen4.model import pos_map
            self._run(ms, h[:-1], fed[1:], ms["n"], pm=pos_map(st))
            ms["n"] += h.shape[0] - 1
        ms["h"], ms["fed"] = h[-1:].clone(), fed[-1:].clone()

    @torch.no_grad()
    def propose(self, st, last, sp, k):
        """Drafts after `last` (the sampled token not yet in the main model): up to k. The MTP drafts its `steps`
        tokens; with n-gram drafts (greedy rows) the copied continuation EXTENDS them up to k, only where it agrees with
        every MTP draft (on new text a 2-3 token coincidence would otherwise replace better MTP guesses: measured -15%).
        Sampled rows: the MTP only (drawn drafts)."""
        ms = st["mtp"]
        temperature, top_k, top_p = sp if sp is not None else (0.0, 0, 1.0)
        sampled = bool(temperature and temperature > 0)
        dev = self.m.device
        ng, ok = None, None
        if self.ngram and not sampled and st.get("toks") is not None:
            from qv_band.decode.ngram_device import ngram_lookup
            hist = st["toks"].view(1, -1)
            t_, o_ = ngram_lookup(hist, torch.tensor([hist.shape[1]], device=dev), torch.tensor([int(last)], device=dev), k)
            ng, ok = t_[0].tolist(), o_[0].tolist()
        h = ms["h"]
        tok = torch.tensor([int(last)], device=dev)
        p = ms["n"]
        drafts, chances, dists = [], [], []
        from qv_band.models.qwen4.model import pos_map
        pm = pos_map(st)
        first = None
        agree = ok is not None
        for j in range(k):
            copied = agree and ok[j]
            if j < self.steps:
                x = self._run(ms, h, tok, p + j, record=True, pm=pm)
                u = ms["att"].pop("undo")
                first = u if first is None else first                     # roll back to here at the end
                logits = self._logits(x)[0]
                if sampled:
                    prob = _filtered(logits, temperature, top_k, top_p)
                    d = int(torch.multinomial(prob, 1))
                    dists.append(prob)
                else:
                    prob = torch.softmax(logits, -1)
                    d = int(logits.argmax())
                    agree = agree and copied and ng[j] == d                 # the copy goes on only while it agrees
                chance = float(prob[d])
                h = x
            elif copied:                                                  # past the MTP steps: the agreeing copy
                d, chance = ng[j], P_NGRAM
            else:
                break
            drafts.append(d)
            chances.append(chance)
            tok = torch.tensor([d], device=dev)
        if first is not None:
            ms["att"]["undo"] = first
            self.layer.mixer.keep(ms["att"], 0)                            # the drafts leave no trace
        return drafts, chances, (dists if dists else None)

    def follow(self, st, keep):
        """After spec_keep: the accepted tokens' streams (the model's st['h'] / st['fed']) join the cache."""
        self.absorb(st)


def _filtered(logits, temperature, top_k, top_p):
    x = logits / temperature
    if top_k and top_k > 0:
        v = torch.topk(x, min(int(top_k), x.shape[-1])).values[-1]
        x = x.masked_fill(x < v, float("-inf"))
    prob = torch.softmax(x, -1)
    if top_p < 1.0:
        sp, si = torch.sort(prob, descending=True)
        cut = sp.cumsum(0) - sp > top_p
        sp = sp.masked_fill(cut, 0)
        prob = torch.zeros_like(prob).scatter_(0, si, sp)
        prob = prob / prob.sum()
    return prob
