"""Ripple-65B (model_type ricursive) forward for the engine: no HF modeling, no HF generate.

The model: 80 decoder layers, hidden 5120; attention 80 query heads / 8 KV heads of 128, per-head q / k RMS norms, an
output gate sigmoid(g_proj(x)) in fp32; 64 sliding-window layers (window 1024, RoPE) and every fifth layer global (no
position encoding); a value residual (each layer's V input = lerp(scaled embeddings, its normed input, sigmoid(lambda)));
four RMS norms per layer (pre / post around attention and MLP); SwiGLU with clamped gate / up; embeddings x embed_scale.

Weights come straight from the pack (checkpoint tensor names): the linears qvb8 (QVBandLinearV8, certified), the
embedding the pack's own reader, norms and the value-residual lambdas the dense bundle.

RAGGED BATCH. forward() takes several requests at once (rows of different lengths, each with its own state): their
tokens are concatenated through every linear; only attention runs per request.

KV of one request:
  global layers   qvb8 (kv/block_qkv.BlockQKV: per 256-token block and head the certified width 6..16 bits within tau,
                  on pages; a dense tail of the newest tokens). A decode / verify step attends the stored keys (closed
                  blocks read as ids inside the kernel + the tail: backends qvb8_attention) and its own new keys
                  (causal, flash attention), merged by log-sum-exp; a prefill chunk decodes the stored keys once and runs
                  causal flash attention over all. The new keys are appended after: no step sees a later key.
  sliding layers  the last window - 1 keys dense (+ the newest verify tokens until spec_keep), flash attention with
                  the window.

DRAFTER: the DFlash2 (NoPE) checkpoint of the model (decode/dflash_nope_draft), one fork per request, fed with the
hidden states of its target layers for every token the model keeps (engine/spec.py protocol: spec_propose /
spec_verify / spec_keep).
"""
from __future__ import annotations

import json
import os
import types

import torch

from qv_band.backends import device as qdev
from qv_band.kv.block_qkv import BlockQKV
from qv_band.run.pack_weights import Weights

M = "model."


def _lin(mod, x):
    return mod(x).to(x.dtype)


def _rms(x, w, eps):
    """RMSNorm over the last dim: normalised in fp32, back to x's dtype, times the weight (one backend kernel)."""
    return qdev.HW.rmsnorm_scaled(x, w, eps)


def _merge(o1, l1, o2, l2):
    """Two attention parts (out [T, H, D] normalised, lse [T, H]) of disjoint keys -> the attention over both."""
    m = torch.maximum(l1, l2)
    w1, w2 = torch.exp(l1 - m), torch.exp(l2 - m)
    return (o1.float() * w1[..., None] + o2.float() * w2[..., None]) / (w1 + w2)[..., None]


class _Layer:
    def __init__(self, W: Weights, c, i):
        a = f"{M}layers.{i}."
        self.i, self.sliding = i, c["types"][i] == "sliding_attention"
        r, D = c["rank"], c["D"]
        qr = (r * c["Hl"] * D, (r + 1) * c["Hl"] * D)          # this card's query / gate heads (all cards: whole)
        kr = (r * c["Hkl"] * D, (r + 1) * c["Hkl"] * D)        # its KV heads
        ir = (r * c["Il"], (r + 1) * c["Il"])                   # its share of the MLP's hidden width
        part = c["world"] > 1
        lin = lambda n, **k: W.linear(a + n, **(k if part else {}))
        self.q, self.g, self.k, self.v = (lin(f"self_attn.{n}_proj.weight", rows=rr)
                                          for n, rr in (("q", qr), ("g", qr), ("k", kr), ("v", kr)))
        self.o = lin("self_attn.o_proj.weight", cols=qr)
        self.gate, self.up = (lin(f"mlp.{n}_proj.weight", rows=ir) for n in ("gate", "up"))
        self.down = lin("mlp.down_proj.weight", cols=ir)
        d = lambda n: W.dense(a + n)
        self.n_in, self.n_pa = d("input_layernorm.weight"), d("post_attention_layernorm.weight")
        self.n_pf, self.n_ff = d("pre_feedforward_layernorm.weight"), d("post_feedforward_layernorm.weight")
        self.qn, self.kn = d("self_attn.q_norm.weight"), d("self_attn.k_norm.weight")
        lam = W.dense(a + "self_attn.value_res_lambda", torch.float32)
        self.blend = torch.sigmoid(lam.reshape(-1)[0]).to(W.dt)      # lerp(value residual, input, blend)


class RippleModel:
    PREFILL_ROWS = 16              # a step longer than a verify reads the stored keys once, decoded (see _global)
    def __init__(self, pack, device="cuda", dtype=torch.float16, tp=None):
        """tp: this card's parallel/group.TPGroup (Tensor Parallel over processes: heads and the MLP width split, one
        all-reduce after o_proj and one after down_proj; embedding, norms and lm_head whole on every card)."""
        self.pack, self.device, self.dt, self.tp = pack, device, dtype, tp
        raw = json.load(open(os.path.join(pack, "config.json")))
        t = raw.get("text_config", raw)
        self.cfg = c = {"layers": t["num_hidden_layers"], "hidden": t["hidden_size"], "H": t["num_attention_heads"],
                        "Hk": t["num_key_value_heads"], "D": t["head_dim"], "eps": t["rms_norm_eps"],
                        "window": int(t["sliding_window"]), "theta": float(t["rope_theta"]),
                        "clamp": float(t.get("ffn_clamp_threshold") or 0.0), "scale": t.get("embed_scale"),
                        "types": t["layer_types"], "vocab": t["vocab_size"], "I": t["intermediate_size"]}
        world, rank = (tp.world, tp.rank) if tp is not None else (1, 0)
        for n, x in (("H", c["H"]), ("Hk", c["Hk"]), ("I", c["I"])):
            if x % world:
                raise ValueError(f"Ripple: {n} = {x} does not split over {world} cards")
        c.update(world=world, rank=rank, Hl=c["H"] // world, Hkl=c["Hk"] // world, Il=c["I"] // world)
        if not t.get("use_valres") or not t.get("use_gated_attention"):
            raise ValueError("Ripple: this forward is for the value-residual, gated-attention checkpoint")
        self.raw = raw
        with qdev.device_ctx(device):
            W = Weights(pack, device, dtype, later=True)
            self.layers = [_Layer(W, c, i) for i in range(c["layers"])]
            self.head = types.SimpleNamespace(lm_head=W.linear("lm_head.weight"))
            self.norm = W.dense(M + "norm.weight")
            W.load_linears(self.layers + [self.head], tp, {})
            ek = M + "embed_tokens.weight"
            from qv_band.common.formats import get_format
            ep = os.path.join(pack, W.mani[ek]["pack"])
            self.embed = get_format(os.path.splitext(ep)[1][1:]).embedding.from_packfile(ep, out_dtype=dtype, device=device)
        self.lm_head = self.head.lm_head
        D = c["D"]
        self.inv_freq = 1.0 / (c["theta"] ** (torch.arange(0, D, 2, device=device).float() / D))
        self.scale = D ** -0.5
        self.capture: list = []                          # layers whose outputs the drafter reads
        self.drafter = None                              # the prototype drafter (one fork per request)
        self.spec_max_draft = 0
        qdev.empty_cache()

    # --- requests
    def new_state(self):
        st = {"pos": 0}
        for L in self.layers:
            st[L.i] = {"k": None, "v": None} if L.sliding else BlockQKV(self.cfg["Hkl"], self.cfg["D"], self.dt, self.device)
        if self.drafter is not None:
            st["draft"] = self.drafter.fork()
        return st

    def clone_state(self, st):
        out = {"pos": st["pos"]}
        for L in self.layers:
            e = st[L.i]
            out[L.i] = e.clone() if isinstance(e, BlockQKV) else {"k": None if e["k"] is None else e["k"].clone(),
                                                                  "v": None if e["v"] is None else e["v"].clone()}
        if "draft" in st:
            d = self.drafter.fork()
            d.import_state(st["draft"].export_state())
            out["draft"] = d
        return out

    def state_nbytes(self, st):
        n = 0
        for L in self.layers:
            e = st[L.i]
            n += e.nbytes() if isinstance(e, BlockQKV) else sum(t.numel() * t.element_size() for t in e.values()
                                                                if t is not None)
        return n

    def export_state(self, st):
        """-> a plain tree (the shared prefix pool): global layers' closed blocks as wires (kv/pages.py, the certified
        bytes as they are) + their dense tail, sliding layers' window, the drafter's context."""
        kv = {}
        for L in self.layers:
            e = st[L.i]
            if isinstance(e, BlockQKV):
                kv[L.i] = {"wires": e.export_closed(), "tk": e.tk, "tv": e.tv}
            else:
                kv[L.i] = {"k": e["k"], "v": e["v"]}
        return {"pos": st["pos"], "kv": kv, "draft": st["draft"].export_state() if "draft" in st else None}

    def import_state(self, tree, device=None):
        st = self.new_state()
        st["pos"] = int(tree["pos"])
        dev = self.device
        mv = lambda t: None if t is None else t.to(dev).clone()
        for L in self.layers:
            e = tree["kv"][L.i]
            if L.sliding:
                st[L.i] = {"k": mv(e["k"]), "v": mv(e["v"])}
                continue
            from qv_band.kv.pages import wire_to
            st[L.i].import_closed([wire_to(w, dev) for w in e["wires"]])
            if e["tk"] is not None:
                st[L.i].tk, st[L.i].tv = mv(e["tk"]), mv(e["tv"])
        if tree.get("draft") is not None and "draft" in st:
            st["draft"].import_state(tree["draft"])
        return st

    # --- the forward
    def _cos_sin(self, pos):
        """cos / sin [1, T, D] at absolute positions pos [T], rounded to the model's dtype (as the checkpoint's code)."""
        f = pos.float()[:, None] * self.inv_freq[None]
        emb = torch.cat((f, f), -1)
        return emb.cos().to(self.dt)[None], emb.sin().to(self.dt)[None]

    def _rope(self, x, cs):
        """x [T, h, D] -> RoPE (rotate-half, applied in fp32, rounded once to x's dtype)."""
        return qdev.HW.rope_bthd(x[None], *cs)[0]

    def _global(self, q, k, v, kv: BlockQKV):
        """q [T, H, D], the step's own k / v [T, Hk, D] -> attention over the stored keys and its own (causal)."""
        T = q.shape[0]
        if kv.n == 0:
            return qdev.HW.attn_causal(q[None], k[None], v[None], self.scale)[0]
        if kv.nc == 0 or T > self.PREFILL_ROWS:         # a prefill chunk: the stored keys decoded once (the values
            sk, sv = kv.dense()                          # the kernels read), then causal flash attention over all
            K = torch.cat([sk.transpose(0, 1), k], 0)
            V = torch.cat([sv.transpose(0, 1), v], 0)
            return qdev.HW.attn_causal(q[None], K[None], V[None], self.scale)[0]
        from qv_band.layers.bind import kernels
        att = kernels("Ripple global attention", ["kv.qvb8_attention"], q.dtype).qvb8_attention
        view = kv.paged_view()
        view.kt, view.vt, view.ext = kv.tk[None], kv.tv[None], None
        o2, l2 = qdev.HW.attn_causal(q[None], k[None], v[None], self.scale, lse=True)
        o2, l2 = o2[0], l2[0].transpose(0, 1)                                     # [T, H, D], [T, H]
        out = torch.empty(T, q.shape[1], q.shape[2], dtype=q.dtype, device=q.device)
        vis = torch.full((1, T), kv.nt, dtype=torch.long, device=q.device)       # every stored key is earlier
        o1, l1 = att(q.transpose(0, 1)[None], view, vis, self.scale)            # [1, H, T, D], [1, H, T]
        out[:] = _merge(o1[0].transpose(0, 1), l1[0].transpose(0, 1), o2, l2).to(q.dtype)
        return out

    def _sliding(self, q, k, v, e, keep_all):
        W = self.cfg["window"]
        K = k if e["k"] is None else torch.cat([e["k"], k], 0)
        V = v if e["v"] is None else torch.cat([e["v"], v], 0)
        o = qdev.HW.attn_causal(q[None], K[None], V[None], self.scale, window=W - 1)[0]
        if not keep_all and K.shape[0] > W - 1:
            K, V = K[-(W - 1):], V[-(W - 1):]
        e["k"], e["v"] = K.contiguous(), V.contiguous()
        return o

    def _sum(self, y):
        """The cards' partial sums of a row-parallel output (o_proj, down_proj)."""
        return y if self.tp is None or self.tp.world == 1 else self.tp.all_reduce(y)

    @torch.no_grad()
    def forward(self, rows, all_logits=False):
        """rows [(state, token ids)] -> logits of each row's last token (all_logits: of every token), fp32. Every state
        advances by its row; with a drafter, the hidden states of its layers stay in st["taps"] (the caller feeds them)."""
        c = self.cfg
        lens = [len(t) for _, t in rows]
        ids = torch.tensor([x for _, t in rows for x in t], dtype=torch.long, device=self.device)
        N, H, Hk, D = ids.shape[0], c["Hl"], c["Hkl"], c["D"]          # this card's heads
        h = self.embed(ids).to(self.dt)
        if c["scale"] is not None:
            h = h * c["scale"]
        vr = h                                           # the value residual: the scaled embeddings
        pos = torch.cat([torch.arange(st["pos"], st["pos"] + n, device=self.device) for (st, _), n in zip(rows, lens)])
        cs = self._cos_sin(pos)
        segs, a = [], 0
        for (st, _), n in zip(rows, lens):
            segs.append((a, a + n, st))
            a += n
        caps = {}
        spec = any("spec" in st for st, _ in rows)
        for L in self.layers:
            x = _rms(h, L.n_in, c["eps"])
            q = _rms(_lin(L.q, x).view(N, H, D), L.qn, c["eps"])
            k = _rms(_lin(L.k, x).view(N, Hk, D), L.kn, c["eps"])
            v = _lin(L.v, torch.lerp(vr, x, L.blend)).view(N, Hk, D)
            if L.sliding:
                q, k = self._rope(q, cs), self._rope(k, cs)
            o = torch.empty(N, H, D, dtype=self.dt, device=self.device)
            for s, e_, st in segs:
                if L.sliding:
                    o[s:e_] = self._sliding(q[s:e_], k[s:e_], v[s:e_], st[L.i], spec)
                else:
                    kv = st[L.i]
                    o[s:e_] = self._global(q[s:e_], k[s:e_], v[s:e_], kv)
                    kv.append(k[s:e_].transpose(0, 1), v[s:e_].transpose(0, 1))
            og = qdev.HW.gate_sigmoid(o.reshape(N, H * D), _lin(L.g, x))         # o * sigmoid(g) (fp32 sigmoid)
            h = h + _rms(self._sum(_lin(L.o, og)), L.n_pa, c["eps"])
            x = _rms(h, L.n_pf, c["eps"])
            act = qdev.HW.clamped_swiglu(_lin(L.gate, x), _lin(L.up, x), c["clamp"] or None)   # silu(clamped) * clamped
            h = h + _rms(self._sum(_lin(L.down, act)), L.n_ff, c["eps"])
            if L.i in self.capture:
                caps[L.i] = h
        for (st, _), n in zip(rows, lens):
            st["pos"] += n
        if caps:
            taps = torch.cat([caps[i] for i in self.capture], -1)
            for s, e_, st in segs:
                st["taps"] = taps[s:e_]
        hn = _rms(h, self.norm, c["eps"])
        if not all_logits:
            hn = hn[torch.tensor([e_ - 1 for _, e_, _ in segs], device=self.device)]
        return _lin(self.lm_head, hn).float()

    # --- speculative decoding with the model's DFlash2 drafter (engine/spec.py protocol)
    def enable_drafter(self, draft_dir, pack_dir=None, max_k=15):
        from qv_band.decode.dflash_nope_draft import build_nope_drafter
        shim = types.SimpleNamespace(config=types.SimpleNamespace(num_hidden_layers=self.cfg["layers"],
                                                                  hidden_size=self.cfg["hidden"],
                                                                  embed_scale=self.cfg["scale"]),
                                     get_input_embeddings=lambda: self.embed, get_output_embeddings=lambda: self.lm_head)
        d = build_nope_drafter(shim, draft_dir, device=self.device, pack_dir=pack_dir)
        self.drafter = d
        self.capture = list(d.capture_layers)
        self.spec_max_draft = max(0, min(int(max_k), d.block_size - 1))

    def observe(self, st):
        """The kept tokens' taps -> the request's drafter (its context ends at the request's position)."""
        taps = st.pop("taps", None)
        if taps is not None and "draft" in st:
            st["draft"].observe_features(st["pos"] - taps.shape[0], taps)

    @staticmethod
    def drafter_block(draft_dir, max_k):
        """The drafts per step of the DFlash2 checkpoint in draft_dir (its block - 1, at most max_k): the verify width a
        card that only verifies needs, without loading the drafter."""
        cfg = json.load(open(os.path.join(draft_dir, "config.json")))
        return max(0, min(int(max_k), int(cfg.get("block_size", 16)) - 1))

    def enable_verify(self, max_k):
        """A card that only verifies (Tensor Parallel followers): rank 0 drafts."""
        self.spec_max_draft = int(max_k)

    def spec_propose(self, rows):
        out = []
        for st, last, sp in rows:
            d = st["draft"]
            d.pos = st["pos"] + 1                        # last (not yet in the KV) sits at st["pos"]
            toks, probs = d.propose(last, self.spec_max_draft, sp[0], sp[1], sp[2])
            toks = list(toks)[:self.spec_max_draft]
            out.append((toks, [0.7] * len(toks), None if probs is None else probs[:len(toks)]))
        return out

    def spec_verify(self, rows):
        for st, toks in rows:
            st["spec"] = len(toks)
        return self.forward(rows, all_logits=True)

    def spec_keep(self, rows):
        W = self.cfg["window"]
        for st, keep in rows:
            T = st.pop("spec")
            drop = T - keep
            if drop:
                for L in self.layers:
                    e = st[L.i]
                    if isinstance(e, BlockQKV):
                        e.truncate(e.n - drop)
                    else:
                        e["k"], e["v"] = e["k"][:e["k"].shape[0] - drop], e["v"][:e["v"].shape[0] - drop]
                st["pos"] -= drop
            for L in self.layers:
                e = st[L.i]
                if L.sliding and e["k"].shape[0] > W - 1:
                    e["k"], e["v"] = e["k"][-(W - 1):].contiguous(), e["v"][-(W - 1):].contiguous()
            if "taps" in st:
                st["taps"] = st["taps"][:keep]
            self.observe(st)
