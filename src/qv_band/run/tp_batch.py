"""Batched decoding for a TP service: B conversations share every decode step (several users at once).

The single-conversation path (tp_graph.StaticDecoder + DFlash) is the fastest for ONE user; with several users
it runs them one after another. Here B sequence SLOTS are decoded together: one CUDA graph runs one token for every
slot, so each weight is read once for B tokens (decode is bound by reading the weights: B users cost little more
than one). Each slot has its own KV (static, [B, nkv, L, hd]), DeltaNet conv window and recurrent state, and
position. A new request is prefilled into a free slot (chunked HF forward, as prefill_hf) while the others wait,
then joins the shared step. Free slots run a dummy token (their state is overwritten at the next prefill).

Every card runs the same calls in the same order (card 0 broadcasts each prefill and each step's tokens).
v1: greedy, no drafter in batch mode, context per slot = L (no host offload).
"""
from __future__ import annotations

import os
import queue
import time

import torch
import torch.nn.functional as F

from qv_band.parallel import group
from qv_band.engine.static_decode import StaticQKV
from qv_band.backends import device as qdev
from qv_band.common.recover import free_memory
from qv_band.parallel import guard

from qv_band.layers.bind import kernels

PACK_TAU = float(os.environ.get("QV_STATE_TAU", "0") or 0) or None


def layer_state(layers, B, max_len, T, dt, device) -> list:
    """The per-slot state of every layer, shared by the batched decoders: ("gdn", conv, rec[, history, states]) for a
    Gated DeltaNet layer (T > 0: the speculative decoder's window history and the state after each of its T tokens),
    ("attn", StaticQKV) for an attention layer (qvb8 KV, room for T unverified tokens)."""
    out = []
    for layer in layers:
        g = getattr(layer, "linear_attn", None)
        if g is not None:
            n = g.conv_kernel_size
            conv = torch.zeros(B, g.conv_dim, n, dtype=dt, device=device)
            rec = torch.zeros(B, g.num_v_heads, g.head_k_dim, g.head_v_dim, dtype=torch.float32, device=device)
            if T:
                hn = torch.zeros(B, g.conv_dim, n + T, dtype=dt, device=device)            # window history
                hist = torch.zeros(T, B * g.num_v_heads, g.head_k_dim, g.head_v_dim, dtype=torch.float32,
                                   device=device)                                          # state after each token
                out.append(("gdn", conv, rec, hn, hist))
            else:
                out.append(("gdn", conv, rec))
        else:
            a = layer.self_attn
            nkv = a.k_proj.out_features // a.head_dim
            out.append(("attn", StaticQKV(B, nkv, max_len, a.head_dim, dt, device, extra=T)))
    return out


class BatchDecoder:
    def __init__(self, model, tcfg, device, B, max_len):
        from qv_band.run.tp_longctx import family_of
        self.model, self.cfg, self.dev, self.B, self.L = model, tcfg, device, B, max_len
        self.rope = family_of(model, device).apply_rope              # the model's family adapter
        dt = torch.float16
        self.layers = list(model.model.layers)
        self.state = layer_state(self.layers, B, max_len, 0, dt, device)
        H = tcfg.hidden_size
        self.h_in = torch.zeros(B, 1, H, dtype=dt, device=device)
        self.pos = torch.zeros(B, dtype=torch.long, device=device)
        self.tok_out = torch.zeros(B, dtype=torch.long, device=device)
        self.logits_out = None                    # [B, vocab] of the last step (sampling; allocated by the warm-up)
        self.first_logits = {}                    # slot -> the prompt's last logits (sampling the first token)
        self.bidx = torch.arange(B, device=device)
        self.graph = None
        self._k = kernels("TP decode", ["tp.gdn_fused", "tp.gdn_prep", "tp.row_deterministic_norms", "tp.swiglu_mlp", "tp.add_norm"], dt)
        fam = family_of(model, device)
        self._k.row_deterministic_norms(model, *fam.norm_classes())
        self._k.swiglu_mlp(model, fam.mlp_classes())

    # ------------------------------------------------------------------ one token for every slot
    def _gdn(self, m, x, conv, rec):
        B, dk, dv = self.B, m.head_k_dim, m.head_v_dim
        Hv = m.value_dim // dv
        z = m.in_proj_z(x).reshape(B, 1, -1, dv)
        f32 = dict(dtype=torch.float32, device=x.device)
        q, k, v = torch.empty(1, B * Hv, dk, **f32), torch.empty(1, B * Hv, dk, **f32), torch.empty(1, B * Hv, dv, **f32)
        g, beta = torch.empty(1, B * Hv, **f32), torch.empty(1, B * Hv, **f32)
        # conv window + conv + SiLU + split, gate and beta (tp.gdn_prep); the conv state shifted by the token in place
        self._k.gdn_prep(m.in_proj_qkv(x), conv, conv, m.conv1d.weight, m.conv1d.bias, m.in_proj_a(x), m.in_proj_b(x),
                         m.A_log, m.dt_bias, q, k, v, g, beta, m.key_dim, m.num_v_heads // m.num_k_heads, shift=1)
        S = rec.view(B * Hv, dk, dv)
        o = self._k.gdn_fused(q, k, v, g, beta, S, S.view(1, *S.shape), PACK_TAU)     # one step: o + the state in place
        o = m.norm(o.to(x.dtype).reshape(-1, dv), z.reshape(-1, dv)).reshape(B, 1, -1)
        return m.out_proj(o)

    def _attn(self, m, x, kv, cos, sin):
        B, hd = self.B, m.head_dim
        q, gate = torch.chunk(m.q_proj(x).view(B, 1, -1, hd * 2), 2, dim=-1)
        gate = gate.reshape(B, 1, -1)
        q = m.q_norm(q).transpose(1, 2)
        k = m.k_norm(m.k_proj(x).view(B, 1, -1, hd)).transpose(1, 2)
        v = m.v_proj(x).view(B, 1, -1, hd).transpose(1, 2)
        q, k = self.rope(q, k, cos, sin)
        if self._kvp is None:                                               # same positions in every attention layer
            self._kvp = (kv.plan_write(self.pos, 1), (self.pos - kv.nc * kv.block).clamp(min=0).view(B, 1) + 1,
                         kv.plan_len(self.pos + 1))
        idx, vis, plan = self._kvp
        kv.write(k, v, idx=idx)
        o, _ = kv.attn(q, vis, m.scaling)
        kv.set_len(plan=plan)
        return m.o_proj(o.to(x.dtype).transpose(1, 2).reshape(B, 1, -1) * torch.sigmoid(gate))

    def _step(self):
        self._kvp = None
        h = self.h_in
        cos, sin = self.model.model.rotary_emb(h, self.pos.view(1, self.B, 1).expand(3, self.B, 1))
        from qv_band.run.tp_common import layer_step
        gdn = lambda m, x, st: self._gdn(m, x, st[1], st[2])
        attn = lambda m, x, st: self._attn(m, x, st[1], cos, sin)
        for layer, st in zip(self.layers, self.state):
            h = layer_step(layer, st, h, gdn, attn, self._k.add_norm)
        logits = self.model.lm_head(self.model.model.norm(h))
        self.tok_out.copy_(logits[:, -1].argmax(-1))
        if self.logits_out is None:
            self.logits_out = torch.empty(self.B, logits.shape[-1], dtype=torch.float32, device=self.dev)
        self.logits_out.copy_(logits[:, -1])
        self.pos.add_(1).clamp_(max=self.L - 1)                             # free slots must stay in range

    @torch.no_grad()
    def capture(self, warm=2):
        from qv_band.run.tp_common import capture_steps
        graphs, _ = capture_steps(self.dev, lambda T: self._step(), (1,), warm)
        self.graph = graphs.get(1)                 # None: no step graphs on this card, step() runs eagerly
        self.pos.zero_()

    @torch.no_grad()
    def step(self, tokens):
        """tokens: one per slot (any id for a free slot). Returns the next token of every slot."""
        e = self.model.model.embed_tokens(torch.tensor([tokens], device=self.dev).view(self.B, 1))
        self.h_in.copy_(e.to(self.dev, non_blocking=True))
        if self.graph is not None:
            self.graph.replay()
        else:
            self._step()
        return self.tok_out.tolist()

    # ------------------------------------------------------------------ a new conversation into slot b
    @torch.no_grad()
    def prefill_slot(self, b, ids, chunk=None):
        chunk = chunk or self.prefill_chunk                # --prefill-chunk (TPOptions), the same on every rank
        from transformers import DynamicCache
        n = len(ids)
        assert n < self.L - 1, f"prompt of {n} tokens: slot context is {self.L}"
        cache = DynamicCache(config=self.model.config)
        t = torch.tensor([ids], device=self.dev)
        last = None
        for p in range(0, n, chunk):
            out = self.model.model(input_ids=t[:, p:p + chunk], past_key_values=cache, use_cache=True)
            last = out.last_hidden_state[:, -1:]
        lg = self.model.lm_head(last)[0, -1]
        self.first_logits[b] = lg.float()
        tok = int(lg.argmax())
        from qv_band.run.tp_common import load_slot_state
        load_slot_state(self.state, cache, b, n)
        del cache
        self.pos[b] = n
        return tok


class BatchService:
    """Several requests share every step (engine/tp_service). Rank 0 (lead) admits jobs into free slots and decides; the
    other ranks (follow) run the same commands. A prefill that fails ends its own request. A step that fails ends every
    running request. After a failure, each rank starts again from the same state (forget). tp_batch_spec adds drafters."""
    vision = False
    BEAT, PREFILL, STEP = 1, 2, 3

    def __init__(self, dec, eos, tp, device):
        self.dec, self.eos, self.tp, self.dev = dec, eos, tp, device
        self.slots = [None] * dec.B                           # rank 0: {"job", "n": tokens so far, "last": the last one}
        self.hdr = torch.zeros(3, dtype=torch.long, device=device)

    # -- what the decoder adds; the same on every rank, except where it says rank 0
    size = property(lambda self: self.dec.B)                  # how many numbers a step's message has

    def prefill(self, i, ids):
        """-> the first token (greedy)"""
        return self.dec.prefill_slot(i, ids)

    def step(self, msg):
        from qv_band.kv.pages import check_room_tp
        check_room_tp(self.dev, self.tp)                                    # KV pages for this step's seals (every card)
        return self.dec.step(msg)

    def forget(self, slots) -> None:
        pass

    def message(self) -> list:
        """Rank 0: what every rank needs for the next step."""
        return [s["last"] if s is not None else 0 for s in self.slots]

    def admitted(self, i) -> None:
        """Rank 0: slot i has a new request."""

    def results(self, out) -> dict:
        """Rank 0: {slot: its new tokens} of a step."""
        from qv_band.engine.spec import sample_token
        return {i: [sample_token(self.dec.logits_out[i], *s["job"].sampling) if s["job"].sampling[0] > 0 else out[i]]
                for i, s in enumerate(self.slots) if s is not None}

    # -- rank 0
    def _command(self, cmd, a=0, b=0):
        if self.tp.world > 1:
            self.hdr.copy_(torch.tensor([cmd, a, b]))
            self.tp.broadcast(self.hdr)

    def _failed(self, jobs, e):
        for job in jobs:
            job.end(error=e)
        print(f"[tp] {len(jobs)} request(s) failed ({type(e).__name__}: {e}); serving on", flush=True)
        free_memory(e)

    def _give(self, i, toks):
        """New tokens of slot i: up to its end token or its limit. The slot is free after its last one."""
        s = self.slots[i]
        job = s["job"]
        cut = next((j for j, t in enumerate(toks) if t in self.eos), None)
        toks = (toks if cut is None else toks[:cut + 1])[:max(0, job.max_new - s["n"])]
        if toks:
            job.put(toks)
            s["n"] += len(toks)
            s["last"] = toks[-1]
        if (toks and toks[-1] in self.eos) or s["n"] >= job.max_new:
            self._finish(i)

    def _finish(self, i):
        s, self.slots[i] = self.slots[i], None
        s["job"].end()

    def _admit(self, jobs):
        from qv_band.engine.spec import sample_token
        for i in range(len(self.slots)):
            if self.slots[i] is not None:
                continue
            try:
                job = jobs.get(block=not any(self.slots), timeout=group.BEAT_SECONDS)
            except queue.Empty:
                if not any(self.slots):
                    self._command(self.BEAT)
                return
            if job.cancel:                                    # the client left while it waited
                job.end()
                continue
            self._command(self.PREFILL, i, len(job.ids))
            t0 = time.time()
            try:
                with guard.region():
                    self.tp.broadcast(torch.tensor(job.ids, dtype=torch.long, device=self.dev))
                    tok = self.prefill(i, job.ids)
            except Exception as e:                            # noqa: BLE001 -- this request only: its slot stays free
                self.forget([i])
                self._failed([job], e)
                continue
            job.stats.t_prefill, job.stats.n_prefill = time.time() - t0, len(job.ids)
            if job.sampling[0] > 0:                           # rank 0 picks; the next step carries its token
                tok = sample_token(self.dec.first_logits[i], *job.sampling)
            self.admitted(i)
            self.slots[i] = {"job": job, "n": 0, "last": tok}
            self._give(i, [tok])

    def lead(self, jobs) -> None:
        """Rank 0, until the process ends. jobs: a queue of engine/tp_service.Job."""
        while True:
            self._admit(jobs)
            for i, s in enumerate(self.slots):                # the client left: what a free slot computes is ignored
                if s is not None and s["job"].cancel:
                    self._finish(i)
            if not any(self.slots):
                continue
            msg = self.message()
            self._command(self.STEP)
            try:
                with guard.region():
                    self.tp.broadcast(torch.tensor(msg, dtype=torch.long, device=self.dev))
                    out = self.step(msg)
            except Exception as e:                            # noqa: BLE001 -- the step of every running request
                running = [s["job"] for s in self.slots if s is not None]
                self.slots[:] = [None] * len(self.slots)
                self.forget(range(len(self.slots)))
                self._failed(running, e)
                continue
            for i, toks in self.results(out).items():
                self.slots[i]["job"].stats.steps += 1
                self._give(i, toks)

    def follow(self) -> None:
        """Every other rank, until the process ends."""
        while True:
            self.tp.broadcast(self.hdr)
            cmd, a, b = self.hdr.tolist()
            if cmd == self.BEAT:
                continue
            try:
                with guard.region():                          # a request that fails, fails on every card
                    n = b if cmd == self.PREFILL else self.size
                    msg = self.tp.broadcast(torch.empty(n, dtype=torch.long, device=self.dev)).tolist()
                    if cmd == self.PREFILL:
                        self.prefill(a, msg)
                    else:
                        self.step(msg)
            except Exception as e:                            # noqa: BLE001
                self.forget([a] if cmd == self.PREFILL else range(self.dec.B))
                free_memory(e)
