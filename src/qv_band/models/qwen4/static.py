"""Qwen4 static decode (engine/static_decode.StaticStepper): every decoding request in a SLOT of fixed buffers, one step
for all slots captured as one CUDA graph; the speculative verify (ragged rows) and the MTP drafter on the same buffers.

ROWS. One forward serves the plain step (one row per slot, j = 0) and the verify (ragged rows: row r = token j[r] of slot
slot[r], positions st_pos[slot] + j). The token-mixing parts work on a per-slot GRID [S, W] (cell (s, j); padding rows
land in the last column, after every real cell of their slot, so causal parts never read them):
  Gated-DeltaNet   conv over [state | grid]; the recurrent scan over the grid from the slot's state, NOT kept
  sparse attention K / V written at their positions (beyond the kept count: harmless until kept); new index blocks
                   pooled from the slot's unfinished-block buffer; each row reads <= budget + ratio - 1 gathered keys
  n-gram           hashes over [ids context | grid], the dilated conv over [rows | grid]
COMMIT (keep[s] tokens per slot, 0 = unchanged): the scan again over the grid with the gate and the write strength of
the cells j >= keep set to 0 (decay 1, no update: the state after exactly keep tokens, bit for bit); conv / n-gram
histories and the unfinished index block shift by keep; positions advance; the MTP layer takes the kept pairs.
The plain step is a verify of one row per slot + a commit of keep = active.
"""
from __future__ import annotations

import math

import os

import torch
import torch.nn.functional as F

from qv_band.backends import device as qdev
from qv_band.layers.gated_residual import GatedResidual, grouped_rms
from qv_band.layers.sparse_attention import rms1


def _shift(buf, keep, n):
    """buf [S, L, ...] -> buf[s, keep[s] : keep[s] + n] for every slot (a gather; new tensor)."""
    S = buf.shape[0]
    idx = keep.view(S, 1) + torch.arange(n, device=buf.device).view(1, n)
    idx = idx.view(S, n, *([1] * (buf.dim() - 2))).expand(S, n, *buf.shape[2:])
    return buf.gather(1, idx)


class Rows:
    """The rows of one static forward: slot [R], j [R], their absolute positions, the grid width W, cell index gi."""

    def __init__(self, slot, j, pos, W, S, active=None):
        self.slot, self.j, self.pos, self.W, self.S = slot, j, pos, W, S
        self.active = active                                  # [R] bool: rows whose result is used (None: all)
        self.advance = None                                   # [S] bool: a plain step (W = 1) keeps its token now
        self.gi = slot * W + j
        self.R = slot.shape[0]

    def grid(self, x, fill=0):
        """rows x [R, ...] -> grid [S, W, ...] (padding / missing cells: fill)."""
        g = x.new_full((self.S * self.W, *x.shape[1:]), fill)
        g.index_copy_(0, self.gi, x)
        return g.view(self.S, self.W, *x.shape[1:])

    def rows(self, g):
        """grid [S, W, ...] -> rows [R, ...]."""
        return g.reshape(self.S * self.W, *g.shape[2:]).index_select(0, self.gi)


# ------------------------------------------------------------------------------------------------- per kind
class GDNStatic:
    def __init__(self, L, S, Wmax, dt, dev):
        m = L.mixer
        self.m = m
        self.conv = torch.zeros(S, m.K - 1, m.conv_dim, dtype=dt, device=dev)
        self.rec = torch.zeros(S, m.Hv, m.Dk, m.Dv, dtype=torch.float32, device=dev)
        self.xin = torch.zeros(S, Wmax, m.conv_dim, dtype=dt, device=dev)       # the last forward's conv inputs
        self.g = torch.zeros(S, Wmax, m.Hv, dtype=torch.float32, device=dev)
        self.beta = torch.zeros(S, Wmax, m.Hv, dtype=dt, device=dev)
        from qv_band.layers.bind import kernels
        self.fk = kernels("Gated DeltaNet step", ["gdn.conv", "gdn.gates", "gdn.out", "gdn.recurrent"], dt)

    def _qkv(self, xin, W):
        """silu(short conv over [conv state | xin]) split into q, k (heads repeated to Hv) and v: one kernel (gdn.conv)."""
        m = self.m
        return self.fk.conv(self.conv, xin, m.conv_w.view(m.conv_dim, m.K), m.kd, m.vd, m.Hk, m.Hv, m.Dk, m.Dv)

    def forward(self, x, rows):
        from qv_band.models.qwen4.model import _lin
        m, W = self.m, rows.W
        qkv, z = m.proj_qkv(x), _lin(m.in_z, x)
        beta, g = self.fk.gates(_lin(m.in_b, x), _lin(m.in_a, x), m.A, m.dt_bias)    # sigmoid(b), A softplus(a + dt)
        xin, gg, bb = rows.grid(qkv), rows.grid(g), rows.grid(beta)
        self.xin[:, :W].copy_(xin)
        self.g[:, :W].copy_(gg)
        self.beta[:, :W].copy_(bb)
        q, k, v = self._qkv(xin, W)
        adv = rows.advance                                                            # plain step: keep it now
        # cells per slot: a slot without rows runs none, so its recurrent state is not read (gdn.recurrent)
        S = self.rec.shape[0]
        if adv is not None:                                                           # W == 1: one token per slot
            n = adv.to(torch.int32)
        else:
            n = torch.zeros(S, dtype=torch.int32, device=x.device).scatter_reduce_(
                0, rows.slot, (rows.j + 1).to(torch.int32), "amax")
        o = self.fk.recurrent(q, k, v, gg, bb, self.rec, n, store_o=True, store_h=adv is not None)
        if adv is not None:
            self.conv.copy_(torch.where(adv.view(-1, 1, 1), torch.cat([self.conv[:, 1:], xin], 1), self.conv))
        o = self.fk.out(rows.rows(o), z, m.norm_w, m.eps, x.dtype)                     # RMSNorm * w * sigmoid(z)
        from qv_band.models.qwen4.model import _reduce
        return _reduce(m.tp, _lin(m.out, o))

    def commit(self, keep, W):
        xin = self.xin[:, :W]
        q, k, v = self._qkv(xin, W)
        # the first keep[s] cells of each slot (the same state as the grid with the later cells' gates at identity);
        # keep 0: the state is not touched
        self.fk.recurrent(q, k, v, self.g[:, :W], self.beta[:, :W], self.rec, keep, store_o=False, store_h=True)
        self.conv.copy_(_shift(torch.cat([self.conv, xin], 1), keep, self.conv.shape[1]))

    def load(self, slot, st):
        self.conv[slot].copy_(st["conv"].t())
        self.rec[slot].copy_(st["rec"])

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.conv, self.rec, self.xin, self.g, self.beta))


class QSAStatic:
    def __init__(self, qsa, S, cap, Wmax, dt, dev):
        self.a = qsa
        ix = qsa.ix
        self.cap = cap
        if qsa.kv_kind == "qvb8":                                    # 8-bit ids per block + a dense tail
            from qv_band.engine.static_decode import StaticQKV
            self.q8 = StaticQKV(S, qsa.Hk, cap, qsa.D, dt, dev, extra=Wmax + 1)
            self.k = self.v = None
            from qv_band.layers.bind import kernels
            self._gather = kernels("qvb8 KV gather", ["kv.qvb8_gather"], dt).qvb8_gather
        else:
            self.q8 = None
            self.k = torch.zeros(S, qsa.Hk, cap, qsa.D, dtype=dt, device=dev)
            self.v = torch.zeros_like(self.k)
        self.nbcap = cap // ix.ratio + 2
        from qv_band.layers.bind import kernels
        self.fk = kernels("sparse attention step", ["attn.rms_rope", "attn.masked_softmax", "attn.gate_mul",
                                                    "attn.index_scores", "attn.select_idx"], dt)
        self.rms_rope = self.fk.rms_rope
        if os.environ.get("QV_KV_HOST") == "1" and torch.device(dev).type == "cuda":      # --kv-host: the indexer's keys too
            from qv_band.common.host_alias import host_tensor
            self.blocks = host_tensor((S, self.nbcap, ix.Di), dt, dev)
        else:
            self.blocks = torch.zeros(S, self.nbcap, ix.Di, dtype=dt, device=dev)
        self.G = (ix.ratio - 1 + Wmax) // ix.ratio + 1                              # blocks a forward can complete
        self.raw = torch.zeros(S, self.G * ix.ratio, ix.Di, dtype=dt, device=dev)   # the unfinished block + new rows

    def forward(self, x, rows, pos0, rope, delta):
        """pos0 [S]: the slots' kept token counts (keys / blocks before them are valid); delta [S]: rotary position =
        token index + delta (the offset after a prompt's images; 0 for text)."""
        from qv_band.models.qwen4.model import _lin
        a, ix = self.a, self.a.ix
        R, r = x.shape[0], ix.ratio
        qg = _lin(a.q, x).view(R, a.H, 2 * a.D)
        q = qg[..., : a.D]                                                            # (the gate: qg[..., D:], read by gate_mul)
        v = _lin(a.v, x).view(R, a.Hk, a.D)
        iqk = _lin(a.ix_proj, x)
        iraw = iqk[:, ix.Hi * ix.Di:]
        p = rows.pos
        cos, sin = rope(p + delta.index_select(0, rows.slot))
        rr = self.rms_rope                                                            # rope_partial(rms1(.)): one kernel
        q = rr(q, a.qn, a.eps, cos, sin)
        k = rr(_lin(a.k, x).view(R, a.Hk, a.D), a.kn, a.eps, cos, sin)
        iq = rr(iqk[:, : ix.Hi * ix.Di].view(R, ix.Hi, ix.Di), ix.q_w1, a.eps, cos, sin)
        sl = rows.slot
        if self.q8 is not None:
            self.q8.write_rows(k, v, sl, rows.j)                                     # at its count + j: = p
        else:
            pc = p.clamp(max=self.cap - 1)
            self.k[sl, :, pc] = k
            self.v[sl, :, pc] = v
        # the unfinished block + this forward's raw index keys, then every block they can complete
        nraw = pos0 % r
        self.raw[sl, (nraw[sl] + rows.j).clamp(max=self.raw.shape[1] - 1)] = iraw
        S = self.raw.shape[0]
        grp = self.raw.view(S, self.G, r, ix.Di)
        bpos = (pos0 // r).view(S, 1) + torch.arange(self.G, device=x.device).view(1, -1)   # block index
        bc, bs = rope((bpos * r + delta.view(S, 1)).reshape(-1))
        keys = self.rms_rope(grp.float().mean(2).to(x.dtype).reshape(S * self.G, ix.Di), ix.k_w1, a.eps,
                             bc, bs).view(S, self.G, ix.Di)
        bi = bpos.clamp(max=self.nbcap - 1)
        self.blocks.scatter_(1, bi.unsqueeze(-1).expand(S, self.G, ix.Di), keys)
        # selection: top blocks among the complete ones (all of them while there are <= top) + the unfinished block
        nbq = (p + 1) // r
        # scores of every block (one kernel, no [R, NB, Di] copy), the top ones, their tokens + the unfinished block's
        sc = self.fk.index_scores(iq, self.blocks, sl, nbq)
        val, sel = sc.topk(min(ix.top, self.nbcap), dim=-1)
        idx = self.fk.select_idx(val, sel, nbq, p, r)                                 # [R, span], -1: no token
        valid = idx >= 0
        if self.q8 is not None:
            q8 = self.q8
            Ks = self._gather(q8.pool.pool, q8.kpg, q8.kmin, q8.kstep, q8.kbw, q8.kt, q8.lc, sl, idx, q8.block)   # [R, span, Hk, D]
            Vs = self._gather(q8.pool.pool, q8.vpg, q8.vmin, q8.vstep, q8.vbw, q8.vt, q8.lc, sl, idx, q8.block)
        else:
            ic = idx.clamp(min=0, max=self.cap - 1)
            Ks = self.k[sl.view(-1, 1), :, ic]                                        # [R, span, Hk, D]
            Vs = self.v[sl.view(-1, 1), :, ic]
        g = a.H // a.Hk
        qq = q.view(R, a.Hk, g, a.D)
        pr = self.fk.masked_softmax(torch.einsum("rkgd,rskd->rkgs", qq, Ks), valid, a.scale, q.dtype)
        o = torch.einsum("rkgs,rskd->rkgd", pr, Vs).reshape(R, -1)
        from qv_band.models.qwen4.model import _reduce
        return _reduce(a.tp, _lin(a.o, self.fk.gate_mul(o, qg)))                      # o * sigmoid(gate)

    def commit(self, keep, pos0):
        if self.q8 is not None:
            self.q8.commit(keep)
        r = self.a.ix.ratio
        n = pos0 % r + keep
        self.raw[:, :r].copy_(_shift(self.raw, n // r * r, r))

    def load(self, slot, st, pos):
        kv, ix = st["kv"], st["ix"]
        if self.q8 is not None:                                        # closed blocks as they are, the tail encoded
            q8, B = self.q8, self.q8.block
            q8.clear(slot)
            if kv.nc:                                                   # the wire format: the certified bytes as they are
                q8.import_closed(slot, kv.export_closed())
            if kv.nt:
                q8._put(slot, kv.tk, kv.tv, kv.nc)
            else:
                q8.nc[slot], q8.nt[slot] = kv.nc, 0
        elif kv.n:
            self.k[slot, :, : kv.n].copy_(kv.k[:, : kv.n])
            self.v[slot, :, : kv.n].copy_(kv.v[:, : kv.n])
        if ix.blocks is not None and ix.blocks.shape[0]:
            self.blocks[slot, : ix.blocks.shape[0]].copy_(ix.blocks)
        if ix.raw is not None and ix.raw.shape[0]:
            self.raw[slot, : ix.raw.shape[0]].copy_(ix.raw)

    def nbytes(self):
        n = sum(t.numel() * t.element_size() for t in (self.blocks, self.raw))
        return n + (self.q8.nbytes() if self.q8 is not None else 2 * self.k.numel() * self.k.element_size())

    @staticmethod
    def bytes_for(qsa, S, cap, Wmax, es, dt=None):
        ix = qsa.ix
        G = (ix.ratio - 1 + Wmax) // ix.ratio + 1
        host = os.environ.get("QV_KV_HOST") == "1"
        n = S * es * (0 if host else (cap // ix.ratio + 2) * ix.Di) + S * es * G * ix.ratio * ix.Di
        if qsa.kv_kind == "qvb8":
            from qv_band.engine.static_decode import StaticQKV
            return n + StaticQKV.bytes_for(S, qsa.Hk, cap, qsa.D, dt, extra=Wmax + 1)
        return n + S * es * 2 * qsa.Hk * cap * qsa.D


class PLEStatic:
    def __init__(self, P, S, Wmax, dt, dev):
        self.P = P
        C = P.n_s * P.H
        self.ctx = torch.full((S, P.ctx_len), P.hash.eos, dtype=torch.long, device=dev)
        self.conv = torch.zeros(S, P.state_len, C, dtype=dt, device=dev)
        self.tok = torch.zeros(S, Wmax, dtype=torch.long, device=dev)
        self.gvn = torch.zeros(S, Wmax, C, dtype=dt, device=dev)

    def ids(self, toks, rows):
        """The table rows the rows read: [R, heads] (on the card; the request contexts are not changed)."""
        tg = rows.grid(toks, self.P.hash.eos)
        return rows.rows(self.P.hash.ids(torch.cat([self.ctx, tg], 1)))

    def forward(self, h, toks, rows, staged=None):
        """staged [>= R, heads, Dh]: the rows already fetched (a table in host RAM, StaticMixin._host_run)."""
        P, W = self.P, rows.W
        n, H = P.n_s, P.H
        tg = rows.grid(toks, P.hash.eos)                                              # [S, W]
        self.tok[:, :W].copy_(tg)
        if staged is not None:
            e = staged[: rows.R].flatten(-2).to(P.dt)
        else:
            hid = rows.rows(P.hash.ids(torch.cat([self.ctx, tg], 1)))                # [R, heads]
            e = P.table(hid).to(h.device).flatten(-2).to(P.dt)
        key = grouped_rms(P.key_proj(e).to(P.dt), P.nk, H, P.eps).unflatten(-1, (n, H))
        val = P.value_proj(e).to(P.dt)
        qn = grouped_rms(h, P.nq, H, P.eps).unflatten(-1, (n, H))
        gate = (key * qn).sum(-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
        gvn = grouped_rms(gv, P.nc, H, P.eps)
        gg = rows.grid(gvn)
        self.gvn[:, :W].copy_(gg)
        x = torch.cat([self.conv, gg], 1)                                             # [S, state + W, C]
        w = P.conv_w.view(-1, P.K).float()                                            # [C, K]
        y = sum(x[:, k * P.dil: k * P.dil + W].float() * w[:, k] for k in range(P.K))
        return gv + rows.rows(F.silu(y.to(P.dt)))

    def commit(self, keep, W):
        self.ctx.copy_(_shift(torch.cat([self.ctx, self.tok[:, :W]], 1), keep, self.ctx.shape[1]))
        self.conv.copy_(_shift(torch.cat([self.conv, self.gvn[:, :W]], 1), keep, self.conv.shape[1]))

    def load(self, slot, st):
        self.ctx[slot].copy_(st.ctx)
        self.conv[slot].copy_(st.conv)


# ------------------------------------------------------------------------------------------------- the model's side
class StaticMixin:
    """Methods of Qwen4Model for engine/static_decode.StaticStepper (the Target forwards them)."""

    def _one_card(self):
        if getattr(self, "stages", None) and (getattr(self, "pl", None) is not None
                                              or any(P.table.on_host for P in self.ple.values())):
            raise RuntimeError("layers on another machine together with a layer split or a host n-gram table here: "
                               "decode runs eagerly")
        if getattr(self, "pl", None) is not None and any(P.table.on_host for P in self.ple.values()):
            raise RuntimeError("layer split over cards with the n-gram table off the card: not supported together")

    def _static_bytes_by_card(self, slots, max_len):
        """{card: bytes} that static_init(slots, max_len) allocates there (a layer split puts each layer's slot
        buffers on its own card; the control tensors, logits and the MTP's on the main card)."""
        es = torch.empty(0, dtype=self.dt).element_size()
        TV = self.spec_width
        Wmax = max(1, TV + 1)
        cap = int(max_len) + Wmax + 4
        c = self.cfg
        by = {}
        add = lambda d, b: by.__setitem__(str(d), by.get(str(d), 0) + int(b))
        for L in self.layers:
            if L.kind == "linear_attention":
                m = L.mixer
                add(L.dev, slots * (4 * m.Hv * m.Dk * m.Dv + es * (m.K - 1 + Wmax) * m.conv_dim + Wmax * m.Hv * (4 + es)))
            else:
                add(L.dev, QSAStatic.bytes_for(L.mixer, slots, cap, Wmax, es, self.dt))
        for li, P in self.ple.items():
            add(self.L[li].dev, slots * es * (P.state_len + Wmax) * P.n_s * P.H)
        if getattr(self, "pl", None) is not None:              # the streams' input / output buffers of every card
            for d in {str(L.dev) for L in self.layers}:
                add(d, 2 * max(slots, slots * max(TV, 1)) * es * c["hc"] * c["hidden"])
        n = 4 * slots * c["vocab"] + 4 * slots * max(1, TV) * c["vocab"]
        if self.mtp is not None:
            n += QSAStatic.bytes_for(self.mtp.layer.mixer, slots, cap, Wmax, es, self.dt)
            n += slots * es * (Wmax + 1) * c["hc"] * c["hidden"] + 4 * slots * self.spec_max_draft * c["vocab"]
        add(self.device, n)
        return {d: int(b * 1.05) for d, b in by.items()}

    def static_bytes(self, slots, max_len):
        """Bytes on the main card (what the engine's stepper compares with that card's free memory); the other cards
        of a layer split are checked in static_init."""
        self._one_card()
        return self._static_bytes_by_card(slots, max_len)[str(self.device)]

    def static_init(self, slots, max_len):
        self._one_card()
        if getattr(self, "pl", None) is not None:              # every other card of the split: room for its buffers?
            reserve = float(__import__("os").environ.get("QV_STATIC_RESERVE_GB", "2")) * 2**30
            for d, b in self._static_bytes_by_card(slots, max_len).items():
                if d != str(self.device) and b + reserve > qdev.memory(torch.device(d))[0]:
                    raise torch.OutOfMemoryError(f"static decode: {slots} slots x {max_len} tokens need "
                                                 f"{b / 2**30:.2f} GiB on {d}")      # (the stepper tries smaller)
        c, dev, dt = self.cfg, self.device, self.dt
        TV = self.spec_width
        self.Wmax = Wmax = max(1, TV + 1)
        cap = int(max_len) + Wmax + 4
        self.sx = {}
        for L in self.layers:                                  # each layer's slot buffers on its card (layer split)
            ld = getattr(L, "dev", dev)
            self.sx[L.i] = (GDNStatic(L, slots, Wmax, dt, ld) if L.kind == "linear_attention"
                            else QSAStatic(L.mixer, slots, cap, Wmax, dt, ld))
        self.sple = {li: PLEStatic(P, slots, Wmax, dt, getattr(self.L[li], "dev", dev)) for li, P in self.ple.items()}
        self.st_tok = torch.zeros(slots, dtype=torch.long, device=dev)
        self.st_active = torch.zeros(slots, dtype=torch.bool, device=dev)
        self.st_cslot = torch.zeros(slots, dtype=torch.long, device=dev)      # the slots a commit keeps tokens of
        self.st_pos = torch.zeros(slots, dtype=torch.long, device=dev)
        self.st_delta = torch.zeros(slots, dtype=torch.long, device=dev)        # rotary offset after images
        self.st_logits = torch.zeros(slots, c["vocab"], dtype=torch.float32, device=dev)
        self.st_h = torch.zeros(slots, Wmax, c["hc"] * c["hidden"], dtype=dt, device=dev)   # each cell's streams
        # the layers a drafter plug-in reads (set_capture): each cell's rows of them, on the layer's card
        self.st_hpos = [0] * slots
        self.st_cap = {i: torch.zeros(slots, Wmax, c["hc"] * c["hidden"], dtype=dt, device=getattr(self.L.get(i), "dev", dev))
                       for i in getattr(self, "capture", []) if i in self.L or i == c["layers"]}
        self._plain = (torch.arange(slots, device=dev), torch.zeros(slots, dtype=torch.long, device=dev))
        if TV:
            Rm = slots * TV
            self.st_vtok = torch.zeros(Rm, dtype=torch.long, device=dev)
            self.st_vslot = torch.zeros(Rm, dtype=torch.long, device=dev)
            self.st_vj = torch.zeros(Rm, dtype=torch.long, device=dev)
            self.st_vrow = torch.zeros(Rm, dtype=torch.bool, device=dev)
            self.st_vstart = torch.zeros(slots, dtype=torch.long, device=dev)
            self.st_acc = torch.zeros(slots, dtype=torch.long, device=dev)
            self.st_vlogits = torch.zeros(Rm, c["vocab"], dtype=torch.float32, device=dev)
        if self.mtp is not None:
            k = self.spec_max_draft
            self.smtp = QSAStatic(self.mtp.layer.mixer, slots, cap, Wmax, dt, dev)
            self.st_mpos = torch.zeros(slots, dtype=torch.long, device=dev)
            self.st_mh = torch.zeros(slots, c["hc"] * c["hidden"], dtype=dt, device=dev)   # newest position's streams
            self.st_mtok = torch.zeros(slots, Wmax, dtype=torch.long, device=dev)
            self.st_pslot = torch.zeros(slots, dtype=torch.long, device=dev)
            self.st_panchor = torch.zeros(slots, dtype=torch.long, device=dev)
            self.st_draft = torch.zeros(slots, k, dtype=torch.long, device=dev)
            self.st_dprob = torch.zeros(slots, k, dtype=torch.float32, device=dev)
            self.st_ddist = torch.zeros(slots, k, c["vocab"], dtype=torch.float32, device=dev)
            # n-gram drafts (n-gram_with_mtp): every slot's tokens so far, looked up on the card inside the graph
            self.st_hist = (torch.zeros(slots, cap, dtype=torch.long, device=dev) if self.mtp.ngram else None)
        self.static_capacity = int(max_len)
        self._lastW = 2
        # n-gram table in host RAM (QV_NGRAM_DEVICE=cpu): its rows are fetched by the CPU while the card runs layer 0
        self._hostng = any(P.table.on_host for P in self.ple.values())     # (tensor parallel too: the table sums its cards' shards)
        self.ng_stage = None
        if self._hostng:
            P = next(iter(self.ple.values()))
            Rmax = max(slots, slots * TV)
            heads, Dh = P.hash.sizes.numel(), P.table.dim
            self._ple_first = min(self.ple)
            self.ng_stage = torch.zeros(Rmax, heads, Dh, dtype=dt, device=dev)
            self.ng_pin = torch.zeros(Rmax, heads, Dh, dtype=dt).pin_memory()
            self.ng_ids = torch.zeros(Rmax, heads, dtype=torch.long).pin_memory()
            self.h_mid = torch.zeros(Rmax, c["hc"] * c["hidden"], dtype=dt, device=dev)
            self._g, self._gpool = {}, {}
        if getattr(self, "stages", None):                      # the first layers on other machines: each step calls
            Rmax = max(slots, slots * TV)                       # them (outside any graph), then one graph of the
            self._part_first = min(L.i for L in self.layers)    # local layers from their output (h_mid)
            self.h_mid = torch.zeros(Rmax, c["hc"] * c["hidden"], dtype=dt, device=dev)
            self._g, self._gpool = {}, {}
            self._ssid = [None] * slots                         # each slot's request on the stages (StageRef)
            self._spos = [0] * slots                            # its position (what the stages have read)
            self._sver = None                                   # the last verify's slots, not yet committed
        elif self._hostng:
            self._part_first = self._ple_first
        if getattr(self, "pl", None) is not None:
            self._pipe_init(slots, TV)
        by = self._static_bytes_by_card(slots, max_len)
        print(f"[qwen4] static decode: {slots} slots x {max_len} tokens, verify width {TV}, slot buffers "
              + ", ".join(f"{b / 2**30:.2f} GiB on {d}" for d, b in by.items()), flush=True)

    def static_free(self):
        for n in ("sx", "sple", "smtp", "ng_stage", "ng_pin", "ng_ids", "h_mid", "_g", "_mir", "_segs", "_hbuf", "st_tok", "st_active", "st_pos", "st_delta", "st_logits", "st_h", "st_vtok", "st_vslot",
                  "st_vj", "st_vrow", "st_vstart", "st_acc", "st_vlogits", "st_mpos", "st_mh", "st_mtok", "st_pslot",
                  "st_panchor", "st_draft", "st_dprob", "st_ddist", "st_hist", "_plain", "_ssid", "_spos", "_sver", "st_cap", "st_hpos"):
            self.__dict__.pop(n, None)

    def static_release(self, slot):
        """A finished slot: its request's state on the stages is dropped (the refs go)."""
        if getattr(self, "_ssid", None) is not None:
            self._ssid[slot] = None

    def static_load(self, slot, st):
        pos = st["pos"]
        self.st_hpos[slot] = int(pos)                        # the slot's position on the host (static_captured)
        if getattr(self, "_ssid", None) is not None:
            self._ssid[slot], self._spos[slot] = list(st["_stage"]), int(pos)   # (the refs: they keep it there)
        for L in self.layers:
            if L.kind == "linear_attention":
                self.sx[L.i].load(slot, st[L.i])
            else:
                self.sx[L.i].load(slot, st[L.i], pos)
        for li, P in self.sple.items():
            P.load(slot, st[("ple", li)])
        self.st_pos[slot] = pos
        self.st_delta[slot] = int(st.get("delta", 0))
        if self.mtp is not None:
            ms = st["mtp"]
            self.smtp.load(slot, ms["att"], ms["n"])
            if getattr(self, "st_hist", None) is not None and st.get("toks") is not None:
                t = st["toks"][-self.st_hist.shape[1]:]
                self.st_hist[slot, : t.shape[0]].copy_(t)
            self.st_mpos[slot] = ms["n"]
            if ms["h"] is not None:
                self.st_mh[slot].copy_(ms["h"][0])

    # --- the row forward
    def _rows_forward(self, toks, rows, logits_out, part=None):
        """part None: the whole forward. A table in host RAM runs it in two parts around the n-gram layer: "A" the
        embedding and the layers before it (h -> self.h_mid), "B" the rest (the rows fetched in self.ng_stage)."""
        pos0 = self.st_pos
        first = self._part_first if part is not None else 0
        if part == "B":
            h = self.h_mid[: rows.R]
            layers = [L for L in self.layers if L.i >= first]
        else:
            h = self.embed(toks).to(self.dt).repeat(1, self.cfg["hc"])
            layers = [L for L in self.layers if L.i < first] if part == "A" else self.layers
        for L in layers:
            if L.i in self.sple:
                h = h + self.sple[L.i].forward(h, toks, rows, self.ng_stage if part == "B" else None)
            x, inj = L.attn_hc.mix(h)
            sx = self.sx[L.i]
            y = sx.forward(x, rows) if L.kind == "linear_attention" else sx.forward(x, rows, pos0, self.rope, self.st_delta)
            h = GatedResidual.add(h, y, inj)
            x, inj = L.mlp_hc.mix(h)
            h = GatedResidual.add(h, L.moe(x, rows.active), inj)
            if L.i in self.st_cap:
                self.st_cap[L.i][:, : rows.W].copy_(rows.grid(h))
        if part == "A":
            self.h_mid[: rows.R].copy_(h)
            return
        self.st_h[:, : rows.W].copy_(rows.grid(h))
        if self.mtp is not None:
            self.st_mtok[:, : rows.W].copy_(rows.grid(toks))
        out, _ = self.mixer.mix(h)
        if self.cfg["layers"] in self.st_cap:                # the final norm's output (a drafter reads it)
            self.st_cap[self.cfg["layers"]][:, : rows.W].copy_(rows.grid(out.repeat(1, self.cfg["hc"])))
        logits_out.copy_(self.lm_head(out).float())

    def _commit(self, keep, W, gdn=True, absorb=None):
        for L in self.layers:
            sx = self.sx[L.i]
            if L.kind == "linear_attention":
                if gdn:                                       # (a plain step kept its state in the forward)
                    sx.commit(keep, W)
            else:
                sx.commit(keep, self.st_pos)
        for P in self.sple.values():
            P.commit(keep, W)
        if self.mtp is not None:
            self._mtp_absorb(keep, W, absorb)
        self._hist_commit(keep, W)
        self.st_pos.add_(keep)

    def _hist_commit(self, keep, W):
        """The kept tokens into the slots' token history (n-gram drafts), at their positions."""
        hist = getattr(self, "st_hist", None)
        if hist is None:
            return
        S, C = hist.shape
        idx = (self.st_pos.view(S, 1) + torch.arange(W, device=hist.device).view(1, W)).clamp(max=C - 1)
        keepm = torch.arange(W, device=hist.device).view(1, W) < keep.view(S, 1)
        hist.scatter_(1, idx, torch.where(keepm, self.st_mtok[:, :W], hist.gather(1, idx)))

    # --- a table in host RAM: the model's own graphs around the CPU fetch (the engine calls these eagerly)
    def _graph(self, key, fn, dev=None):
        """fn captured once on `dev` (default: the model's card), warm-up and capture with no slot active and nothing
        to keep (they change no state); then replayed."""
        if key not in self._g:
            from qv_band.run.tp_common import capture_graph
            dev = torch.device(dev or self.device)
            act = [self.st_active, getattr(self, "st_acc", None)]
            for m in getattr(self, "_mir", {}).values():
                act += [m["active"], m.get("acc")]
            saved = [(t, t.clone()) for t in act if t is not None]
            for t, _ in saved:
                t.zero_()
            if str(dev) not in self._gpool:
                self._gpool[str(dev)] = qdev.pool_handle()
            with qdev.device_ctx(dev):
                self._g[key] = capture_graph(dev, fn, self._gpool[str(dev)])
            for t, v in saved:
                t.copy_(v)
        self._g[key].replay()

    def _host_run(self, key, toks, rows_fn, part_a, part_b):
        """ids of the n-gram rows (card, small) -> host; graph A (layers before the n-gram layer) runs while the CPU
        decodes those rows into pinned memory; copy to the card; graph B (the rest)."""
        P = self.sple[self._ple_first]
        rows = rows_fn()
        ids = P.ids(toks, rows)
        R = ids.shape[0]
        self.ng_ids[:R].copy_(ids, non_blocking=True)
        ev = qdev.Event()
        ev.record()
        self._graph((key, "A", R), part_a)
        ev.synchronize()                                       # only the ids copy: graph A keeps running
        if self.tp is not None:                                # each card reads its shards; the sum runs on the cards
            e = P.P.table(self.ng_ids[:R].to(self.device))
            self.ng_stage[:R].copy_(e)
        else:
            e = P.P.table(self.ng_ids[:R])
            self.ng_pin[:R].copy_(e)
            self.ng_stage[:R].copy_(self.ng_pin[:R], non_blocking=True)
        self._graph((key, "B", R), part_b)

    # --- the first layers on other machines (stages): their call, then the local graph
    def _stage_undo(self):
        """A verify that was not committed (the stepper measures verify costs): the stages drop its rows."""
        if self._sver:
            for sl in self._sver:
                for c, ref in zip(self.stages, self._ssid[sl]):
                    c.call("keep", {"sid": ref.sid, "keep": 0})
        self._sver = None

    def _stage_call(self, toks, slot_rows, record):
        """slot_rows [(slot, row indices)] in row order: the stages' output streams of those rows -> h_mid."""
        self._stage_undo()
        self.h_mid.zero_()
        live = [(sl, ix) for sl, ix in slot_rows if ix and self._ssid[sl] is not None]   # (warm-up: no request)
        if not live:
            return
        idx = [i for _, ix in live for i in ix]
        ids = toks.index_select(0, torch.tensor(idx, device=toks.device))
        h = self.embed(ids).to(self.dt).repeat(1, self.cfg["hc"])
        for k, c in enumerate(self.stages):
            metas = [{"sid": self._ssid[sl][k].sid, "pos": self._spos[sl], "T": len(ix), "record": record,
                      "delta": int(self.st_delta[sl])} for sl, ix in live]
            h = c.forward(metas, h, ids, {}, device=self.device).to(self.dt)
        self.h_mid.index_copy_(0, torch.tensor(idx, device=self.device), h)
        if record:
            self._sver = [sl for sl, _ in live]

    def _stage_step(self):
        S = self.st_tok.shape[0]
        act = self.st_active.cpu().tolist()
        self._stage_call(self.st_tok, [(sl, [sl] if act[sl] else []) for sl in range(S)], False)
        for sl in range(S):
            self._spos[sl] += int(act[sl])

        def b():
            slot, j = self._plain
            r = Rows(slot, j, self.st_pos + j, 1, S, self.st_active)
            r.advance = self.st_active
            self._rows_forward(self.st_tok, r, self.st_logits, part="B")
            self._commit(self.st_active.long(), 1, gdn=False)
        self._graph(("step", "B", S), b)

    def _stage_verify(self, R):
        S, W = self.st_pos.shape[0], self.Wmax
        slot, row, act = self.st_vslot[:R].cpu().tolist(), self.st_vrow[:R].cpu().tolist(), self.st_active.cpu().tolist()
        by = {}
        for i, (sl, ok) in enumerate(zip(slot, row)):
            if ok and act[sl]:
                by.setdefault(sl, []).append(i)
        self._stage_call(self.st_vtok[:R], sorted(by.items(), key=lambda kv: kv[1][0]), True)

        def b():
            sl_, j = self.st_vslot[:R], self.st_vj[:R]
            r = Rows(sl_, j, self.st_pos[sl_] + j, W, S, self.st_vrow[:R] & self.st_active[sl_])
            self._rows_forward(self.st_vtok[:R], r, self.st_vlogits[:R], part="B")
        self._graph(("verify", "B", R), b)
        self._lastW = W

    def _stage_commit(self):
        self._graph(("commit",), self._static_commit)
        acc = (self.st_acc * self.st_active.long()).cpu().tolist()
        for sl in self._sver or []:
            for c, ref in zip(self.stages, self._ssid[sl]):
                c.call("keep", {"sid": ref.sid, "keep": int(acc[sl])})
            self._spos[sl] += int(acc[sl])
        self._sver = None

    def static_step(self):
        if getattr(self, "stages", None):
            return self._stage_step()
        if getattr(self, "pl", None) is not None:
            return self._pipe_run("step", self.st_tok.shape[0])
        if getattr(self, "_hostng", False):
            S = self.st_tok.shape[0]

            def rows_fn():
                slot, j = self._plain
                r = Rows(slot, j, self.st_pos + j, 1, S, self.st_active)
                r.advance = self.st_active
                return r

            def a():
                self._rows_forward(self.st_tok, rows_fn(), self.st_logits, part="A")

            def b():
                r = rows_fn()
                self._rows_forward(self.st_tok, r, self.st_logits, part="B")
                self._commit(self.st_active.long(), 1, gdn=False)
            return self._host_run("step", self.st_tok, rows_fn, a, b)
        return self._static_step()

    def static_verify(self, R):
        if getattr(self, "stages", None):
            return self._stage_verify(R)
        if getattr(self, "pl", None) is not None:
            return self._pipe_run("verify", R)
        if getattr(self, "_hostng", False):
            S, W = self.st_pos.shape[0], self.Wmax

            def rows_fn():
                slot, j = self.st_vslot[:R], self.st_vj[:R]
                return Rows(slot, j, self.st_pos[slot] + j, W, S, self.st_vrow[:R] & self.st_active[slot])
            return self._host_run("verify", self.st_vtok[:R], rows_fn,
                                  lambda: self._rows_forward(self.st_vtok[:R], rows_fn(), self.st_vlogits[:R], part="A"),
                                  lambda: self._rows_forward(self.st_vtok[:R], rows_fn(), self.st_vlogits[:R], part="B"))
        return self._static_verify(R)

    def static_commit(self):
        if getattr(self, "stages", None):
            return self._stage_commit()
        if getattr(self, "pl", None) is not None:
            return self._pipe_commit()
        if getattr(self, "_hostng", False):
            return self._graph(("commit",), self._static_commit)
        return self._static_commit()

    def static_propose(self, n, sp=None):
        if ((getattr(self, "_hostng", False) or getattr(self, "pl", None) is not None or getattr(self, "stages", None))
                and not (sp is not None and any(sp))):
            return self._graph(("propose", n), lambda: self._static_propose(n))
        return self._static_propose(n, sp)

    # --- layer split over the cards of this process: one graph per card, the hidden state copied between them
    _MIRRORED = ("pos", "delta", "active", "tok", "acc", "vtok", "vslot", "vj", "vrow")

    def _pipe_init(self, slots, TV):
        """Per card: its layers (in order), copies of the small control tensors, and an input buffer of the streams."""
        c, dt = self.cfg, self.dt
        from bisect import bisect_right
        segs, card = [], None
        for L in self.layers:                                  # by the placement's card number (two "cards" may be
            k = bisect_right(self.pl.bounds, L.i)              # the same device in a simulation)
            if k != card:
                segs.append((str(L.dev), []))
                card = k
            segs[-1][1].append(L)
        if segs[-1][0] != str(self.device):
            raise RuntimeError("layer split: the last layers must be on the main card (placement.main)")
        self._segs = segs
        self._g, self._gpool = getattr(self, "_g", None) or {}, getattr(self, "_gpool", None) or {}
        Rmax = max(slots, slots * max(TV, 1))
        self._mir, self._hbuf = {}, {}
        for d, _ in segs:
            if d == str(self.device):
                m = {n: getattr(self, "st_" + n, None) for n in self._MIRRORED}
                m["plain"] = self._plain
            else:
                m = {n: (None if getattr(self, "st_" + n, None) is None else
                         torch.zeros_like(getattr(self, "st_" + n), device=d)) for n in self._MIRRORED}
                m["plain"] = tuple(x.to(d) for x in self._plain)
            self._mir[d] = m
            if d not in self._hbuf:                            # input and output apart: a capture's warm-up runs a
                self._hbuf[d] = (torch.zeros(Rmax, c["hc"] * c["hidden"], dtype=dt, device=d),   # part twice,
                                 torch.zeros(Rmax, c["hc"] * c["hidden"], dtype=dt, device=d))   # same input

    def _pipe_sync(self):
        for d, m in self._mir.items():
            if d == str(self.device):
                continue
            for n in self._MIRRORED:
                if m[n] is not None:
                    m[n].copy_(getattr(self, "st_" + n), non_blocking=True)

    def _pipe_rows(self, m, kind, R):
        S = self.st_pos.shape[0]
        if kind == "step":
            slot, j = m["plain"]
            r = Rows(slot, j, m["pos"] + j, 1, S, m["active"])
            r.advance = m["active"]
            return r, m["tok"]
        slot, j = m["vslot"][:R], m["vj"][:R]
        return Rows(slot, j, m["pos"][slot] + j, self.Wmax, S, m["vrow"][:R] & m["active"][slot]), m["vtok"][:R]

    def _pipe_seg(self, k, kind, R):
        """Card k's part of a step / verify: its layers over the rows (h from its input buffer); a step also commits
        those layers' states (the one token of every active slot); the last card: head, logits, MTP, positions."""
        d, Ls = self._segs[k]
        m = self._mir[d]
        rows, toks = self._pipe_rows(m, kind, R)
        h = self._hbuf[d][0][: rows.R]
        for L in Ls:
            if L.i in self.sple:
                h = h + self.sple[L.i].forward(h, toks, rows)
            x, inj = L.attn_hc.mix(h)
            sx = self.sx[L.i]
            y = sx.forward(x, rows) if L.kind == "linear_attention" else sx.forward(x, rows, m["pos"], self.rope, m["delta"])
            h = GatedResidual.add(h, y, inj)
            x, inj = L.mlp_hc.mix(h)
            h = GatedResidual.add(h, L.moe(x, rows.active), inj)
            if L.i in self.st_cap:
                self.st_cap[L.i][:, : rows.W].copy_(rows.grid(h))
        if kind == "step":
            keep = m["active"].long()
            for L in Ls:
                if L.kind != "linear_attention":                  # (linear attention kept its state in the forward)
                    self.sx[L.i].commit(keep, m["pos"])
                if L.i in self.sple:
                    self.sple[L.i].commit(keep, 1)
        if k + 1 < len(self._segs):
            self._hbuf[d][1][: rows.R].copy_(h)                    # (the next card copies it in)
            return
        self.st_h[:, : rows.W].copy_(rows.grid(h))
        if self.mtp is not None:
            self.st_mtok[:, : rows.W].copy_(rows.grid(toks))
        out, _ = self.mixer.mix(h)
        if self.cfg["layers"] in self.st_cap:                # the final norm's output (a drafter reads it)
            self.st_cap[self.cfg["layers"]][:, : rows.W].copy_(rows.grid(out.repeat(1, self.cfg["hc"])))
        (self.st_logits if kind == "step" else self.st_vlogits[:R]).copy_(self.lm_head(out).float())
        if kind == "step":
            keep = self.st_active.long()
            if self.mtp is not None:
                self._mtp_absorb(keep, 1)
            self._hist_commit(keep, 1)
            self.st_pos.add_(keep)

    def _pipe_run(self, kind, R):
        self._pipe_sync()
        toks = self.st_tok if kind == "step" else self.st_vtok[:R]
        d0 = self._segs[0][0]
        self._hbuf[d0][0][:R].copy_(self.embed(toks).to(self.dt).repeat(1, self.cfg["hc"]))   # (embedding: main card)
        for k, (d, _) in enumerate(self._segs):
            if k:
                prev = self._segs[k - 1][0]
                self._hbuf[d][0][:R].copy_(self._hbuf[prev][1][:R])
            self._graph((kind, R, k), lambda k=k: self._pipe_seg(k, kind, R), d)

    def _pipe_commit(self):
        self._pipe_sync()
        for k, (d, Ls) in enumerate(self._segs):
            def fn(k=k, d=d, Ls=Ls):
                m = self._mir[d]
                keep = m["acc"] * m["active"].long()
                for L in Ls:
                    sx = self.sx[L.i]
                    sx.commit(keep, self.Wmax) if L.kind == "linear_attention" else sx.commit(keep, m["pos"])
                    if L.i in self.sple:
                        self.sple[L.i].commit(keep, self.Wmax)
                if k + 1 == len(self._segs):
                    keep0 = self.st_acc * self.st_active.long()
                    if self.mtp is not None:
                        self._mtp_absorb(keep0, self.Wmax)
                    self._hist_commit(keep0, self.Wmax)
                    self.st_pos.add_(keep0)
            self._graph(("commit", k), fn, d)

    def _static_step(self):
        S = self.st_tok.shape[0]
        slot, j = self._plain
        rows = Rows(slot, j, self.st_pos + j, 1, S, self.st_active)
        rows.advance = self.st_active
        self._rows_forward(self.st_tok, rows, self.st_logits)
        self._commit(self.st_active.long(), 1, gdn=False)

    def _static_verify(self, R):
        S = self.st_pos.shape[0]
        W = self.Wmax
        slot, j = self.st_vslot[:R], self.st_vj[:R]
        rows = Rows(slot, j, self.st_pos[slot] + j, W, S, self.st_vrow[:R] & self.st_active[slot])
        self._rows_forward(self.st_vtok[:R], rows, self.st_vlogits[:R])
        self._lastW = W

    def _static_commit(self):
        self._commit(self.st_acc * self.st_active.long(), self.Wmax)

    @property
    def commit_by_slots(self) -> bool:
        """The stepper may commit with static_commit_slots (one graph per number of slots that keep tokens)."""
        return getattr(self, "pl", None) is None and not getattr(self, "_hostng", False) and not getattr(self, "stages", None)

    def static_commit_slots(self, A):
        """static_commit, the MTP absorbing only the A slots in st_cslot[:A] (A * W rows instead of slots * W: the
        absorb was ~3.3 of a 5 ms commit for one request of four slots, the dev GPU)."""
        self._commit(self.st_acc * self.st_active.long(), self.Wmax, absorb=self.st_cslot[:A])

    # --- the MTP on the slots
    def _mtp_rows(self, hin, toks, rows, pos0):
        """One MTP layer pass over rows (hin [R, n*H] main streams, toks [R]) at MTP positions; -> its streams."""
        mt, dt = self.mtp, self.dt
        R = hin.shape[0]
        e = rms1(self.embed(toks).to(dt), mt.ne, mt.eps)
        hn = grouped_rms(hin, mt.nh, mt.H, mt.eps)
        x = (mt.fc_e(e).to(dt).unsqueeze(1) + mt.fc_h(hn.view(R, mt.n_s, mt.H)).to(dt)).flatten(-2)
        L = mt.layer
        a, inj = L.attn_hc.mix(x)
        x = GatedResidual.add(x, self.smtp.forward(a, rows, pos0, self.rope, self.st_delta), inj)
        a, inj = L.mlp_hc.mix(x)
        return GatedResidual.add(x, L.moe(a, rows.active), inj)

    def _mtp_absorb(self, keep, W, sl=None):
        """The kept pairs into the MTP cache: (newest streams, token 0), (streams of token 0, token 1), ...
        sl: the slots to absorb (default all; the others keep nothing)."""
        S = keep.shape[0]
        dev = keep.device
        sl = torch.arange(S, device=dev) if sl is None else sl
        A = sl.shape[0]
        slot = sl.repeat_interleave(W)
        j = torch.arange(W, device=dev).repeat(A)
        rows = Rows(slot, j, self.st_mpos[slot] + j, W, S, j < keep[slot])
        hin = torch.cat([self.st_mh[sl].unsqueeze(1), self.st_h[sl, : W - 1]], 1).reshape(A * W, -1)
        self._mtp_rows(hin, self.st_mtok[sl, :W].reshape(-1), rows, self.st_mpos)
        self.smtp.commit(keep, self.st_mpos)
        last = (keep - 1).clamp(min=0)
        newest = self.st_h[:, :W].gather(1, last.view(S, 1, 1).expand(S, 1, self.st_h.shape[-1]))[:, 0]
        self.st_mh.copy_(torch.where((keep > 0).view(S, 1), newest, self.st_mh))
        self.st_mpos.add_(keep)

    def _static_propose(self, n, sp=None):
        """Slots st_pslot[:n] after tokens st_panchor[:n] -> st_draft[:n], st_dprob[:n] (sp: per-row sampling settings,
        then st_ddist[:n] too). The drafts' cache rows are written past the kept count: nothing to undo. The MTP drafts
        its `steps` tokens; with n-gram drafts (greedy calls) the copied continuation extends them up to the block where
        it agrees with every MTP draft (else chance 0 there: the planner stops)."""
        from qv_band.models.qwen4.mtp import P_NGRAM, _filtered
        S = self.st_pos.shape[0]
        K, steps = self.spec_max_draft, self.mtp.steps
        sl = self.st_pslot[:n]
        h, tok = self.st_mh.index_select(0, sl), self.st_panchor[:n]
        sampled = sp is not None and any(sp)
        ng = ok = None
        if getattr(self, "st_hist", None) is not None and not sampled:
            from qv_band.decode.ngram_device import ngram_lookup
            ng, ok = ngram_lookup(self.st_hist.index_select(0, sl), self.st_pos.index_select(0, sl), tok, K)
            agree = ok[:, 0].clone()
        for i in range(K):
            if i < steps:
                j = torch.full_like(sl, i)
                rows = Rows(sl, j, self.st_mpos[sl] + i, self.Wmax, S)
                h = self._mtp_rows(h, tok, rows, self.st_mpos)
                out, _ = self.mtp.mixer.mix(h)
                dh = getattr(self, "draft_head", None)
                lg = (dh if dh is not None and not sampled else self.lm_head)(out).float()
                if sampled:
                    ds = []
                    for r in range(n):
                        if sp[r] is None:
                            pr = torch.softmax(lg[r], -1)
                            ds.append(lg[r].argmax())
                        else:
                            pr = _filtered(lg[r], *sp[r])
                            ds.append(torch.multinomial(pr, 1)[0])
                        self.st_ddist[r, i].copy_(pr)
                    d = torch.stack(ds)
                    pr = self.st_ddist[:n, i].gather(1, d.view(-1, 1))[:, 0]
                else:
                    prob = torch.softmax(lg, -1)
                    pr, d = prob.max(-1)
                    if dh is not None:                             # subset row -> token id
                        d = self.draft_ids.index_select(0, d)
                    if ng is not None:                             # the copy goes on only while it agrees
                        agree = agree & ok[:, i] & (ng[:, i] == d)
            elif ng is not None:                                   # past the MTP steps: the agreeing copy
                d = ng[:, i]
                live = agree & ok[:, i]
                pr = torch.where(live, torch.full_like(self.st_dprob[:n, 0], P_NGRAM), torch.zeros_like(self.st_dprob[:n, 0]))
            else:                                                  # (no n-gram: the MTP drafts `steps` tokens)
                d = tok
                pr = torch.zeros_like(self.st_dprob[:n, 0])
            self.st_draft[:n, i].copy_(d)
            self.st_dprob[:n, i].copy_(pr)
            tok = d
