"""Hashed n-gram embedding + its per-layer injection ("PLE"): lexical features from the token ids themselves.

HASH. For each n in 2..N the current token and the n-1 before it (inside the current EOS-delimited segment; before
the segment start the id is EOS) are mixed: x = t0*m0 ^ t1*m1 ^ ... (int64, wrapping), then one id per head:
x mod size_h + offset_h (heads_per_ngram heads per n, prime sizes). Every head reads a row of dim Dh; the token's
embedding is the heads' rows side by side. The multipliers, sizes and offsets are buffers of the checkpoint.

TABLE. ~160 M rows x 128 (20 B weights) stored as row shards in the pack; NGramTable joins every shard's packed rows
into ONE qvb8 embedding (formats/qvb8/embedding.QVBandEmbeddingV8: decode on gather, certified), so a lookup is one
gather whatever the shard -- no host sync, capturable. `device` decides where the table lives (a card, or "cpu":
host RAM, decoded there, the rows then copied to the card).

PLE (inject). key = norm(key_proj(e)) per stream, value = value_proj(e); gate_s = <key_s, norm(h)_s> / sqrt(H),
signed square root, sigmoid; gv_s = gate_s * value; out = gv + silu(dilated depthwise conv(norm(gv))). The conv
(kernel K, dilation N) needs the last (K-1)*N normed rows: the request's state, with the last N-1 token ids.
Used by: models/qwen4 (one PLE layer).
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from qv_band.layers.gated_residual import grouped_rms


class NGramTable:
    """The shards' packed rows as one embedding. shard_files: [path] in shard order (all the same row count except
    possibly the last)."""

    def __init__(self, shard_files, device, out_dtype, row0=0, tp=None):
        """row0: the global row of the first file's first row (tensor parallel: this card holds a range of shards; a
        lookup returns zeros for the other rows and the cards' results are summed through tp)."""
        self.row0, self.tp = int(row0), tp
        from qv_band.formats.qvb8.embedding import QVBandEmbeddingV8
        self.disk = str(device) == "disk"
        if self.disk:
            # device "disk": every shard's packed rows stay in its pack file (memory-mapped: read on demand, the page
            # cache keeps what is used); only the per-row band data (~17 bytes a row) is in RAM. Lookups on the CPU.
            import mmap
            self.parts, starts, n, self._maps = [], [], 0, []
            for p in shard_files:
                with open(p, "rb") as fh:
                    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                mm.madvise(mmap.MADV_RANDOM)                          # rows are read at random: no read-ahead (it filled the page cache)
                self._maps.append(mm)                                 # (kept open: the rows are read from it)
                e = QVBandEmbeddingV8.from_packfile(p, out_dtype=out_dtype, device="cpu", blob=mm)
                self.parts.append(e)
                starts.append(n)
                n += e.num_embeddings
            self.starts = torch.tensor(starts + [n], dtype=torch.long)
            self.rows, self.dim, self.emb = n, self.parts[0].embedding_dim, None
            return
        dev = torch.device(device)
        # one shard at a time through host memory into ONE id buffer on `device` (sized by the files: an upper bound;
        # trimmed at the end), so the peak is the table plus one shard
        bound = sum(os.path.getsize(p) for p in shard_files) + 16
        ids = torch.zeros(bound, dtype=torch.uint8, device=dev)
        min_s, tau_s, nbits, bit_off, esc_i, esc_v = [], [], [], [], [], []
        byte0, row0, P = 0, 0, None
        for p in shard_files:
            e = QVBandEmbeddingV8.from_packfile(p, out_dtype=out_dtype, device="cpu")
            P = e.embedding_dim
            n = e.ids.numel()
            ids[byte0:byte0 + n].copy_(e.ids)
            min_s.append(e.min_s.to(dev)); tau_s.append(e.tau_s.to(dev)); nbits.append(e.nbits.to(dev))
            bit_off.append((e.bit_off + byte0 * 8).to(dev))
            esc_i.append(e.esc_idx + row0 * P); esc_v.append(e.esc_vals)
            byte0 += n
            row0 += e.num_embeddings
            del e
        ids = ids[: byte0 + 16].clone()                   # trim to the real size (+16: the 4-byte gather reads past the end)
        cat = lambda xs: torch.cat(xs).to(dev)
        self.emb = QVBandEmbeddingV8(min_s=cat(min_s), nbits=cat(nbits), bit_off=cat(bit_off), ids=ids,
                                     Q=row0, P=P, tau_s=cat(tau_s), esc_idx=cat(esc_i), esc_vals=cat(esc_v),
                                     out_dtype=out_dtype)
        self.rows, self.dim = row0, P

    @property
    def on_host(self) -> bool:
        """The rows are read on the CPU (host RAM or the pack files): a CUDA graph cannot read them."""
        return self.disk or self.emb.ids.device.type == "cpu"

    def on_card(self, dev) -> bool:
        return not self.disk and str(self.emb.ids.device) == str(dev)

    def _disk_rows(self, loc):
        """loc [N] long (this card's row numbers, valid) -> [N, dim]: each shard's rows from its file."""
        shard = torch.searchsorted(self.starts, loc, right=True) - 1
        out = torch.empty(loc.shape[0], self.dim, dtype=self.parts[0]._out_dtype)
        for sh in shard.unique().tolist():
            m = shard == sh
            out[m] = self.parts[sh](loc[m] - self.starts[sh])
        return out

    def __call__(self, ids):
        """Global row ids [...] -> rows [..., dim] on ids' device."""
        loc = ids - self.row0
        if self.disk:
            lc = loc.reshape(-1).cpu()
            ok = (lc >= 0) & (lc < self.rows)
            out = self._disk_rows(lc.clamp(0, self.rows - 1)) * ok.unsqueeze(-1).to(self.parts[0]._out_dtype)
            out = out.view(*ids.shape, self.dim).to(ids.device)
            return out if self.tp is None else self.tp.all_reduce(out)
        if self.tp is None and self.row0 == 0:
            return self.emb(loc.to(self.emb.ids.device)).to(ids.device)
        ok = (loc >= 0) & (loc < self.rows)
        out = self.emb(loc.clamp(0, self.rows - 1).to(self.emb.ids.device)).to(ids.device)
        out = out * ok.unsqueeze(-1).to(out.dtype)
        return out if self.tp is None else self.tp.all_reduce(out)

    def nbytes(self):
        """Bytes held in memory (disk: the band data only; the packed rows stay in the files)."""
        if self.disk:
            return sum(b.numel() * b.element_size() for e in self.parts for n, b in e.named_buffers() if n != "ids")
        return sum(b.numel() * b.element_size() for b in self.emb.buffers())


class NGramHash:
    def __init__(self, multipliers, sizes, offsets, n, heads_per_n, eos):
        self.m = multipliers.long()                                        # [n]
        self.sizes, self.offs = sizes.long(), offsets.long()               # [(n-1) * heads_per_n]
        self.n, self.hpn, self.eos = int(n), int(heads_per_n), int(eos)

    def ids(self, hist):
        """hist [..., C + T] long (C = n-1 previous ids, then the new ones) -> head ids [..., T, (n-1) * heads_per_n].
        Any leading dims (one history per slot)."""
        L = hist.shape[-1]
        T = L - (self.n - 1)
        posn = torch.arange(L, device=hist.device).expand_as(hist)
        eos_at = torch.where(hist == self.eos, posn, -1)
        prev = torch.cat([eos_at[..., :1].new_full(eos_at[..., :1].shape, -1), torch.cummax(eos_at, -1).values[..., :-1]], -1)
        in_seg = posn - (prev + 1)
        sh = []
        for s in range(self.n):
            src = (posn - s).clamp_min(0)
            ok = (in_seg >= s) & (posn - s >= 0)
            sh.append(torch.where(ok, hist.gather(-1, src), self.eos))
        blocks = []
        for g in range(2, self.n + 1):
            a, b = (g - 2) * self.hpn, (g - 1) * self.hpn
            x = sh[0] * self.m[0]
            for p in range(1, g):
                x = torch.bitwise_xor(x, sh[p] * self.m[p])
            blocks.append(torch.remainder(x.unsqueeze(-1), self.sizes[a:b]) + self.offs[a:b])
        return torch.cat(blocks, -1)[..., L - T:, :]


class PLEState:
    __slots__ = ("ctx", "conv", "undo")

    def __init__(self, ctx, conv):
        self.ctx, self.conv = ctx, conv                                    # [n-1] long, [(K-1)*dil, C] model dtype
        self.undo = None                                                   # a speculative verify's start + inputs

    def clone(self):
        return PLEState(self.ctx.clone(), self.conv.clone())

    def nbytes(self):
        return self.ctx.numel() * 8 + self.conv.numel() * self.conv.element_size()


class PLEInject:
    """One injection layer. W: run/pack_weights.Weights; prefix ends with 'ple.'."""

    def __init__(self, W, prefix, table: NGramTable, streams, hidden, eps, n, heads_per_n, kernel, eos, dtype):
        self.table, self.n_s, self.H, self.eps, self.dt = table, int(streams), int(hidden), float(eps), dtype
        self.keep_hash, self.last_hash = False, None                       # set_capture: keep the last rows' hash ids
        e = prefix + "ple_embedding."
        dev = W.device
        self.hash = NGramHash(W.dense(e + "layer_multipliers", torch.int64).to(dev),
                              W.dense(e + "ngram_heads_vocab_sizes", torch.int64).to(dev),
                              W.dense(e + "ngram_heads_offsets", torch.int64).to(dev), n, heads_per_n, eos)
        self.key_proj, self.value_proj = W.linear(prefix + "key_proj.weight"), W.linear(prefix + "value_proj.weight")
        self.nk = 1.0 + W.dense(prefix + "norm_key.weight", torch.float32)
        self.nq = 1.0 + W.dense(prefix + "norm_query.weight", torch.float32)
        self.nc = 1.0 + W.dense(prefix + "norm_conv.weight", torch.float32)
        self.conv_w = W.dense(prefix + "conv1d.weight")                     # [C, 1, K]
        self.K, self.dil = int(kernel), int(n)
        self.state_len = (self.K - 1) * self.dil
        self.ctx_len = int(n) - 1

    def new_state(self, device):
        C = self.n_s * self.H
        return PLEState(torch.full((self.ctx_len,), self.hash.eos, dtype=torch.long, device=device),
                        torch.zeros(self.state_len, C, dtype=self.dt, device=device))

    def embed(self, ids_rows, states):
        """Token ids of every row -> n-gram embeddings [sum T, Dh * heads] (one gather for the whole batch); the
        rows' id contexts advance."""
        hs = []
        for ids, st in zip(ids_rows, states):
            hist = torch.cat([st.ctx, ids])
            hs.append(self.hash.ids(hist))
            st.ctx = hist[-self.ctx_len:].clone()
        hid = torch.cat(hs)                                                 # [N, heads]
        if self.keep_hash:                                                  # an observer reads the table rows used
            self.last_hash = hid
        e = self.table(hid)                                                 # [N, heads, Dh]
        return e.flatten(-2).to(self.dt)

    def __call__(self, h, ids_rows, states, lens, record=False):
        """h [N, n*H] (every row's tokens side by side) -> the injection [N, n*H]. record: a speculative verify (each
        state keeps its start and inputs for keep())."""
        n, H = self.n_s, self.H
        if record:
            for st in states:
                st.undo = [st.ctx.clone(), st.conv.clone(), None, None]
        e = self.embed(ids_rows, states)
        key = grouped_rms(self.key_proj(e).to(self.dt), self.nk, H, self.eps).unflatten(-1, (n, H))
        val = self.value_proj(e).to(self.dt)
        qn = grouped_rms(h, self.nq, H, self.eps).unflatten(-1, (n, H))
        gate = (key * qn).sum(-1, keepdim=True) / math.sqrt(H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)          # [N, n*H]
        gvn = grouped_rms(gv, self.nc, H, self.eps)
        outs, a = [], 0
        for T, st, ids in zip(lens, states, ids_rows):
            if record:
                st.undo[2], st.undo[3] = ids, gvn[a:a + T]
            x = torch.cat([st.conv, gvn[a:a + T]], 0)                       # [S + T, C]
            st.conv = x[-self.state_len:].clone()
            y = F.conv1d(x.t().unsqueeze(0), self.conv_w, groups=x.shape[1], dilation=self.dil)   # [1, C, T]
            outs.append(F.silu(y[0].t()))
            a += T
        return gv + torch.cat(outs, 0)

    def keep(self, st, keep):
        """Roll a verify back to its first `keep` tokens."""
        ctx, conv, ids, rows = st.undo
        st.undo = None
        if keep == ids.shape[0]:
            return
        st.ctx = torch.cat([ctx, ids[:keep]])[-self.ctx_len:].clone()
        st.conv = torch.cat([conv, rows[:keep]], 0)[-self.state_len:].clone()
