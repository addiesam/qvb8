"""Qwen4's facts for a drafter plug-in (decode/drafters: target.draft_view()). Nothing here knows a drafter.

  features    a captured layer row is 4 gated-residual streams side by side: their mean
  embed/head  the model's input embedding and lm_head (whole on every card)
  table_rows  the model's frozen n-gram table: the rows of the hash ids of the n-gram ending at a token. The table is the
              model's own when this card holds all of it; else (a TP card holds a part, or the n-gram layer runs on
              another machine) a whole copy read from the pack files (memory-mapped, no card memory)
"""
from __future__ import annotations

import os

import torch

from qv_band.layers.ngram_embedding import NGramHash, NGramTable

LM = "model.language_model."


class Qwen4DraftView:
    def __init__(self, m):
        c = m.cfg
        self.m, self.device = m, m.device
        self.hidden_size, self.n_layers, self.streams = c["hidden"], c["layers"], c["hc"]
        self.vocab_size = int(m.raw.get("text_config", m.raw)["vocab_size"])
        li = c["ple_layers"][0]
        own = m.ple.get(li)
        if own is not None:
            self.hash = own.hash
        else:
            e = f"{LM}layers.{li}.ple.ple_embedding."
            self.hash = NGramHash(*(m.W.dense(e + k, torch.int64).to(m.device) for k in
                                    ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")),
                                  c["ngram"], c["heads_per_ngram"], c["eos"])
        if own is not None and own.table.tp is None and own.table.row0 == 0:
            self.table = own.table
        else:
            pre = f"{LM}layers.{li}.ple.ple_embedding.ngram_embedding.shard_"
            keys = sorted((k for k in m.W.mani if k.startswith(pre)),
                          key=lambda k: int(k.rsplit("shard_", 1)[1].split(".")[0]))
            self.table = NGramTable([os.path.join(m.pack, m.W.mani[k]["pack"]) for k in keys], "disk", m.dt)
        self.ctx_len, self.eos = int(c["ngram"]) - 1, int(c["eos"])
        self.final_rows = True          # capture index n_layers = the final norm's output (set_capture / captured)
        self.table_dim = self.hash.sizes.numel() * self.table.dim

    def features(self, raw):
        """raw [T, layers * streams * H] -> [T, layers * H]."""
        return raw.reshape(raw.shape[0], -1, self.streams, self.hidden_size).float().mean(2).flatten(1).to(raw.dtype)

    def embed(self, ids):
        return self.m.embed(ids)

    def head(self, x):
        from qv_band.models.qwen4.model import _lin
        return _lin(self.m.lm_head, x)

    def table_rows(self, hist):
        """hist [B, ctx_len + 1] token ids (EOS before a request's start) -> [B, table_dim]: the rows of its last token."""
        ids = self.hash.ids(hist.to(self.device))[:, -1]                    # [B, heads]
        return self.table(ids).flatten(-2)
