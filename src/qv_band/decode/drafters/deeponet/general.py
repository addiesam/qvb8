"""General DeepONet drafter: ONE shared operator core for a whole model family (Qwen series), thin per-model adapters.

    adapter_m.inp : each of the 5 capture layers, H_m -> c (shared per model)      -> row  (5c, model independent)
    adapter_m.emb : the target's last-token embedding, H_m -> 5c                    -> e
    core          : branch_in(W rows + e) -> branch net, trunk(j), mix(b*t)+b, refine, norm  -> z (d)
    adapter_m.out : d -> H_m, scored by the target's own frozen head

The core never sees a model's hidden size, vocabulary or head, so it can learn from every model's data; a new model
needs only its adapter (a few % of the parameters), trained on a little of its own data, the core frozen or fine-tuned.
Every model uses len(layers) == n_layers capture layers at comparable relative depths (layers.even_layers).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import RMS, Block, SwiGLU


class Adapter(nn.Module):
    def __init__(self, H, n_layers=5, c=256, d=1024):
        super().__init__()
        self.H, self.n_layers, self.c = H, n_layers, c
        self.inp = nn.Linear(H, c, bias=False)           # the same projection for every capture layer of this model
        self.layer_norm = RMS(H)                          # hidden scales differ by layer and by model
        self.emb = nn.Linear(H, n_layers * c, bias=False)
        self.out = nn.Linear(d, H, bias=False)

    def rows(self, feats):                               # (B, W, n_layers*H) -> (B, W, n_layers*c)
        B, W, _ = feats.shape
        x = feats.reshape(B, W, self.n_layers, self.H)
        return self.inp(self.layer_norm(x)).reshape(B, W, self.n_layers * self.c)


class Core(nn.Module):
    def __init__(self, K=7, W=8, row=1280, d=1024, hid=2048, n_branch=2, n_refine=2):
        super().__init__()
        self.K, self.W, self.row, self.d = K, W, row, d
        self.row_norm = RMS(row)
        self.branch_in = nn.Linear(W * row + row, d, bias=False)
        self.branch = nn.Sequential(*[Block(d, hid) for _ in range(n_branch)])
        self.trunk = nn.Sequential(nn.Embedding(K, d), RMS(d), SwiGLU(d, hid), RMS(d))
        self.mix = nn.Linear(d, d, bias=False)
        self.refine = nn.Sequential(*[Block(d, hid) for _ in range(n_refine)])
        self.norm = RMS(d)

    def forward(self, rows, e):                          # rows (B, W, row), e (B, row) -> (B, K, d)
        B = rows.shape[0]
        b = self.branch(self.branch_in(torch.cat([self.row_norm(rows).reshape(B, -1), self.row_norm(e)], -1)))
        t = self.trunk(torch.arange(self.K, device=rows.device))
        z = self.mix(b[:, None, :] * t[None])            # DeepONet product: branch x trunk
        return self.norm(self.refine(z + b[:, None, :]))


class GeneralDrafter(nn.Module):
    """core + {model name: adapter}. hidden(name, feats, emb) -> (B, K, H_name), scored by that model's frozen head."""

    def __init__(self, K=7, W=8, n_layers=5, c=256, d=1024, hid=2048, n_branch=2, n_refine=2):
        super().__init__()
        self.cfg = dict(K=K, W=W, n_layers=n_layers, c=c, d=d, hid=hid, n_branch=n_branch, n_refine=n_refine)
        self.core = Core(K, W, n_layers * c, d, hid, n_branch, n_refine)
        self.adapters = nn.ModuleDict()

    def add_model(self, name, H):
        if name not in self.adapters:
            cf = self.cfg
            self.adapters[name] = Adapter(H, cf["n_layers"], cf["c"], cf["d"]).to(next(self.core.parameters()).device)
        return self.adapters[name]

    def hidden(self, name, feats, emb):
        a = self.adapters[name]
        return a.out(self.core(a.rows(feats), a.emb(emb.to(feats.dtype))))

    def forward(self, name, feats, emb, Wh):
        return self.hidden(name, feats, emb) @ Wh.to(feats.dtype)


def key(name: str) -> str:
    """ModuleDict-safe adapter key for a pack name (no dots)."""
    return name.replace(".", "_").replace("-", "_")


class ModelDrafter(nn.Module):
    """One model's view of a GeneralDrafter (core + that model's adapter), with the interface the engine drafter and
    `simulate` call: hidden(feats, emb=...) -> (B, K, H). State keys: core.*, adapter.*"""

    def __init__(self, H, K=7, W=8, n_layers=5, c=256, d=1024, hid=2048, n_branch=2, n_refine=2):
        super().__init__()
        self.core = Core(K, W, n_layers * c, d, hid, n_branch, n_refine)
        self.adapter = Adapter(H, n_layers, c, d)

    def hidden(self, feats, last_tok=None, emb=None, far=None):
        a = self.adapter
        return a.out(self.core(a.rows(feats), a.emb(emb.to(feats.dtype))))
