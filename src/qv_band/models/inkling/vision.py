"""Inkling-2 image input: the vision tower, the image processor, and the server's image-chat adapter. No HF modeling.

Reference: transformers 5.24 models/inkling2 (Inkling2VisionModel, Inkling2ImageProcessor, Inkling2Processor) and its
conversion mapping (checkpoint names -> HF names: renames only, no reshapes).

  processor  no resize: the RGB image is padded to whole 40x40 cells (patch 20 x merge 2) with -1 on the 0-255 scale,
             scaled to [-1, 1] ((x / 255 - 0.5) / 0.5); one cell = one language-model image token.
             pixel_values [cells, 40, 40, 3] (raster order of cells), grid [1, rows, cols].
             (images larger than QV_INKLING_IMAGE_MAX px on a side -- default 4096, the model card's range -- are
             scaled down first, keeping the aspect ratio.)
  tower      per cell its 2x2 patches (row-major), Linear(1200 -> 1024, no bias) + learned 32x32 position table
             resampled bilinearly (align_corners=False) to the image's patch grid; a class token in front of each
             image; LayerNorm; 23 pre-LN layers (q/k/v/out with bias, axial 2D RoPE theta 1e4 over interleaved
             pairs, attention within one image, layer scale gamma); then the patches (class tokens dropped), 4 per
             cell concatenated -> proj_in (4096 -> 4096) -> GELU -> proj_out (4096 -> 2304).
  text       the chat template writes one <|unused_200054|> per image; it is expanded to rows*cols tokens, and
             their embeddings (AFTER the embedding RMSNorm, which image features skip) are the tower's outputs.
Weights: the pack's qvb8 linears (certified restore) + dense norms / biases / class tokens.
"""
from __future__ import annotations

from qv_band.engine.target_vision import TargetVision, _load_image, _timings, split_messages  # noqa: F401

import math
import os
import time

import torch
import torch.nn.functional as F

IMAGE_TOKEN = "<|unused_200054|>"
CELL = 40                                  # patch 20 x merge 2
PATCH, MERGE, GRID = 20, 2, 32
MAX_SIDE = int(os.environ.get("QV_INKLING_IMAGE_MAX", "4096"))


# ----------------------------------------------------------------------------------------- processor
def preprocess(images) -> tuple[torch.Tensor, torch.Tensor]:
    """PIL RGB images -> (pixel_values [cells, 40, 40, 3] fp32, grid [n, 3] long)."""
    import numpy as np
    cells, grid = [], []
    for im in images:
        w, h = im.size
        if max(w, h) > MAX_SIDE:
            s = MAX_SIDE / max(w, h)
            im = im.resize((max(1, round(w * s)), max(1, round(h * s))), resample=3)   # bicubic
            w, h = im.size
        x = torch.from_numpy(np.asarray(im.convert("RGB"), dtype=np.uint8).copy()).permute(2, 0, 1).float()
        rows, cols = math.ceil(h / CELL), math.ceil(w / CELL)
        pad = torch.full((3, rows * CELL, cols * CELL), -1.0)
        pad[:, :h, :w] = x
        x = (pad / 255.0 - 0.5) / 0.5
        x = x.reshape(3, rows, CELL, cols, CELL).permute(1, 3, 2, 4, 0)          # rows, cols, 40, 40, C
        cells.append(x.reshape(rows * cols, CELL, CELL, 3))
        grid.append([1, rows, cols])
    return torch.cat(cells), torch.tensor(grid, dtype=torch.long)


# ----------------------------------------------------------------------------------------- tower helpers
def _position_ids(pgrid: torch.Tensor) -> torch.Tensor:
    """(row, col) of every patch, block-major over the 2x2 merge blocks (reference get_vision_position_ids)."""
    out = []
    for t, h, w in pgrid.tolist():
        hp, wp = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        shape = (h // MERGE, MERGE, w // MERGE, MERGE)
        hp = hp.reshape(shape).transpose(1, 2).flatten()
        wp = wp.reshape(shape).transpose(1, 2).flatten()
        out.append(torch.stack([hp, wp], -1).repeat(t, 1))
    return torch.cat(out)


def _axis_taps(index, size, side):
    """Bilinear taps / weights, align_corners=False, border padding (reference _interpolation_axis_taps_weights)."""
    src = (index.float() + 0.5) * side / size - 0.5
    floor = torch.floor(src)
    off = torch.arange(0, 2)
    taps = (floor.long()[:, None] + off).clamp(0, side - 1)
    wts = (1 - (src[:, None] - floor[:, None] - off).abs()).clamp(min=0)
    return taps, wts


def _interp(pgrid: torch.Tensor):
    """Gather indices / weights [patches, 4] resampling the 32x32 position table to each image's patch grid, in the
    block-major patch order (reference get_vision_interpolation_indices_and_weights, bilinear, merge 2)."""
    counts = pgrid[:, 0] * pgrid[:, 1] * pgrid[:, 2]
    heights = torch.repeat_interleave(pgrid[:, 1], counts)
    widths = torch.repeat_interleave(pgrid[:, 2], counts)
    starts = torch.repeat_interleave(F.pad(counts.cumsum(0)[:-1], (1, 0)), counts)
    within = (torch.arange(int(counts.sum())) - starts) % (heights * widths)
    blocks_w = widths // MERGE
    in_col, in_row = within % MERGE, (within // MERGE) % MERGE
    block_col = (within // (MERGE * MERGE)) % blocks_w
    block_row = within // (MERGE * MERGE * blocks_w)
    row, col = block_row * MERGE + in_row, block_col * MERGE + in_col
    ht, hw = _axis_taps(row, heights, GRID)
    wt, ww = _axis_taps(col, widths, GRID)
    idx = (ht[:, :, None] * GRID + wt[:, None, :]).reshape(-1, 4)
    wgt = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)
    return idx, wgt


def _rotate_pairwise(x):
    x = x.view(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(-1)
    return torch.stack((-x2, x1), -1).flatten(-2)


class VisionTower:
    def __init__(self, pack, device, dtype, weights=None):
        from qv_band.models.inkling.model import Weights
        cfg = __import__("json").load(open(os.path.join(pack, "config.json")))["vision_config"]
        self.dev, self.dt = torch.device(device), dtype
        self.H = int(cfg["hidden_size"])
        self.heads = int(cfg["num_attention_heads"])
        self.hd = self.H // self.heads
        self.eps = float(cfg.get("layer_norm_eps", 1e-5))
        n_layers = int(cfg["num_hidden_layers"])
        W = weights or Weights(pack, device, dtype)
        b = "model.visual.backbone."
        d = lambda k, dt=None: W.dense(k, dt or dtype)
        self.patch = W.linear(b + "embeddings.patch_embedding.weight")
        self.pos_table = d(b + "embeddings.position_embedding", torch.float32)          # [32*32, H]
        self.cls = (d(b + "embeddings.class_embedding", torch.float32)
                    + d(b + "embeddings.cls_position_embedding", torch.float32))
        self.ln_pre = (d(b + "ln_pre.weight"), d(b + "ln_pre.bias"))
        self.layers = []
        for i in range(n_layers):
            p = f"{b}layers.{i}."
            L = {"ln1": (d(p + "ln_1.weight"), d(p + "ln_1.bias")), "ln2": (d(p + "ln_2.weight"), d(p + "ln_2.bias")),
                 "g1": d(p + "ls_1.gamma"), "g2": d(p + "ls_2.gamma")}
            for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
                L[n] = (W.linear(p + f"self_attn.{n}.weight"), d(p + f"self_attn.{n}.bias"))
            L["fc1"] = (W.linear(p + "mlp.c_fc.weight"), d(p + "mlp.c_fc.bias"))
            L["fc2"] = (W.linear(p + "mlp.c_proj.weight"), d(p + "mlp.c_proj.bias"))
            self.layers.append(L)
        self.proj_in = W.linear("model.visual.proj_in.weight")
        self.proj_out = W.linear("model.visual.proj_out.weight")
        sd = self.hd // 2                                                                # rope: half per axis
        self.inv_freq = (1.0 / (1e4 ** (torch.arange(0, sd, 2, dtype=torch.float32) / sd))).to(self.dev)

    @staticmethod
    def _lin(mod_b, x):
        mod, bias = mod_b
        y = mod(x).to(x.dtype)
        return y if bias is None else y + bias.to(y.dtype)

    def _ln(self, x, wb):
        return F.layer_norm(x.float(), (x.shape[-1],), wb[0].float(), wb[1].float(), self.eps).to(self.dt)

    @torch.no_grad()
    def __call__(self, pixel_values: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        """pixel_values [cells, 40, 40, 3], grid [n, 3] (cells) -> image token embeddings [cells, text hidden]."""
        dev, dt = self.dev, self.dt
        pgrid = grid.cpu() * torch.tensor([1, MERGE, MERGE])
        per_img = pgrid.prod(-1)                                                         # patches per image
        n_patch = pixel_values.shape[0] * MERGE * MERGE
        img_ids = torch.arange(1, pgrid.shape[0] + 1)
        patch_index = (torch.arange(n_patch) + torch.repeat_interleave(img_ids, per_img)).to(dev)
        # patch embeddings: each cell's 2x2 patches, a patch flattened as (row, col, channel)
        x = pixel_values.to(dev, dt)
        x = x.reshape(-1, MERGE, PATCH, MERGE, PATCH, x.shape[-1]).transpose(2, 3)
        pe = self.patch(x.reshape(-1, PATCH * PATCH * 3).contiguous()).to(dt)
        idx, wgt = _interp(pgrid)
        pos = (self.pos_table[idx.to(dev)] * wgt.to(dev)[:, :, None]).sum(1)
        pe = pe + pos.to(dt)
        h = self.cls.to(dt).repeat(n_patch + pgrid.shape[0], 1)
        h[patch_index] = pe
        h = self._ln(h, self.ln_pre)
        # axial rope: class tokens at (0, 0), patches at (row + 1, col + 1)
        pid = torch.zeros(h.shape[0], 2, dtype=torch.long, device=dev)
        pid[patch_index] = _position_ids(pgrid).to(dev) + 1
        f = pid[..., None].float() * self.inv_freq                                       # [N, 2, sd/2]
        f = torch.cat([f[:, 1], f[:, 0]], -1).repeat_interleave(2, -1)                   # width then height
        cos, sin = f.cos()[:, None, :], f.sin()[:, None, :]                              # [N, 1, hd]
        bounds = F.pad((per_img + 1).cumsum(0), (1, 0)).tolist()
        N = h.shape[0]
        for L in self.layers:
            r = h
            y = self._ln(h, L["ln1"])
            q = self._lin(L["q_proj"], y).view(N, self.heads, self.hd).float()
            k = self._lin(L["k_proj"], y).view(N, self.heads, self.hd).float()
            v = self._lin(L["v_proj"], y).view(N, self.heads, self.hd)
            q = (q * cos + _rotate_pairwise(q) * sin).to(dt)
            k = (k * cos + _rotate_pairwise(k) * sin).to(dt)
            o = torch.empty(N, self.heads, self.hd, dtype=dt, device=dev)
            for s, e in zip(bounds[:-1], bounds[1:]):                                    # one image at a time
                o[s:e] = F.scaled_dot_product_attention(q[s:e].transpose(0, 1), k[s:e].transpose(0, 1),
                                                        v[s:e].transpose(0, 1)).transpose(0, 1)
            h = r + L["g1"].to(dt) * self._lin(L["out_proj"], o.reshape(N, self.H))
            r = h
            y = self._lin(L["fc1"], self._ln(h, L["ln2"]))
            y = self._lin(L["fc2"], F.gelu(y.float()).to(dt))
            h = r + L["g2"].to(dt) * y
        cells = h[patch_index].reshape(-1, MERGE * MERGE * self.H)
        y = F.gelu(self.proj_in(cells.contiguous()).float()).to(dt)
        return self.proj_out(y).to(dt)


# ----------------------------------------------------------------------------------------- messages
# ----------------------------------------------------------------------------------------- server adapter
class InklingVision(TargetVision):
    """The server's image-chat contract (generation/vision.py adapter()): generate(messages, ...) -> dict.
    Runs on the model's own forward (BatchTarget rows with image embeddings), one request, while the batch engine is
    paused by the server."""

    def __init__(self, bundle, drafter=None):
        t0 = time.time()
        self.bundle = bundle
        self.target = bundle.model
        tok = bundle.tok
        self.tok = tok
        self.m0 = self.target.m if hasattr(self.target, "m") else self.target._ranks[0].m
        pack = bundle.pack
        self.tower = VisionTower(pack, self.m0.device, self.m0.dt)
        self.image_id = tok.convert_tokens_to_ids(IMAGE_TOKEN)
        n = sum(1 for _ in self.tower.layers)
        print(f"[vision] inkling tower: {n} layers, qvb8 linears from {pack} ({time.time() - t0:.1f}s)", flush=True)

    def prompt(self, messages, tools=None):
        """-> (token ids with every image placeholder expanded, image embeddings [image tokens, H], image count)."""
        msgs, images = split_messages(messages)
        ids = self.tok.apply_chat_template(msgs, tools=tools or None, add_generation_prompt=True, tokenize=True,
                                           return_dict=True)["input_ids"]
        ids = list(ids[0] if ids and isinstance(ids[0], list) else ids)
        slots = [i for i, t in enumerate(ids) if t == self.image_id]
        if len(slots) != len(images):
            raise ValueError(f"template has {len(slots)} image slots for {len(images)} images")
        if not images:
            return ids, None, 0
        pv, grid = preprocess(images)
        feats = self.tower(pv, grid)
        out = []
        prev = 0
        for s, g in zip(slots, grid.tolist()):
            out += ids[prev:s] + [self.image_id] * (g[1] * g[2])
            prev = s + 1
        out += ids[prev:]
        return out, feats, len(images)


