"""Qwen4 image input: the vision tower, the image processor and the 3-D rotary positions; the image-chat loop itself is
the framework's (engine/target_vision.TargetVision).

  processor  the pack's preprocessor_config.json (Qwen2-VL image processor, PIL implementation: patch 16, temporal patch 2, merge 2,
             mean / std 0.5) -> pixel_values [patches, 3*2*16*16], image_grid_thw [images, 3]
  tower      transformers' qwen4_exp vision model (27 blocks, learned position grid resampled bilinearly, 2-D rotary,
             attention within one image, 2x2 patch merger -> 2048): its tensor names are the checkpoint's model.visual.*,
             stored exact (bf16) in the pack's dense bundle. Output: one 2048 vector per merged patch.
  text       the chat template writes <|vision_start|><|image_pad|><|vision_end|> per image; <|image_pad|> is expanded to
             t*h*w/4 tokens whose embeddings are the tower's outputs (the n-gram layer still reads the token ids)
  positions  text tokens: one position on all three axes; an image's tokens: (t, h, w) offsets from the position where
             it starts; the text after it continues at that start + max(h, w)/2 (reference get_rope_index). The request
             keeps the prompt's 3-D positions (state "img3") and the offset of the text after it ("delta").
"""
from __future__ import annotations

import json
import os
import time

import torch

from qv_band.engine.target_vision import TargetVision, split_messages

IMAGE_PAD = "<|image_pad|>"


def positions_3d(ids, image_id, grids, merge):
    """Prompt token ids (placeholders expanded) + each image's grid (t, h, w in patches) -> ([3, L] positions, delta):
    delta = the next text token's position - its index."""
    out, pos, i, gi = [], 0, 0, 0
    L = len(ids)
    while i < L:
        if ids[i] == image_id:
            t, h, w = (int(x) for x in grids[gi])
            gh, gw = h // merge, w // merge
            T_, H_, W_ = torch.meshgrid(torch.arange(t), torch.arange(gh), torch.arange(gw), indexing="ij")
            out.append(torch.stack([T_.flatten() + pos, H_.flatten() + pos, W_.flatten() + pos]))
            n = t * gh * gw
            i += n
            pos += max(h, w) // merge
            gi += 1
        else:
            j = i
            while j < L and ids[j] != image_id:
                j += 1
            out.append(torch.arange(pos, pos + j - i).view(1, -1).expand(3, -1))
            pos += j - i
            i = j
    P = torch.cat(out, 1)
    return P, int(P.max()) + 1 - L


class VisionTower:
    def __init__(self, pack, device, dtype):
        from accelerate import init_empty_weights
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpVisionConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionModel
        from qv_band.run.pack_weights import Weights
        raw = json.load(open(os.path.join(pack, "config.json")))
        vc = dict(raw["vision_config"])
        vc.pop("model_type", None)
        cfg = Qwen4ExpVisionConfig(**vc)
        cfg._attn_implementation = "sdpa"
        with init_empty_weights():
            m = Qwen4ExpVisionModel(cfg)
        m.to_empty(device=device)
        W = Weights(pack, device, dtype)
        sd = {}
        for n, _ in list(m.named_parameters()) + list(m.named_buffers()):
            k = "model.visual." + n
            if k in W.bkeys or k in W.mani:
                sd[n] = W.dense(k)
        missing = [n for n, _ in m.named_parameters() if n not in sd]
        if missing:
            raise ValueError(f"Qwen4 vision: the pack has no weights for {missing[:5]} ...")
        m.load_state_dict(sd, strict=False)
        self.m = m.to(dtype).eval()
        self.dev = device
        self._fix_buffers(cfg, device)
        self.merge = cfg.spatial_merge_size
        self.dt = dtype

    def _fix_buffers(self, cfg, device):
        """Buffers that are not in the checkpoint (computed in __init__, lost by to_empty): rebuilt on the device."""
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpVisionRotaryEmbedding
        fresh = Qwen4ExpVisionRotaryEmbedding(cfg).to(device)
        for name, buf in fresh.named_buffers():
            getattr(self.m.rotary_pos_emb, name).copy_(buf)

    @torch.no_grad()
    def __call__(self, pixel_values, grid):
        return self.m(pixel_values.to(self.dev, self.dt), grid.to(self.dev)).pooler_output


class Qwen4Vision(TargetVision):
    """Image chats on Qwen4's own forward (one request, while the server's batch engine waits)."""

    def __init__(self, bundle, drafter=None):
        super().__init__(bundle)
        t0 = time.time()
        m0 = self.target.m if hasattr(self.target, "m") else self.target._ranks[0].m      # one card / TP card 0
        pack = bundle.pack
        # the PIL implementation of the pack's image processor (the same maths; no torchvision needed)
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
        self.proc = Qwen2VLImageProcessorPil.from_pretrained(pack, local_files_only=True)
        self.tower = VisionTower(pack, m0.device, m0.dt)
        self.image_id = self.tok.convert_tokens_to_ids(IMAGE_PAD)
        self.dev = m0.device
        self._pos = None
        print(f"[vision] qwen4 tower: {len(self.tower.m.blocks)} blocks, exact bf16 from {pack} "
              f"({time.time() - t0:.1f}s)", flush=True)

    def prompt(self, messages, tools=None):
        msgs, images = split_messages(messages)
        text = self.tok.apply_chat_template(msgs, tools=tools or None, add_generation_prompt=True, tokenize=False,
                                            enable_thinking=bool(getattr(self, "think", True)))
        ids = list(self.tok(text)["input_ids"])
        slots = [i for i, t in enumerate(ids) if t == self.image_id]
        if len(slots) != len(images):
            raise ValueError(f"template has {len(slots)} image slots for {len(images)} images")
        self._pos = None
        if not images:
            return ids, None, 0
        px = self.proc(images=images, return_tensors="pt")
        grid = px["image_grid_thw"]
        feats = self.tower(px["pixel_values"].to(self.dev), grid.to(self.dev))
        m2 = self.tower.merge ** 2
        out, prev = [], 0
        for s, g in zip(slots, grid.tolist()):
            out += ids[prev:s] + [self.image_id] * (g[0] * g[1] * g[2] // m2)
            prev = s + 1
        out += ids[prev:]
        self._pos = positions_3d(out, self.image_id, grid.tolist(), self.tower.merge)
        return out, feats, len(images)

    def new_state(self, ids):
        st = self.target.new_state()
        if self._pos is not None:
            P, delta = self._pos
            for s_ in (st if isinstance(st, list) else [st]):          # TP: one state per card
                dev = next((v["rec"].device for v in s_.values() if isinstance(v, dict) and "rec" in v), self.dev)
                s_["img3"], s_["delta"] = P.to(dev), delta
        return st
