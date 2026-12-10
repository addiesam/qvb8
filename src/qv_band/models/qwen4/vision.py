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

from qv_band.engine.target_vision import TargetVision, split_media

IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"
VIDEO_SLOT = "<|vision_start|><|video_pad|><|vision_end|>"


def video_patches(frames, cfg):
    """RGB frames uint8 [T, H, W, 3] (T even) -> (pixel_values [t*h*w, 3*tp*p*p], grid (t, h, w)), the Qwen3-VL video
    processor's maths: one size for all frames from smart_resize with T*H*W within the pack's video size range
    (shortest_edge .. longest_edge pixels), sides multiples of patch*merge, mean / std 0.5, temporal patch 2."""
    import math
    import numpy as np
    import cv2
    T, H, W, _ = frames.shape
    ps, tp, mg = cfg["patch_size"], cfg["temporal_patch_size"], cfg["merge_size"]
    lo, hi = cfg["size"]["shortest_edge"], cfg["size"]["longest_edge"]
    f = ps * mg
    h, w = max(f, round(H / f) * f), max(f, round(W / f) * f)
    if T * h * w > hi:
        b = math.sqrt(T * H * W / hi)
        h, w = max(f, math.floor(H / b / f) * f), max(f, math.floor(W / b / f) * f)
    elif T * h * w < lo:
        b = math.sqrt(lo / (T * H * W))
        h, w = math.ceil(H * b / f) * f, math.ceil(W * b / f) * f
    x = np.stack([cv2.resize(fr, (w, h), interpolation=cv2.INTER_CUBIC) for fr in frames])
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float().div_(255).sub_(0.5).div_(0.5)        # [T, 3, h, w]
    gt, gh, gw = T // tp, h // ps, w // ps
    x = x.reshape(gt, tp, 3, gh // mg, mg, ps, gw // mg, mg, ps).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return x.reshape(gt * gh * gw, 3 * tp * ps * ps), (gt, gh, gw)


def frame_times(indices, fps, tp):
    """Timestamp of each temporal patch: the middle of its frames (processing_qwen4._calculate_timestamps)."""
    t = [i / fps for i in indices]
    return [(t[i] + t[i + tp - 1]) / 2 for i in range(0, len(t), tp)]


def positions_3d(ids, image_id, grids, merge):
    image_id = set(image_id) if isinstance(image_id, (set, tuple, list)) else {image_id}
    """Prompt token ids (placeholders expanded) + each image's grid (t, h, w in patches) -> ([3, L] positions, delta):
    delta = the next text token's position - its index."""
    out, pos, i, gi = [], 0, 0, 0
    L = len(ids)
    while i < L:
        if ids[i] in image_id:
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
            while j < L and ids[j] not in image_id:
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
        self.video_id = self.tok.convert_tokens_to_ids(VIDEO_PAD)
        self.media_ids = (self.video_id,)
        vp = os.path.join(pack, "video_preprocessor_config.json")
        self.vcfg = json.load(open(vp)) if os.path.exists(vp) else None
        self.dev = m0.device
        self._pos = None
        print(f"[vision] qwen4 tower: {len(self.tower.m.blocks)} blocks, exact bf16 from {pack} "
              f"({time.time() - t0:.1f}s)", flush=True)

    def prompt(self, messages, tools=None):
        msgs, media = split_media(messages)
        text = self.tok.apply_chat_template(msgs, tools=tools or None, add_generation_prompt=True, tokenize=False,
                                            enable_thinking=bool(getattr(self, "think", True)))
        self._pos = None
        if not media:
            return list(self.tok(text)["input_ids"]), None, 0
        m2 = self.tower.merge ** 2
        feats, grids, pieces = [], [], []          # pieces: the text between media slots, in prompt order
        rest = text
        for kind, obj in media:
            slot = "<|vision_start|><|image_pad|><|vision_end|>" if kind == "image" else VIDEO_SLOT
            k = rest.index(slot)
            pieces.append(rest[:k])
            rest = rest[k + len(slot):]
            if kind == "image":
                px = self.proc(images=[obj], return_tensors="pt")
                g = px["image_grid_thw"]
                feats.append(self.tower(px["pixel_values"].to(self.dev), g.to(self.dev)))
                t, h, w = (int(v) for v in g[0])
                grids.append((t, h, w))
                pieces.append(("<|vision_start|>", self.image_id, t * h * w // m2, "<|vision_end|>"))
            else:
                if self.vcfg is None:
                    raise ValueError("the pack has no video_preprocessor_config.json")
                frames, idx, fps = obj
                pv, (t, h, w) = video_patches(frames, self.vcfg)
                feats.append(self.tower(pv.to(self.dev), torch.tensor([[t, h, w]], device=self.dev)))
                for ts in frame_times(idx, fps, self.vcfg["temporal_patch_size"]):
                    grids.append((1, h, w))                # Qwen3-VL: every temporal patch is its own (1, h, w) image
                    pieces.append(f"<{ts:.1f} seconds>")
                    pieces.append(("<|vision_start|>", self.video_id, h * w // m2, "<|vision_end|>"))
        pieces.append(rest)
        out = []
        for p in pieces:
            if isinstance(p, str):
                if p:
                    out += self.tok(p, add_special_tokens=False)["input_ids"]
            else:
                out += self.tok(p[0], add_special_tokens=False)["input_ids"] + [p[1]] * p[2] \
                    + self.tok(p[3], add_special_tokens=False)["input_ids"]
        self._pos = positions_3d(out, {self.image_id, self.video_id}, grids, self.tower.merge)
        return out, torch.cat(feats, 0), len(media)

    def new_state(self, ids):
        st = self.target.new_state()
        if self._pos is not None:
            P, delta = self._pos
            for s_ in (st if isinstance(st, list) else [st]):          # TP: one state per card
                dev = next((v["rec"].device for v in s_.values() if isinstance(v, dict) and "rec" in v), self.dev)
                s_["img3"], s_["delta"] = P.to(dev), delta
        return st
