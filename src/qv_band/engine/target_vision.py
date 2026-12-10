"""Image chats for models that run their own forward (engine/adapter.BatchTarget): the server's image-chat contract
(ai_engine generation/vision.py adapter(): generate(messages, ...) -> dict), written once.

A model's vision class subclasses TargetVision and supplies prompt(messages, tools) -> (token ids with every image
placeholder expanded, image embeddings [image tokens, H] or None, image count) and image_id; new_state(ids) may attach
per-request facts to the state (e.g. 3-D rotary positions). The prompt runs through the target's forward in chunks, the
image embeddings replacing the placeholder tokens' (rows (state, ids, (positions in the chunk, features))); decoding runs
in a static slot (one CUDA graph per step) when one is free, with the target's own drafter.
"""
from __future__ import annotations

import time

import torch


def _load_image(part):
    import base64
    import io
    from PIL import Image
    src = part.get("image") if part.get("type") == "image" and part.get("image") else part.get("image_url")
    src = src.get("url") if isinstance(src, dict) else src
    if not isinstance(src, str):
        raise ValueError("image_url must be a data: URL or base64 string")
    if src.startswith(("http://", "https://", "file:")):             # no fetching, no file reads
        raise ValueError("only inline base64 / data: URL images are accepted")
    if src.startswith("data:"):
        src = src.split(",", 1)[1]
    return Image.open(io.BytesIO(base64.b64decode(src))).convert("RGB")


VIDEO_TYPES = ("video_url", "video", "input_video")
VIDEO_FPS = 2.0                                          # frames sampled per second (the Qwen3-VL video processor's default)


def _b64_media(part, key):
    import base64
    src = part.get(key) if isinstance(part.get(key), (str, dict)) else part.get(key + "_url")
    src = src.get("url") if isinstance(src, dict) else src
    if not isinstance(src, str):
        raise ValueError(f"{part.get('type')} must be a data: URL or base64 string")
    if src.startswith(("http://", "https://", "file:")):             # no fetching, no file reads
        raise ValueError("only inline base64 / data: URL media are accepted")
    if src.startswith("data:"):
        src = src.split(",", 1)[1]
    return base64.b64decode(src)


def _load_video(part, fps=VIDEO_FPS):
    """Inline video bytes -> (RGB frames uint8 [T, H, W, 3] numpy, source frame indices, source fps). Frames are sampled at
    `fps`, then padded to an even count (temporal patch 2) by repeating the last one. The bytes go through /dev/shm
    (OpenCV reads files only) and the file is removed at once."""
    import os
    import tempfile
    import cv2
    import numpy as np
    data = _b64_media(part, "video")
    fd, path = tempfile.mkstemp(suffix=".vid", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        cap = cv2.VideoCapture(path)
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        step = max(src_fps / fps, 1.0)
        frames, idx, nxt, i = [], [], 0.0, 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if i >= nxt:
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                idx.append(i)
                nxt += step
            i += 1
        cap.release()
    finally:
        os.unlink(path)
    if not frames:
        raise ValueError("the video has no readable frames")
    while len(frames) % 2:
        frames.append(frames[-1])
        idx.append(idx[-1])
    return np.stack(frames), idx, float(src_fps)


def split_media(messages):
    """OpenAI content lists -> (template messages with {"type": "image"} / {"type": "video"} parts,
    media in prompt order: ("image", PIL image) or ("video", (frames, indices, fps)))."""
    out, media = [], []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for p in c:
                if not isinstance(p, dict):
                    continue
                if p.get("type") in ("image_url", "image", "input_image"):
                    media.append(("image", _load_image(p)))
                    parts.append({"type": "image"})
                elif p.get("type") in VIDEO_TYPES:
                    media.append(("video", _load_video(p)))
                    parts.append({"type": "video"})
                elif p.get("type") in ("text", "input_text"):
                    parts.append({"type": "text", "text": p.get("text", "")})
            m = dict(m, content=parts)
        out.append(m)
    return out, media


def split_messages(messages):
    """OpenAI content lists -> (template messages with {"type": "image"} parts, PIL images in order)."""
    out, images = [], []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            parts = []
            for p in c:
                if not isinstance(p, dict):
                    continue
                if p.get("type") in ("image_url", "image", "input_image"):
                    images.append(_load_image(p))
                    parts.append({"type": "image"})
                elif p.get("type") in VIDEO_TYPES:
                    raise ValueError("this model takes no video input")
                elif p.get("type") in ("text", "input_text"):
                    parts.append({"type": "text", "text": p.get("text", "")})
            m = dict(m, content=parts)
        out.append(m)
    return out, images


class TargetVision:
    image_id: int = -1
    media_ids: tuple = ()                                 # extra placeholder ids whose rows take media features (video)

    def __init__(self, bundle):
        self.bundle = bundle
        self.target = bundle.model
        self.tok = bundle.tok

    def prompt(self, messages, tools=None):
        raise NotImplementedError

    def new_state(self, ids):
        return self.target.new_state()

    @staticmethod
    def _sample(lg, temperature, top_k, top_p) -> int:
        if not temperature or temperature <= 0:
            return int(lg.argmax())
        lg = lg / temperature
        if top_k and 0 < top_k < lg.numel():
            v, _ = torch.topk(lg, int(top_k))
            lg = torch.where(lg < v[-1], torch.full_like(lg, float("-inf")), lg)
        p = torch.softmax(lg, -1)
        if top_p and 0 < top_p < 1:
            sp, si = torch.sort(p, descending=True)
            keep = sp.cumsum(-1) - sp < top_p
            p = torch.zeros_like(p).scatter_(0, si[keep], sp[keep])
        return int(torch.multinomial(p / p.sum(), 1))

    @torch.no_grad()
    def generate(self, messages, *, tools=None, think=False, max_new=1024, temperature=0.0, top_k=20, top_p=0.95,
                 on_token=None, should_stop=None, on_progress=None, prefill_chunk=None) -> dict:
        t0 = time.time()
        self.think = think                                 # the request's reasoning switch, for prompt()
        ids, feats, n_img = self.prompt(messages, tools)
        t_vis = time.time() - t0
        tgt = self.target
        st = self.new_state(ids)
        mids = {self.image_id, *self.media_ids}
        img_pos = torch.tensor([i for i, t in enumerate(ids) if t in mids], dtype=torch.long)
        chunk = int(prefill_chunk) if prefill_chunk and int(prefill_chunk) > 0 else len(ids)
        stopped, lg = False, None
        for i in range(0, len(ids), chunk):
            j = min(i + chunk, len(ids))
            sel = (img_pos >= i) & (img_pos < j)
            extra = None
            if feats is not None and bool(sel.any()):
                k0 = int((img_pos < i).sum())
                extra = (img_pos[sel] - i, feats[k0:k0 + int(sel.sum())])
            lg = tgt.forward([(st, ids[i:j], extra)] if extra is not None else [(st, ids[i:j])])[0]
            if on_progress is not None:
                on_progress()
            if should_stop is not None and should_stop():
                stopped = True
                break
        t_prefill = time.time() - t0
        out = []
        stop_ids = set(getattr(tgt, "stop_ids", ()) or ())
        from qv_band.engine.static_decode import SlotDecode
        dec = SlotDecode(tgt, st, len(ids) + max_new,           # a static slot (one CUDA graph per step) when free;
                         speculative=True)                      # the target's own drafter (engine/spec.py)
        try:
            out, stopped = self._decode(dec, lg, out, stopped, stop_ids, max_new, temperature, top_k, top_p,
                                        on_token, should_stop)
        finally:
            dec.close()
        dt = time.time() - t0
        return {"text": self.tok.decode(out), "prompt_tokens": len(ids), "completion_tokens": len(out),
                "seconds": round(dt, 2), "images": n_img, "stopped": stopped,
                "timings": _timings(t_vis, t_prefill - t_vis, len(ids), dt - t_prefill, len(out))}

    def _decode(self, dec, lg, out, stopped, stop_ids, max_new, temperature, top_k, top_p, on_token, should_stop):
        pending = [self._sample(lg.float(), temperature, top_k, top_p)]
        while not stopped and len(out) < max_new:
            nxt = pending.pop(0)
            if nxt in stop_ids:
                break
            out.append(nxt)
            if on_token is not None:
                on_token(nxt)
            if should_stop is not None and should_stop():
                stopped = True
                break
            if len(out) >= max_new:
                break
            if not pending:                               # speculative: several tokens per step
                pending = (dec.spec(nxt, (temperature, top_k, top_p)) if dec.speculative
                           else [self._sample(dec(nxt).float(), temperature, top_k, top_p)])
        return out, stopped


def _timings(t_vis, t_pf, n_prompt, t_dec, n_out) -> dict:
    """llm_server's per-request timings shape (+ vision_ms)."""
    t = {"prompt_n": n_prompt, "predicted_n": n_out, "vision_ms": round(t_vis * 1e3, 1)}
    if t_pf > 0:
        t.update(prefill_n=n_prompt, prefill_ms=round(t_pf * 1e3, 1), prefill_tok_s=round(n_prompt / t_pf, 1))
    if n_out and t_dec > 0:
        t.update(decode_ms=round(t_dec * 1e3, 1), decode_tok_s=round(n_out / t_dec, 2))
    return t
