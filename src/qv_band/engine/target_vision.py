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
                elif p.get("type") in ("text", "input_text"):
                    parts.append({"type": "text", "text": p.get("text", "")})
            m = dict(m, content=parts)
        out.append(m)
    return out, images


class TargetVision:
    image_id: int = -1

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
        img_pos = torch.tensor([i for i, t in enumerate(ids) if t == self.image_id], dtype=torch.long)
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
