"""What the servers need from a decode run, whatever engine runs it: request id of the log lines, streaming
detokeniser, text decode that keeps the reasoning / tool tags, prefix-reuse constants, memory accounting helpers."""
from __future__ import annotations

import contextvars
import os

import torch

REQ_ID: contextvars.ContextVar[int] = contextvars.ContextVar("_REQ_ID", default=0)

HEARTBEAT_INTERVAL_S = 10.0

_THINK_TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")

def decode_text(tok, ids) -> str:
    """tok.decode(ids, skip_special_tokens=True) that KEEPS the reasoning and tool-call tags. A tokenizer that marks <think> / </think>
    as special tokens (Qwen4) would otherwise lose them, and the server could no longer split reasoning from the answer."""
    keep = getattr(tok, "_qv_think_ids", None)
    if keep is None:
        keep = {}
        try:
            for t in _THINK_TAGS:
                i = tok.convert_tokens_to_ids(t)
                at = getattr(tok, "added_tokens_decoder", {}).get(i) if isinstance(i, int) else None
                if at is not None and getattr(at, "special", False):                # only what skip_special_tokens would drop
                    keep[i] = t
        except Exception:
            keep = {}
        try:
            tok._qv_think_ids = keep
        except Exception:
            pass
    ids = list(ids)
    if not keep or not any(i in keep for i in ids):
        return tok.decode(ids, skip_special_tokens=True)
    out, seg = [], []
    for i in ids:
        if i in keep:
            out.append(tok.decode(seg, skip_special_tokens=True) if seg else "")
            out.append(keep[i]); seg = []
        else:
            seg.append(i)
    out.append(tok.decode(seg, skip_special_tokens=True) if seg else "")
    return "".join(out)

class IncStreamer:
    """Incremental detokeniser for stream=True. The naive approach does
    `tok.decode(out_ids)` EVERY step and prints the new suffix -- O(seq)
    tokenizer work per token, O(seq^2) over a generation, which is why a
    200-token reply visibly slows from ~3 tok/s to <1 as it grows. This
    keeps a small pending-id cache (HF TextIteratorStreamer's trick, also
    how llama.cpp's server streams): decode ONLY the cache, emit the
    newly-stable prefix, and flush the cache once a token clearly ends a
    word/codepoint so the cache never grows. Cost per token is O(1).

    "clearly ends a word" = the decoded cache ends in an ASCII space or a
    CJK char (which is always its own word) and not in U+FFFD (a
    half-emitted multi-byte codepoint a later token will complete).

    Module-level (not nested inside speculative_generate) so
    ContinuousBatchEngine and any other caller streaming MULTIPLE
    independent token sequences at once (llm_apps/serve.py's batch
    scheduler: one instance per request/slot, since each has its own
    pending-id cache) can reuse the exact same, already-tested
    incremental-decode logic instead of a hand-rolled duplicate.
    """
    def __init__(self, tok):
        self._tok = tok
        self._cache: list[int] = []
        self._printed = 0            # chars of decode(self._cache) emitted

    @staticmethod
    def _flushable(text: str) -> bool:
        if not text or text.endswith("�"):
            return False
        last = text[-1]
        return last == " " or ord(last) > 0x2000   # space or CJK/full-width

    def feed(self, new_ids: list[int]) -> str:
        if not new_ids:
            return ""
        self._cache.extend(new_ids)
        text = decode_text(self._tok, self._cache)
        if text.endswith("�"):
            emit = text[self._printed:-1]          # hold the dangling half
            self._printed = len(text) - 1
            return emit
        emit = text[self._printed:]
        if self._flushable(text):
            self._cache = []
            self._printed = 0
        else:
            self._printed = len(text)
        return emit

    def finish(self) -> str:
        if not self._cache:
            return ""
        text = decode_text(self._tok, self._cache)
        return text[self._printed:]                # emit whatever is held

_MEM_SEEN: set | None = None

def mem_groups() -> str:
    """QV_MEM_DEBUG=2: the largest live CUDA tensor groups. =3: only storages new since the previous call
    (the first call, made when the server is ready, sets the baseline)."""
    global _MEM_SEEN
    import collections
    import gc
    agg, seen = collections.Counter(), set()
    new_only = os.environ.get("QV_MEM_DEBUG") == "3"
    for o in gc.get_objects():
        try:
            if isinstance(o, torch.Tensor) and o.is_cuda and o.device.index == 0:
                st = o.untyped_storage()
                p = st.data_ptr()
                if p in seen or (new_only and _MEM_SEEN is not None and p in _MEM_SEEN):
                    seen.add(p)
                    continue
                seen.add(p)
                agg[(tuple(o.shape), str(o.dtype))] += st.nbytes()
        except Exception:                          # noqa: BLE001
            pass
    first = new_only and _MEM_SEEN is None
    _MEM_SEEN = seen
    if first:
        return "baseline set"
    return (("new: " if new_only else "top: ") + f"{sum(agg.values())/1e6:.0f}MB in {len(agg)} groups; "
            + "; ".join(f"{k[0]} {k[1][6:]} {v/1e6:.0f}MB" for k, v in agg.most_common(12)))

PREFIX_MIN = 1024          # a shorter prompt is cheaper to prefill than to match

PREFIX_TAIL = 16           # tokens kept out of the checkpoint (see above)

def bytes_of(obj, seen: set) -> int:
    """Device bytes held by the tensors reachable from `obj` (lists, tuples, dicts and the attributes of
    transformers / qv_band objects), each storage once. Containers are visited once too, so objects
    that refer to each other (cache segments, layers) cannot recurse forever."""
    if isinstance(obj, torch.Tensor):
        key = obj.untyped_storage().data_ptr() if obj.is_cuda else id(obj)
        if key in seen:
            return 0
        seen.add(key)
        return obj.untyped_storage().nbytes() if obj.is_cuda else 0
    if isinstance(obj, (int, float, str, bytes, bool, type(None))):
        return 0
    if ("obj", id(obj)) in seen:
        return 0
    seen.add(("obj", id(obj)))
    if isinstance(obj, dict):
        return sum(bytes_of(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(bytes_of(v, seen) for v in obj)
    if type(obj).__module__.split(".")[0] in ("transformers", "qv_band") and hasattr(obj, "__dict__"):
        return bytes_of(list(vars(obj).values()), seen)       # a cache object and its layers
    return 0

PREFIX_CKPT_EVERY = int(os.environ.get("QV_PREFIX_CKPT_EVERY", "0") or 0)   # 0 = the default below

def ckpt_every_for(prefill_chunk: int) -> int:
    """The checkpoint grid for a prefill chunk: --prefix-checkpoint-every if given (must be a multiple of the chunk:
    checkpoints sit on chunk boundaries), else the smallest multiple of the chunk >= 8192 (8192 for 1024-token chunks,
    12288 for the the dev GPU launchers' 12288). Raises ValueError for a given value that is not a multiple."""
    if PREFIX_CKPT_EVERY:
        if PREFIX_CKPT_EVERY % prefill_chunk:
            raise ValueError(f"--prefix-checkpoint-every {PREFIX_CKPT_EVERY} must be a multiple of --prefill-chunk "
                             f"{prefill_chunk}: checkpoints sit on chunk boundaries")
        return PREFIX_CKPT_EVERY
    return -(-8192 // prefill_chunk) * prefill_chunk
