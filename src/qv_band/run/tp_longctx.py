"""Long-context prefill for TP, layer by layer (framework level).

Chunk-major prefill (every chunk through all layers) must re-read all earlier KV for every chunk; with KV offloaded to
host RAM that is O(n^2) PCIe traffic (108k tokens: ~650 s on the V100 pair). Layer-major prefill runs ONE layer over the
whole prompt, then the next:

  * attention layer: this card's share of that layer's KV for the whole sequence lives in VRAM only while the layer
    runs (108k x 2 heads x 256 x fp16 x (k, v) = 220 MB), so attention is GPU-local; then the KV goes to the decoder's
    hot window (newest positions) and to pinned host RAM (older ones) ONCE -- O(n) traffic;
  * recurrent layer (Gated DeltaNet, Mamba-like): the family's chunked kernel carries its state across chunks;
  * hidden states of the prompt stay in VRAM between layers (n x hidden fp16).

Everything model-specific is behind FamilyAdapter (which modules make a layer, how q/k/v/rope are formed), which a
model's ModelAdapter returns from tp_longctx() (Qwen: models/qwen/longctx.py); the loop, the attention, the KV
placement, the prefix checkpoints and the drafter hand-off are generic. A family without one prefills chunk by chunk.

The TP split is untouched: each card runs the same loop on its own share (heads / MLP columns); the row-parallel
outputs all-reduce inside the modules, so the cards stay in step.
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import os
import time

import torch


# ---------------------------------------------------------------------------------------------- family adapters
class FamilyAdapter:
    """What the layer-major prefill needs from a model family. One instance per loaded model."""

    def __init__(self, model):
        self.model = model

    def norm_classes(self):
        """(RMSNorm classes, gated RMSNorm classes) of the family, for the row-deterministic norm kernel (none: kept)."""
        return (), ()

    def mlp_classes(self):
        """The gated-MLP classes of the family (down(silu(gate) * up)), for the fused SwiGLU (none: kept)."""
        return ()

    # attention maths a family may override (the base: rotate-half rope on the first cos.shape[-1] dims, the rest passed
    # through -- the HF convention; the decoders take it from here, never from a model's module)
    @staticmethod
    def apply_rope(q, k, cos, sin):
        return qdev.HW.rope_qk(q, k, cos, sin)

    # structure
    def layers(self):                          # list of decoder layers
        raise NotImplementedError

    def kind(self, i) -> str:                  # "attn" or "recurrent"
        raise NotImplementedError

    # pieces of one layer (h: [1, T, hidden])
    def norm_in(self, i, h):
        raise NotImplementedError

    def recurrent(self, i, x, cache):          # recurrent mixer, state carried in `cache` across chunks
        raise NotImplementedError

    def qkv(self, i, x, pos):                  # -> q [1, Hq, T, hd] (roped), k, v [1, nkv, T, hd], extra (e.g. gate)
        raise NotImplementedError

    def attn_out(self, i, o, extra):           # o [1, T, Hq * hd] -> mixer output [1, T, hidden]
        raise NotImplementedError

    def scale(self, i) -> float:
        raise NotImplementedError

    def ffn(self, i, h):                       # h + post-norm MLP / MoE (residual included)
        raise NotImplementedError

    # ends
    def embed(self, ids):                      # list[int] -> [1, T, hidden] on the model's device
        raise NotImplementedError

    def logits(self, h_last):                  # [1, 1, hidden] -> [vocab]
        raise NotImplementedError

    def new_cache(self):                       # state container for the recurrent layers
        return None


def family_of(model, device) -> FamilyAdapter:
    """The model's family adapter, or the base one (its generic maths) for a model whose adapter brings none."""
    return adapter_for(model, device) or FamilyAdapter(model)


def adapter_for(model, device) -> FamilyAdapter | None:
    """The layer-major pieces of this model, from its ModelAdapter (tp_longctx); None = the family has none."""
    from qv_band.engine.adapter import find_adapter
    ad = getattr(model, "_qv_adapter", None) or find_adapter(model.config)
    return ad.tp_longctx(model, device) if ad is not None else None


# ---------------------------------------------------------------------------------------------- generic pieces
def _attn_lse(q, k, v, scale, mask=None):
    """q [1, Hq, T, hd] over k, v [1, nkv, L, hd] (GQA, query heads grouped per kv head); fp32 softmax.
    Returns normalised o [1, Hq, T, hd] fp32 and lse [1, Hq, T]."""
    _, hq, T, hd = q.shape
    nkv = k.shape[1]
    g = hq // nkv
    s = torch.matmul(q[0].reshape(nkv, g * T, hd), k[0].transpose(-1, -2)).float() * scale
    if mask is not None:
        s = s.view(nkv, g, T, -1).masked_fill(~mask, float("-inf")).view(nkv, g * T, -1)
    mx = s.amax(-1, keepdim=True).clamp(min=-1e30)
    p = torch.exp(s - mx)
    l = p.sum(-1, keepdim=True)
    o = torch.matmul(p, v[0].float()) / l
    return o.view(1, hq, T, hd), (mx + torch.log(l)).squeeze(-1).view(1, hq, T)


def _merge(o1, l1, o2, l2):
    l = torch.logaddexp(l1, l2)
    return o1 * torch.exp(l1 - l)[..., None] + o2 * torch.exp(l2 - l)[..., None], l


def causal_attention(q, K, V, p0, scale, kv_block=4096):
    """Queries at absolute positions p0 .. p0+T-1 over K, V [1, nkv, >= p0+T, hd] (all earlier positions in VRAM)."""
    T = q.shape[2]
    end = p0 + T
    qpos = torch.arange(p0, end, device=q.device)
    o = l = None
    for a in range(0, end, kv_block):
        b = min(end, a + kv_block)
        mask = None
        if b > p0:                                   # the block reaches the queries: causal mask
            mask = torch.arange(a, b, device=q.device)[None, :] <= qpos[:, None]
        o_, l_ = _attn_lse(q, K[:, :, a:b], V[:, :, a:b], scale, mask)
        o, l = (o_, l_) if o is None else _merge(o, l, o_, l_)
    return o


# ---------------------------------------------------------------------------------------------- the prefill
@torch.no_grad()
def prefill_layer_major(dec, ids, drafter=None, chunk=None):
    """Prefill `ids` into a StaticDecoder `dec` (tp_graph) with KV offload, one layer at a time.

    Prefix cache (dec.prefix): KV of [0, start) is already in the decoder (hot window + host RAM); recurrent layers
    restart from a checkpoint at `start`. Checkpoints of every recurrent layer are taken at grid points and at the
    prompt end (per layer, as each layer passes them). Returns the first generated token (greedy)."""
    chunk = chunk or dec.prefill_chunk                # --prefill-chunk (TPOptions), the same on every rank
    from qv_band.layers.bind import kernels
    from qv_band.run.tp_graph import QKV_BLOCK
    ad = getattr(dec, "adapter", None)
    if ad is None:
        ad = dec.adapter = adapter_for(dec.model, dec.dev)
    caps, pc, dev = list(dec.caps), getattr(dec, "prefix", None), dec.dev
    n = len(ids)
    store = _shared_store(dec) if pc is not None else None
    if store is not None:
        _restore_shared(dec, pc, ids, store, drafter)
    start = pc.best(ids) if pc is not None else 0
    cache = ad.new_cache()
    if start > 0:
        ck = pc.ckpt[start]
        for i in range(len(ad.layers())):
            if ad.kind(i) == "recurrent":
                ad.seed_rec_state(cache, i, ck["conv"][i].to(dev), ck["rec"][i].to(dev))
        for k in [k for k in pc.ckpt if k > start]:
            del pc.ckpt[k]
        if drafter is not None:
            if ck.get("draft") is not None:
                drafter.import_state(ck["draft"])
            elif hasattr(drafter, "_reset_state"):
                drafter._reset_state()
        dec.truncate(start)
    else:
        dec.reset()
        if pc is not None:
            pc.ckpt.clear()
        if drafter is not None and hasattr(drafter, "_reset_state"):
            drafter._reset_state()
    dec.state_wide.zero_()
    old_base = dec.base
    N = n - start
    # hidden states of the new tokens, in VRAM between layers
    # the prompt's hidden states between layers: with KV offload (a card that is full) in pinned host RAM, one chunk on the
    # card at a time (100k tokens x 5120 x fp16 = 1 GB that a 16 GB card running the 27B alone does not have)
    h_all = torch.empty(1, N, dec.h_in.shape[-1], dtype=dec.h_in.dtype, device="cpu", pin_memory=True) if dec.offload \
        else torch.empty(1, N, dec.h_in.shape[-1], dtype=dec.h_in.dtype, device=dev)
    for a in range(0, N, chunk):
        h_all[:, a:a + chunk].copy_(ad.embed(ids[start + a:start + min(N, a + chunk)]))
    pos_all = torch.arange(start, n, device=dev)
    # the drafter only keeps a sliding window of context: its features are kept for the last `fw` positions only
    fw = min(N, int(os.environ.get("QV_DRAFT_CTX", "0") or 0) or 4096)     # the drafter's context window (dflash_draft)
    feats = torch.empty(fw, len(caps) * h_all.shape[-1], dtype=h_all.dtype, device=dev) if (drafter and caps) else None
    grid = pc.grid if pc is not None else 0
    ck_points = sorted({p for p in range(start + 1, n + 1) if grid and p % grid == 0} | {n} |
                       ({n - 1} if n - 1 > start else set()) |
                       {m for m in pc.marks if start < m < n}) if pc is not None else []
    W = dec.W
    B = QKV_BLOCK
    # whole qvb8 blocks; never below the old base (host RAM already holds [0, old_base): no position in both places)
    new_base = max(old_base, max(0, n - W // 2) // B * B) if dec.offload else 0
    if not dec.offload:
        assert n <= W, f"prompt of {n} tokens exceeds the KV buffer {W}"

    for i in range(len(ad.layers())):
        if ad.kind(i) == "attn":
            st = dec.state[i]
            kv = st[1]                                     # qvb8 hot window (engine/static_decode.StaticQKV)
            nkv, hd = kv.kt.shape[1], kv.kt.shape[3]
            K = torch.empty(1, nkv, n, hd, dtype=kv.kt.dtype, device=dev)
            V = torch.empty_like(K)
            if start > 0:                                  # earlier positions: host [0, old_base) + hot window
                cold = min(start, old_base)
                if cold > 0:
                    dec.cold_store().read_into(i, K, V, cold)
                if start > old_base:
                    hk, hv = dec.hot_read(i, start - old_base)
                    K[:, :, old_base:start].copy_(hk)
                    V[:, :, old_base:start].copy_(hv)
                    del hk, hv
            for a in range(0, N, chunk):
                b = min(N, a + chunk)
                h = h_all[:, a:b].to(dev, non_blocking=True)
                x = ad.norm_in(i, h)
                q, k, v, extra = ad.qkv(i, x, pos_all[a:b])
                K[:, :, start + a:start + b].copy_(k)
                V[:, :, start + a:start + b].copy_(v)
                # causal attention on the stripe kernels (backends/cuda/sel_ids_attn): the state of the chunk's queries
                # only, never a [chunk, context] score matrix (SDPA with a mask built one on the V100: OOM at ~100k)
                o = kernels("TP long-context prefill", ["attn.causal_stripe"], q.dtype).causal_stripe(
                    q[0].transpose(0, 1), K[0].transpose(0, 1), V[0].transpose(0, 1), pos_all[a:b], ad.scale(i))
                o = o.reshape(1, b - a, -1)
                h = h + ad.attn_out(i, o, extra)
                h_all[:, a:b].copy_(ad.ffn(i, h))
            # place the KV: [new_base, n) in the hot window, [old_base, new_base) to host RAM. Blocks the hot window
            # already holds (below `start`) move as they are; only new positions are encoded -- nothing rounded twice
            keep = max(0, start - old_base)
            if new_base > old_base:
                hot = st[1]
                mv = min(max(0, min(start, new_base) - old_base) // B, int(hot.nc[0]))
                if mv:
                    dec.cold_store().append_wires(i, *hot.drop_front(mv))
                a0 = old_base + mv * B
                if new_base > a0:
                    dec.cold_store().append(i, K[0, :, a0:new_base], V[0, :, a0:new_base])
                keep = max(0, start - new_base) if a0 == new_base else 0
            dec.hot_load(i, K[:, :, new_base:n], V[:, :, new_base:n], keep=keep)
            del K, V
        else:
            a = 0
            while a < N:
                b = min(N, a + chunk)
                for p in ck_points:                         # chunks end exactly on checkpoint positions
                    if start + a < p < start + b:
                        b = p - start
                        break
                h = h_all[:, a:b].to(dev, non_blocking=True)
                h = h + ad.recurrent(i, ad.norm_in(i, h), cache)
                h_all[:, a:b].copy_(ad.ffn(i, h))
                if (start + b) in ck_points:
                    conv, rec = ad.rec_state(cache, i)
                    _ckpt(pc, start + b, i, conv, rec)
                a = b
        if feats is not None and i in caps:
            c = caps.index(i)
            H = h_all.shape[-1]
            feats[:, c * H:(c + 1) * H].copy_(h_all[0, N - fw:].to(dev))
    from qv_band.run.tp_graph import _first
    tok = _first(dec, ad.logits(h_all[:, -1:].to(dev)))
    if feats is not None:
        drafter.observe_features(n - fw, feats)
    # recurrent states into the decoder's graph buffers
    for i in range(len(ad.layers())):
        if ad.kind(i) == "recurrent":
            conv, rec = ad.rec_state(cache, i)
            st = dec.state[i]
            cv, _, hn, hist = st[1:]
            k = cv.shape[-1]
            hn[:, :, 1:1 + k].copy_(conv)
            hist[0].copy_(rec[0].float())
    del cache, h_all
    if pc is not None and n in pc.ckpt and drafter is not None:
        pc.ckpt[n]["draft"] = drafter.export_state()
    if pc is not None:
        while len(pc.ckpt) > pc.max_ckpt:
            del pc.ckpt[min(k for k in pc.ckpt if k != max(pc.ckpt))]
        pc.ids = list(ids)
    dec.base = new_base if dec.offload else 0
    dec.base_t.fill_(dec.base)
    dec.pos.fill_(n - 1)
    dec.commit_seeded()                                  # the prompt's state, seeded above
    dec.prefill_start = start
    if store is not None:                    # (after the base moved: the export reads host part + hot window) the
        # prompt's end, its newest grid checkpoint and the turn marks (a follow-up prompt usually differs before the
        # end: the chat template closes the turn)
        ids = list(ids)
        grid = sorted((q for q in pc.ckpt if start < q < n and q % pc.grid == 0), reverse=True)[:1]
        memo = {}                            # the saves below share their whole hot chunks (one copy in the pool)
        for p in [n] + grid + sorted(q for q in pc.marks if q in pc.ckpt and start < q < n):
            if p < QKV_BLOCK:                # nothing worth restoring
                continue
            try:
                store.put(ids[:p], dec.export_prefix(p, pc.ckpt[p], memo), None, False, dtype=dec.h_in.dtype)
            except Exception as e:           # the pool is a cache: one process (no TP group), the request goes on
                print(f"[tp] prefix of {p} tokens not saved to the shared pool ({type(e).__name__}: {e})", flush=True)
    qdev.synchronize(dev)
    return tok


_RANK_STORE = False                                       # False: not decided yet; None: no pool


def _shared_store(dec):
    """The machine's shared prefix pool (--prefix-store shared): rank 0 (or a single process) uses the server's pool;
    with Tensor Parallel every other rank keeps its own share in a pool of its own next to it (<name>_r<rank>). Only
    rank 0 knows the pool's name and fingerprint (the server sets them), so it sends them to the other ranks once: every
    rank has a pool, or none has. The ranks agree on what to restore (_agree_len)."""
    global _RANK_STORE
    if _RANK_STORE is not False:
        return _RANK_STORE
    from qv_band.decode.shared_prefix import SharedPrefixStore, store_from_env
    tp = getattr(dec, "tp", None)
    if tp is None or tp.world <= 1:
        _RANK_STORE = store_from_env()
        return _RANK_STORE
    st = store_from_env() if tp.rank == 0 else None
    msg = torch.zeros(1024, dtype=torch.uint8, device=dec.dev)
    if tp.rank == 0 and st is not None:
        b = "\n".join([st.tag, st.config, str(st.size)]).encode()
        msg[:len(b)] = torch.tensor(list(b), dtype=torch.uint8)
    tp.broadcast(msg, 0)
    text = bytes(msg.cpu().tolist()).rstrip(b"\0").decode()
    if tp.rank == 0 or not text:
        _RANK_STORE = st
    else:
        tag, config, size = text.split("\n")
        _RANK_STORE = SharedPrefixStore(f"{tag}_r{tp.rank}", int(size), config)
    return _RANK_STORE


def _agree_len(dec, have: set) -> int:
    """The longest prefix length every rank holds (0: none). One rank alone: the longest it holds."""
    tp = getattr(dec, "tp", None)
    if tp is None or tp.world <= 1:
        return max(have, default=0)
    cur = max(have, default=0)
    while True:
        v = torch.zeros(tp.world, dtype=torch.float64, device=dec.dev)
        v[tp.rank] = max((x for x in have if x <= cur), default=0)
        cur = int(tp.all_reduce(v).min())
        if cur == 0:
            return 0
        ok = torch.zeros(tp.world, dtype=torch.float64, device=dec.dev)
        ok[tp.rank] = float(cur in have)
        if int(tp.all_reduce(ok).sum()) == tp.world:
            return cur
        cur -= 1


def _restore_shared(dec, pc, ids, store, drafter):
    """A prompt whose longest saved prefix in the pool is longer than this decoder's own: that prefix into the decoder
    (another server on this machine, or an earlier life of this one, computed it)."""
    own = pc.best(ids)
    found = {}
    for e in store.entries():
        t = e["tokens"]
        if own < len(t) < len(ids) and ids[:len(t)] == t:
            found.setdefault(len(t), e)
    n = _agree_len(dec, set(found))                   # every rank takes part, with or without candidates
    if n == 0:
        return
    best = found[n]
    got = store.get(best["key"], dec.dev, dec.h_in.dtype)
    if _agree_len(dec, {1} if got is not None else set()) != 1:      # every rank has its share (none evicted meanwhile)
        if got is not None:
            store.release(got[2])
        return
    tree, _, bids = got
    try:
        dec.import_prefix(tree, pc)
        pc.ids = list(best["tokens"])
    finally:
        store.release(bids)
    print(f"[tp] prefix of {len(best['tokens'])} tokens from the shared pool", flush=True)


def _ckpt(pc, p, i, conv, rec):
    if pc is None:
        return
    c = pc.ckpt.setdefault(p, {"conv": {}, "rec": {}, "draft": None})
    for name, t in (("conv", conv), ("rec", rec.float())):
        hbuf = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
        hbuf.copy_(t)
        c[name][i] = hbuf
