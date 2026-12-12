"""DeepONet drafter for qv_band's speculative harness (same contract as qv_band.decode.dflash_draft.DFlashDrafter).

The harness hands the drafter the outputs of `capture_layers` for every committed position (observe_features), tells it
about every emitted token (append), and asks for up to k draft tokens after the last one (propose). The target verifies
every draft token; by default drafts are POINT-MASS (token ids only), so a draft token is accepted with exactly the
target's own probability of it and rejected tokens are resampled from the target's own residual -- the drafter can
change speed, never what is generated.

Per-step cost does not depend on context length: only the last W (+ far) feature rows are kept.

Performance features (all on by default, see EngineConfig):
  * reduced draft vocabulary: a small dense sub-head over the top-N tokens of real output instead of the full head;
  * one CUDA graph per draft (body + sub-head + confidence schedule), one device->host copy per draft;
  * confidence-scheduled draft length: propose only the prefix whose running product of top-probabilities >= surv;
  * prefetch: the next draft is launched as soon as its inputs exist (features up to the last token + the token itself),
    i.e. right after the harness commits a step, so it runs on the GPU while the harness does its CPU work.

Checkpoints: a draft DIRECTORY (config.json + model.safetensors [+ vocab.safetensors]), a FAMILY
directory (format deeponet-drafter/family-1: one core, one adapter + draft vocabulary per target, chosen by the target's
hidden size, layers and vocabulary), or a legacy training checkpoint (drafter.pt, or a run dir holding one).

The target: an HF module stack (embedding, lm_head, config), or any target whose adapter gives a DRAFT VIEW
(target.draft_view(), engine/adapter.py): hidden_size, n_layers, vocab_size, device, embed(ids), head(x),
features(raw rows) -> [T, len(capture_layers) * hidden_size], and for a "table"-keyed drafter table_dim, ctx_len, eos,
table_rows(hist [B, ctx_len + 1]) -> [B, table_dim] (the target's frozen n-gram rows of the next input token).
"""
from __future__ import annotations
from qv_band.backends import device as qdev

import copy
import json
import os
from dataclasses import asdict, dataclass, fields

import torch

from .general import ModelDrafter
from .model import DeepONetDrafter

DEFAULT_VOCAB = os.environ.get("DEEPONET_DEFAULT_VOCAB", "")   # legacy drafter.pt checkpoints only (DEEPONET_VOCAB wins)


@dataclass
class EngineConfig:
    surv: float = 0.3          # confidence schedule: keep the prefix with prod(top-prob) >= surv (0 = always the full block)
    min_acc: float = 0.15      # back-off: EMA(accepted/proposed) below this pauses drafting (one probe step in `probe`)
    mid_acc: float = 0.30      # EMA below this: at most 3 draft tokens
    probe: int = 8
    graph: bool = True         # replay each draft as one CUDA graph
    prefetch: bool = False     # launch the next draft early (measured: no gain on the dev GPU 0.8B, kept as an option)
    sample_draft: bool = False # True: sampled drafts + their distributions (speculative sampling); False: point-mass

    @classmethod
    def resolve(cls, base: dict | None = None) -> "EngineConfig":
        """Defaults, then the draft dir's config.json "engine" section, then DEEPONET_<FIELD> environment variables."""
        names = {f.name for f in fields(cls)}
        c = cls(**{k: v for k, v in (base or {}).items() if k in names})
        for name in names:
            v = os.environ.get("DEEPONET_" + name.upper())
            if v is None:
                continue
            cur = getattr(c, name)
            setattr(c, name, v.strip().lower() in ("1", "true", "yes", "on") if isinstance(cur, bool) else type(cur)(v))
        return c


def _family(meta: dict, state: dict, vocab: dict, dims) -> tuple:
    """A family folder (format deeponet-drafter/family-1: one shared core, one adapter and draft vocabulary per target):
    the entry whose (hidden size, layers, vocabulary) equal `dims`, in the single-target layout the engine reads."""
    models = meta["models"]
    if dims is None:
        raise ValueError("this DeepONet drafter folder serves several targets: the target's (hidden size, layers, "
                         "vocabulary) are needed to choose its adapter")
    hit = [(n, e) for n, e in models.items()
           if (e["hidden_size"], e["num_hidden_layers"], e["vocab_size"]) == tuple(int(x) for x in dims)]
    if not hit:
        known = "; ".join(f"{n} (hidden {e['hidden_size']}, {e['num_hidden_layers']} layers, vocabulary "
                          f"{e['vocab_size']})" for n, e in models.items())
        raise ValueError(f"DeepONet drafter {meta.get('name', 'family')}: no adapter for a target with hidden "
                         f"{dims[0]}, {dims[1]} layers, vocabulary {dims[2]}; it serves: {known}")
    name, e = hit[0]
    pre = e["adapter_prefix"]
    one = {k: v for k, v in state.items() if k.startswith("core.")}
    one.update({"adapter." + k[len(pre):]: v for k, v in state.items() if k.startswith(pre)})
    meta = {k: v for k, v in meta.items() if k != "models"}
    meta.update(capture_layers=list(e["capture_layers"]), n_far=0, far=[], target=name)
    print(f"DeepONet drafter: family {meta.get('name', '?')} -> adapter {name}, layers {meta['capture_layers']}",
          flush=True)
    return meta, one, (vocab or {}).get(name)


def load_checkpoint(path: str, dims=None):
    """-> (meta, state_dict, vocab_ids or None). See the module docstring for the accepted layouts.
    dims: (hidden size, layers, vocabulary) of the target; a family folder chooses its adapter by them."""
    if os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json")):
        from safetensors.torch import load_file
        meta = json.load(open(os.path.join(path, "config.json")))
        state = load_file(os.path.join(path, "model.safetensors"))
        vf = os.path.join(path, "vocab.safetensors")
        vocab = load_file(vf) if os.path.isfile(vf) else None
        if meta.get("models"):
            return _family(meta, state, vocab, dims)
        return meta, state, None if vocab is None else vocab["ids"]
    pt = os.path.join(path, "drafter.pt") if os.path.isdir(path) else path
    if not os.path.isfile(pt):
        raise FileNotFoundError(f"no DeepONet drafter at {path!r} (want a draft dir with config.json, or drafter.pt)")
    ck = torch.load(pt, map_location="cpu", weights_only=True)
    a = ck["args"]
    meta = {"format": "deeponet-drafter/legacy", "K": a["K"], "W": a["W"], "capture_layers": list(ck["layers"]),
            "n_far": a.get("n_far", 0), "far": list(a.get("FAR", [])), "d": 1024, "hid": 2048, "n_branch": 2, "n_refine": 2}
    vp = os.environ.get("DEEPONET_VOCAB", DEFAULT_VOCAB)
    vocab = torch.load(vp, map_location="cpu", weights_only=True)["ids"] if vp and os.path.isfile(vp) else None
    return meta, ck["state"], vocab


def validate(meta: dict, state: dict, hidden: int, n_layers: int, vocab_size: int, vocab=None) -> None:
    """Refuse a drafter trained for another target (wrong drafts would only cost speed, but silently)."""
    caps = meta["capture_layers"]
    if meta.get("general"):                              # shared core + this target's adapter
        bi = state["adapter.inp.weight"].shape[1]
        fc = (0, len(caps) * bi)
        if len(caps) != meta["general"]["n_layers"]:
            raise ValueError(f"DeepONet drafter takes {meta['general']['n_layers']} capture layers, config lists {len(caps)}")
    else:
        fc = state["fc.weight"].shape
        bi = state["branch_in.weight"].shape[1] - fc[0] * meta["W"]      # = target hidden (the last-token embedding)
    if bi != hidden:
        raise ValueError(f"DeepONet drafter was trained for hidden size {bi}, this target has {hidden}")
    if fc[1] != len(caps) * hidden:
        raise ValueError(f"DeepONet drafter expects {fc[1]}-wide features, {len(caps)} capture layers x {hidden} = {len(caps) * hidden}")
    if max(caps) >= n_layers:
        raise ValueError(f"DeepONet drafter captures layer {max(caps)}, this target has {n_layers} layers")
    if vocab is not None and int(vocab.max()) >= vocab_size:
        raise ValueError(f"DeepONet draft vocabulary has id {int(vocab.max())}, target vocabulary is {vocab_size}")


class DeepONetEngineDrafter:
    version = 5
    needs_hidden = True                                    # routes the harness through the hooked forward (features)
    block_size = property(lambda self: self.K + 1)         # [last_token + K drafts], as DFlash

    def __init__(self, path, model, device="cuda", dtype=torch.bfloat16, engine: dict | None = None):
        view = model.draft_view() if callable(getattr(model, "draft_view", None)) else None
        if view is not None:                                # a target with its own forward: its adapter's facts
            H, n_layers, V = view.hidden_size, view.n_layers, view.vocab_size
            device = getattr(view, "device", None) or device
        else:
            from qv_band.engine.adapter import physical_layer_count
            tc = model.config.get_text_config()
            H, n_layers, V = tc.hidden_size, physical_layer_count(model), tc.vocab_size   # (a looped model: more slots)
        meta, state, vocab = load_checkpoint(path, (H, n_layers, V))
        validate(meta, state, H, n_layers, V, vocab)
        key = meta.get("key", "none")
        self.n_table = 0
        if key == "table":                                  # the target's frozen n-gram rows of the next input token
            if view is None or not getattr(view, "table_dim", 0):
                raise ValueError("this DeepONet drafter uses the target's n-gram table: the target's adapter has none")
            if meta.get("table_dim", view.table_dim) != view.table_dim:
                raise ValueError(f"DeepONet table width {meta.get('table_dim')} != the target's {view.table_dim}")
            self.n_table = view.table_dim
        elif key != "none":
            raise ValueError(f"this DeepONet drafter uses a {key!r} key, which no target supplies")
        self.view, self.path, self.meta = view, path, meta
        self.cfg = EngineConfig.resolve({**(meta.get("engine") or {}), **(engine or {})})
        self.returns_probs = self.cfg.sample_draft
        if view is not None:
            self.capture_layers = list(meta["capture_layers"])
        else:
            from qv_band.engine.adapter import slots_of_layers
            self.capture_layers = slots_of_layers(model, meta["capture_layers"])     # checkpoint layer -> execution slot
        if self.capture_layers != list(meta["capture_layers"]):
            print(f"DeepONet drafter: layers {list(meta['capture_layers'])} are execution slots {self.capture_layers} "
                  f"of this model's loop", flush=True)
        self.K, self.W, self.H = meta["K"], meta["W"], H
        self.n_far, self.FAR = meta.get("n_far", 0), list(meta.get("far", []))
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", qdev.current_device())
        self.device, self.dtype = dev, dtype
        if meta.get("general"):
            self.net = ModelDrafter(self.H, **meta["general"])
        else:
            self.net = DeepONetDrafter(len(self.capture_layers) * self.H, self.H, K=self.K, W=self.W, d=meta["d"],
                                       hid=meta["hid"], n_branch=meta["n_branch"], n_refine=meta["n_refine"],
                                       n_far=self.n_far, row=meta.get("row"), n_table=self.n_table)
        self.net.load_state_dict(state); self.net.to(dev, dtype).eval().requires_grad_(False)
        if view is not None:
            self.embed, self.lm_head, self.features = view.embed, view.head, view.features
        else:
            self.embed, self.lm_head, self.features = model.get_input_embeddings(), model.get_output_embeddings(), None
        self.keep = self.W + 16 + (max(self.FAR) if self.n_far else 0)   # fixed-size row window: O(1) memory and work
        self.vocab_ids = self.W_sub = None
        if vocab is not None:
            with torch.no_grad():
                # W_sub = the packed head's columns of the draft vocabulary, (H, n_sub): through the head in chunks of
                # 512 unit rows, so the full (H, V) matrix (2.4 GB for a 27B) never exists at once
                self.vocab_ids = vocab.to(dev, torch.long)
                parts = []
                for r0 in range(0, self.H, 512):
                    eye = torch.zeros(min(512, self.H - r0), self.H, dtype=dtype, device=dev)
                    eye[:, r0:r0 + eye.shape[0]].fill_diagonal_(1)
                    part = self.lm_head(eye)
                    self.V = part.shape[1]
                    parts.append(part[:, self.vocab_ids])
                    del part, eye
                self.W_sub = torch.cat(parts).contiguous()
                del parts
            if dev.type == "cuda":
                qdev.empty_cache()
        self.param_bytes = sum(p.numel() * p.element_size() for p in self.net.parameters()) + (
            self.W_sub.numel() * self.W_sub.element_size() if self.W_sub is not None else 0)
        self._gshared = {}                                  # CUDA graph + generation counter, shared by forks
        self._reset_state()

    def describe(self) -> str:
        v = f"{len(self.vocab_ids)}-token draft vocab" if self.vocab_ids is not None else "full-vocab head"
        return (f"DeepONet drafter: {self.param_bytes / 1e6:.0f} MB, K={self.K}, W={self.W}, layers {self.capture_layers}, "
                f"{v}; " + ", ".join(f"{k}={v}" for k, v in asdict(self.cfg).items()))

    # -- per-sequence state --------------------------------------------------------------------------------------------
    def _reset_state(self):
        self.hidden = None
        self.pos = 0                    # absolute position of the NEXT token
        self._rows, self._end = None, 0 # feature rows (<= keep), the last one is position _end - 1
        self._last = None               # last emitted token (what the next propose() drafts after)
        self._toks = []                 # (table key) the last committed tokens: the n-gram context
        self._ema, self._skipped = 0.5, 0
        self._pf = None                 # prefetched draft: (key, outputs, graph generation)
        self.blocks = self.prefetch_hits = self.prefetch_misses = 0

    last_chances = None                 # each draft's top probability, after propose() (engine/spec.plugin_drafts plans by it)
    caller_plans = False                # set by a caller that cuts the drafts itself by last_chances: no own back-off / cut
    whole_blocks = False                # set by a caller that verifies only whole blocks (the TP graphs): k drafts or none

    def fork(self):
        d = copy.copy(self); d._reset_state(); return d

    # -- the TP decoders' names (run/tp_graph.py; the same meaning as the DFlash drafter's) -----------------------------
    @property
    def block_size(self) -> int:                        # one verified row + K drafts
        return self.K + 1

    @property
    def _ctx_end(self) -> int:                          # one past the last observed position
        return self._end

    def export_state(self):
        return {"pos": self.pos, "rows": None if self._rows is None else self._rows.clone(), "end": self._end,
                "last": self._last, "blocks": self.blocks}

    def import_state(self, st):
        self.pos, self._rows, self._end, self.blocks = st["pos"], st["rows"], st["end"], st["blocks"]
        self._last, self._pf = st.get("last"), None

    # -- harness interface -------------------------------------------------------------------------------------------
    @torch.no_grad()
    def observe_features(self, first_pos, feats):
        n = feats.shape[0]
        if first_pos < self._end:                       # rollback / new request: drop rows at positions >= first_pos
            drop = self._end - first_pos
            self._rows = self._rows[:-drop] if self._rows is not None and drop < self._rows.shape[0] else None
            self._end = first_pos
        elif first_pos > self._end:                     # gap: older rows unusable
            self._rows, self._end = None, first_pos
        self._pf = None
        if n:
            f = feats[-self.keep:]
            if self.features is not None:               # the target's raw rows -> the rows the drafter was trained on
                f = self.features(f)
            f = f.to(self.device, self.dtype)
            self._rows = f if self._rows is None else torch.cat([self._rows, f])[-self.keep:]
            self._end = first_pos + n
        self._prefetch()

    def reset(self, tokens):
        self.pos = self._end or len(tokens)
        self._last = int(tokens[-1]) if len(tokens) else None
        self._pf = None
        if self.n_table:
            self._toks = [int(t) for t in list(tokens)[-self.view.ctx_len - 1:]]

    def append(self, tok):
        self.pos += 1
        self._last = int(tok)
        if self.n_table:
            self._toks = (self._toks + [int(tok)])[-self.view.ctx_len - 1:]
        self._prefetch()

    def feedback(self, n_accepted, n_proposed):
        if n_proposed > 0:
            self._ema = 0.9 * self._ema + 0.1 * (n_accepted / n_proposed)

    @torch.no_grad()
    def propose(self, last_token, k, temperature=0.0, top_k=0, top_p=1.0):
        if k <= 0 or self._rows is None or self._end != self.pos - 1:   # features must end right before last_token
            return [], None
        if self.caller_plans:
            pass
        elif self._ema < self.cfg.min_acc:              # drafting is a net loss right now: plain step, probe now and then
            self._skipped += 1
            if self._skipped % self.cfg.probe:
                self._pf = None
                return [], None
        elif self._ema < self.cfg.mid_acc and not self.whole_blocks:
            k = min(k, 3)
        key = (self.pos, int(last_token))
        if self._pf is not None and self._pf[0] == key and self._pf[2] == self._gshared.get("gen"):
            logits, toks, keff, conf = self._pf[1]; self.prefetch_hits += 1
        else:
            logits, toks, keff, conf = self._run(*self._inputs(int(last_token))); self.prefetch_misses += 1
        self._pf = None
        K = toks.shape[0]                               # ONE device->host copy per draft: ids, chances, k_eff
        info = torch.cat([toks.double(), conf.double(), keff[None].double()]).tolist()
        toks_l, k_eff = [int(x) for x in info[:K]], int(info[-1])
        self.last_chances = info[K:2 * K]
        self.blocks += 1
        if self.cfg.surv > 0 and not self.caller_plans:
            if k_eff == 0:
                return [], None                         # even the first token is unlikely: plain step
            if not self.whole_blocks:
                k = min(k, k_eff)
        if temperature <= 0 or not self.cfg.sample_draft:
            return toks_l[:k], None
        from qv_band.engine.spec import sampling_probs  # sampled drafts (opt-in): draw from q, hand q back
        q = sampling_probs(logits[:k].float(), temperature, top_k, top_p)
        idx = torch.multinomial(q, 1)[:, 0]
        if self.W_sub is not None:
            toks_t = self.vocab_ids[idx]
            q = torch.zeros(q.shape[0], self.V, device=q.device).index_copy_(1, self.vocab_ids, q)
        else:
            toks_t = idx
        return toks_t.tolist(), [q[j] for j in range(q.shape[0])]

    # -- prefetch --------------------------------------------------------------------------------------------------------
    def _would_skip(self) -> bool:
        """propose()'s back-off decision for the next step, without its side effects."""
        return self._ema < self.cfg.min_acc and (self._skipped + 1) % self.cfg.probe != 0

    @torch.no_grad()
    def _prefetch(self):
        if not self.cfg.prefetch or self._rows is None or self._last is None or self._end != self.pos - 1:
            return
        key = (self.pos, self._last)
        if (self._pf is not None and self._pf[0] == key) or self._would_skip():
            return
        out = self._run(*self._inputs(self._last))      # queued on the GPU; nothing waits for it here
        self._pf = (key, out, self._gshared.get("gen"))

    # -- draft forward: eager, or one CUDA graph -------------------------------------------------------------------------
    def _inputs(self, last_token):
        r = self._rows[-self.W:]
        if r.shape[0] < self.W:                         # very short context: repeat the oldest row
            r = torch.cat([r[:1].expand(self.W - r.shape[0], -1), r])
        far = None
        if self.n_far:
            n_r = self._rows.shape[0]
            far = self._rows[[max(0, n_r - 1 - d_) for d_ in self.FAR]]
        e = self.embed(torch.tensor([last_token], device=self.device))
        if not self.n_table:
            return r, e, far
        v = self.view                                   # the n-gram context ending at last_token (EOS before the start)
        ctx = self._toks[:-1] if self._toks and self._toks[-1] == int(last_token) else self._toks
        ctx = ([v.eos] * v.ctx_len + ctx)[-v.ctx_len:]
        t = v.table_rows(torch.tensor([ctx + [int(last_token)]], device=self.device)).to(self.device, self.dtype)
        return r, e, far, t

    def _forward(self, r, e, far=None, t=None):
        h = self.net.hidden(r[None], emb=e.to(self.dtype), far=None if far is None else far[None],
                            trows=t)[0]                                   # (K, d)
        if self.W_sub is not None:
            logits = h.to(self.W_sub.dtype) @ self.W_sub                  # (K, n_sub)
            toks = self.vocab_ids[logits.argmax(-1)]
        else:
            logits = self.lm_head(h.to(e.dtype))                          # (K, V)
            toks = logits.argmax(-1)
        conf = torch.softmax(logits.float(), -1).amax(-1)
        keff = (torch.cumprod(conf, 0) >= self.cfg.surv).sum() if self.cfg.surv > 0 else torch.full((), self.K, device=logits.device)
        return logits, toks, keff, conf

    def _run(self, r, e, far=None, t=None):
        g = self._gshared
        if not self.cfg.graph or g.get("failed") or self.device.type != "cuda":
            return self._forward(r, e, far, t)
        if "graph" not in g:
            try:
                g["r"], g["e"], g["far"] = r.clone(), e.clone(), (None if far is None else far.clone())
                g["t"] = None if t is None else t.clone()
                s = qdev.Stream(); s.wait_stream(qdev.current_stream())
                with qdev.stream(s):
                    for _ in range(3):
                        self._forward(g["r"], g["e"], g["far"], g["t"])
                qdev.current_stream().wait_stream(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    g["out"] = self._forward(g["r"], g["e"], g["far"], g["t"])
                g["graph"], g["gen"] = graph, 0
            except Exception as ex:                     # e.g. expandable_segments: stay eager
                g.clear(); g["failed"] = True
                print(f"[deeponet] CUDA graph capture failed ({type(ex).__name__}: {ex}); eager drafting", flush=True)
                return self._forward(r, e, far, t)
        g["r"].copy_(r); g["e"].copy_(e)
        if t is not None:
            g["t"].copy_(t)
        if far is not None:
            g["far"].copy_(far)
        g["graph"].replay()
        g["gen"] += 1                                   # outputs are static buffers: a later replay (any fork) overwrites them
        return g["out"]


def build_deeponet_drafter(model, path: str, device: str = "cuda", engine: dict | None = None) -> DeepONetEngineDrafter:
    d = DeepONetEngineDrafter(path, model, device=device, engine=engine)
    print(d.describe(), flush=True)
    return d
