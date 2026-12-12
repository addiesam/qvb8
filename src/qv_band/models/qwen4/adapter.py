"""Qwen4 MoE (model_type qwen4_moe, e.g. Qwen4-35B-A3B) adapter: the model runs its own forward (model.py).

  forward    models/qwen4/model.py (Gated-DeltaNet + sparse attention, 4 gated-residual streams, n-gram injection)
  drafter    models/qwen4/mtp.py: the checkpoint's own MTP layer (--drafter mtp), engine/spec.py protocol
             any other drafter is a plug-in (decode/drafters) the engine drives; this model gives it draft_view()
             (models/qwen4/draft_view.py: its facts) and the observer hooks set_capture / captured
  weights    qvb8 linears + qvb8 expert stacks (fused MoE kernel), dense bundle for norms / routers / residual gates
  serving    engine/target_engine.TargetBatchEngine (continuous batching, prompt-prefix reuse) via build_target
  chat       the engine's Qwen-family default (<think> ... </think>, <tool_call>)

Matches on config.json's model_type, so the installed transformers need not know the architecture.

Env (set by the launchers):
  QV_NGRAM_DEVICE   where the n-gram table lives: the card (default), "cpu" (host RAM) or "disk" (the pack files,
                    memory-mapped: ~2.7 GB of band data in RAM); host / disk rows are fetched while the card runs layer 0
"""
from __future__ import annotations

import os

import torch

from qv_band.backends import caps_for
from qv_band.backends import device as qdev
from qv_band.engine.adapter import ModelAdapter, ServeDefaults, register


class Qwen4Target(torch.nn.Module):
    """BatchTarget over Qwen4Model. An nn.Module only so the engine's module walks see the qvb8 linears."""

    observer_codes = True        # captured() adds the n-gram hash ids of every row (an observer stores them as C)
    canonical_state = True       # export_state is the same whole for any card count (parallel/shares.py)
    own_placement = True         # --pipeline (cards) and remote stages: the model places its layers (model.py)

    def __init__(self, pack, device="cuda", dtype=torch.bfloat16, kv_cache="bf16", tp=None):
        super().__init__()
        from qv_band.backends import start
        from qv_band.formats.qvb8.module import QVBandLinearV8
        from qv_band.models.qwen4.model import Qwen4Model
        from qv_band.run.placement import requested
        from qv_band.run.start_plan import loaded, note_planned
        pdevs = requested()                                   # layer split (--pipeline): every card of it
        start(pdevs or device)
        if pdevs:
            device = pdevs[-1]
        before = qdev.allocated(device)
        with qdev.device_ctx(torch.device(device)):
            self.m = Qwen4Model(pack, device=device, dtype=dtype, ngram_device=os.environ.get("QV_NGRAM_DEVICE") or None,
                                kv_cache=kv_cache, tp=tp)
        lins = []
        for L in self.m.layers:
            for holder in (L.mixer, L.moe, L.attn_hc, L.mlp_hc):
                lins += [v for v in vars(holder).values() if isinstance(v, QVBandLinearV8)]
        for P in self.m.ple.values():
            lins += [v for v in vars(P).values() if isinstance(v, QVBandLinearV8)]
        if not self.m.only:                                   # (a stage worker has no head)
            lins += [v for v in vars(self.m.mixer).values() if isinstance(v, QVBandLinearV8)]
            if isinstance(self.m.lm_head, QVBandLinearV8):
                lins.append(self.m.lm_head)
        self.stage_part = self.m                              # what engine/target_stage.StageHost serves on a worker
        self.linears = torch.nn.ModuleList(lins)
        pack_name = os.path.basename(os.path.normpath(pack))
        rank = tp.rank if tp is not None else 0
        name = pack_name + (f", rank {rank}" if tp is not None else "")
        loaded(name, self.linears)
        held = qdev.allocated(device) - before
        note_planned(name, {str(device): held}, {str(device): held}, instead_of=f"{pack_name} (rank {rank})")
        from types import SimpleNamespace
        mp = self.m.cfg["max_pos"]
        tc = SimpleNamespace(max_position_embeddings=mp, hidden_size=self.m.cfg["hc"] * self.m.cfg["hidden"])
        self.config = SimpleNamespace(model_type=self.m.raw.get("model_type"), max_position_embeddings=mp,
                                      text_config=tc, get_text_config=lambda: tc)
        # an observer's view (DeepONet recorder): its hidden rows are the 4 streams, its final norm the final mixer
        # (what the head reads), so the teacher rows are [T, hidden]
        self.model = SimpleNamespace(layers=range(self.m.cfg["layers"]),
                                     norm=None if self.m.only else (lambda h: self.m.mixer.mix(h)[0]))
        self.dtype = self.m.dt
        # the n-gram table in host RAM is gathered there: not capturable (static slots then run eagerly)
        # the n-gram table off the card / a layer split over cards: the model replays its own graphs (around the CPU
        # fetch / one per card), so the engine calls its steps directly
        self.static_graphable = ((os.environ.get("QV_NGRAM_DEVICE") or "cuda") not in ("cpu", "disk")
                                 and self.m.pl is None and not self.m.stages)    # (stages: the model's own graphs)
        self.stop_ids = set()
        self._qv_batch_target = True

    # --- a drafter plug-in / observer of the committed stream (engine/target_engine, engine/spec.plugin_step)
    def set_capture(self, layers):
        """The outputs of `layers` (4 streams each, [T, n*H]) and the n-gram hash ids are kept for every forward. Any
        mode: a TP card's rows are whole (after the all-reduce), a layer split brings them to the main card; the
        layers must run on this machine (remote stages run the first ones)."""
        m = self.m
        fin = m.cfg["layers"]                            # index n_layers: the final mixer's output (what the head reads)
        bad = [i for i in layers if i not in m.L and not (i == fin and not m.only)]
        if bad:
            raise SystemExit(f"Qwen4: capture layers {bad} do not run here (layers {min(m.L)}..{max(m.L)}, "
                             f"{fin} = the final norm's output)")
        m.capture = list(layers)
        for P in m.ple.values():
            P.keep_hash = True

    def captured(self, st, T):
        """After forward: (first position, captured layer rows [T, len(layers)*n*H], pre-head hidden [T, n*H],
        n-gram hash ids [T, heads] int32) of the row's T tokens."""
        return st["pos"] - T, st.pop("cap", None), st["h"], st.pop("cap_hash", None)

    def new_state(self):
        return self.m.new_state()

    def clone_state(self, state):
        return self.m.clone_state(state)

    def state_nbytes(self, state):
        return self.m.state_nbytes(state)

    def export_state(self, state):
        return self.m.export_state(state)

    def import_state(self, tree, device):
        return self.m.import_state(tree, device)

    def forward(self, rows):
        out = self.m.forward(rows)
        if self.m.mtp is not None:                     # the drafter's cache follows every token the model reads
            for r in rows:
                self.m.mtp.absorb(r[0])
        return out

    # --- static decode (engine/static_decode.StaticStepper): the model's slot buffers
    _ST = ("st_tok", "st_active", "st_pos", "st_logits", "st_vtok", "st_vslot", "st_vj", "st_vrow", "st_vstart",
           "st_acc", "st_vlogits", "st_pslot", "st_panchor", "st_draft", "st_dprob", "st_ddist")

    def static_init(self, slots, max_len):
        m = self.m
        m.static_init(slots, max_len)
        for n in self._ST:
            if hasattr(m, n):
                self.__dict__[n] = getattr(m, n)
        if m.spec_width:
            self.static_verify, self.static_commit = m.static_verify, m.static_commit
            if m.commit_by_slots:
                self.static_commit_slots, self.st_cslot = m.static_commit_slots, m.st_cslot
        if m.mtp is not None:
            self.static_propose, self.static_max_draft = m.static_propose, m.spec_max_draft
        self.static_capacity = m.static_capacity

    def static_free(self):
        self.m.static_free()
        for n in self._ST + ("static_verify", "static_commit", "static_propose", "static_max_draft",
                             "static_commit_slots", "st_cslot"):
            self.__dict__.pop(n, None)

    def static_load(self, slot, state):
        self.m.static_load(slot, state)

    def static_release(self, slot):
        self.m.static_release(slot)

    def static_bytes(self, slots, max_len):
        return self.m.static_bytes(slots, max_len)

    def static_step(self):
        self.m.static_step()

    # --- engine/spec.py protocol (the MTP drafter)
    def enable_mtp(self, max_draft, ngram=False, steps=3):
        """The checkpoint's MTP layer drafts up to max_draft tokens; ngram: copied (n-gram) drafts first, the MTP taking
        at most `steps` steps (n-gram_with_mtp); without: the MTP takes all max_draft steps."""
        from qv_band.models.qwen4.mtp import Qwen4MTP
        self.m.mtp = Qwen4MTP(self.m, steps=min(int(steps), int(max_draft)) if ngram else int(max_draft), ngram=ngram)
        # QV_DRAFT_VOCAB=n (the launcher's DRAFT_VOCAB): greedy drafts are the argmax over token ids < n plus the added
        # (special) tokens only -- a row subset of the packed lm_head, no extra memory (frequency-ranked draft vocabulary:
        # BPE ids are ordered by merge rank). The target still verifies every token: acceptance changes, output does not.
        nv = int(os.environ.get("QV_DRAFT_VOCAB", "0") or 0)
        V = int(self.m.lm_head.out_features) if hasattr(self.m.lm_head, "out_features") else 0
        if 0 < nv < V and hasattr(self.m.lm_head, "row_subset"):
            dev = self.m.lm_head.min_s.device
            extra = []
            tj = os.path.join(self.m.pack, "tokenizer.json")
            if os.path.exists(tj):                                   # the added (special) tokens: </think>, <|im_end|>, ...
                import json
                extra = sorted(int(t["id"]) for t in json.load(open(tj)).get("added_tokens", []) if nv <= int(t["id"]) < V)
            ids = torch.cat([torch.arange(nv), torch.tensor(extra, dtype=torch.long)]).to(dev)
            self.m.draft_ids = ids
            self.m.draft_head = self.m.lm_head.row_subset(ids)
            print(f"[draft] greedy drafts over {ids.numel()} of {V} tokens (ids < {nv} + {len(extra)} added)", flush=True)
        elif nv:
            print(f"[draft] QV_DRAFT_VOCAB={nv}: this lm_head ({type(self.m.lm_head).__name__}) has no row subset; "
                  f"drafts over the whole vocabulary", flush=True)
        self.m.keep_tokens = bool(ngram)
        self.spec_max_draft = self.m.spec_max_draft = int(max_draft)
        self.m.spec_width = int(max_draft) + 1                  # verify rows per slot: the last token + the drafts
        self.spec_propose = self._propose                # present only with a drafter (gen_core tests for it)
        self.drafter = [torch.nn.ModuleList(self.m.mtp.linears())]      # not a sub-module: its settings stay its own
        from qv_band.run.start_plan import loaded
        loaded(os.path.basename(os.path.normpath(self.m.pack)) + ", MTP", self.drafter[0])

    def static_capture_ok(self):
        """The slots keep the rows of every capture layer that runs here (static.st_cap): a plug-in drafts there."""
        return bool(self.m.capture) and all(i in self.m.L or i == self.m.cfg["layers"] for i in self.m.capture)

    def static_captured(self, slot, keep):
        """After a slot commit: (first position, the captured rows of its `keep` kept tokens [keep, layers * n*H])."""
        m = self.m
        rows = torch.cat([m.st_cap[i][slot, :keep].to(m.device) for i in m.capture], -1)
        first = m.st_hpos[slot]                          # (the host's copy: no wait for the commit on the card)
        m.st_hpos[slot] = first + keep
        return first, rows

    def draft_view(self):
        """This model's facts for a drafter plug-in (decode/drafters/deeponet: embed, head, features, n-gram table)."""
        if getattr(self, "_draft_view", None) is None:
            from qv_band.models.qwen4.draft_view import Qwen4DraftView
            self._draft_view = Qwen4DraftView(self.m)
        return self._draft_view

    def _propose(self, rows):
        return [self.m.mtp.propose(st, last, sp, self.spec_max_draft) for st, last, sp in rows]

    def enable_verify(self, max_draft):
        """A card that only verifies (Tensor Parallel followers): the verify width of the drafting card."""
        self.m.spec_width, self.m.spec_max_draft = int(max_draft) + 1, int(max_draft)

    def spec_verify(self, rows):
        for st, toks in rows:
            st["spec"] = len(toks)
        return self.m.forward(rows, all_logits=True, record=True)

    def spec_keep(self, rows):
        for st, keep in rows:
            st.pop("spec", None)
            self.m.keep(st, keep)
            if self.m.mtp is not None:
                self.m.mtp.follow(st, keep)


class Qwen4Adapter(ModelAdapter):
    name = "qwen4"
    vision_adapter = "qv_band.models.qwen4.vision:Qwen4Vision"      # image chats: the tower + 3-D positions, own forward

    def matches(self, config) -> bool:
        return (getattr(config, "model_type", "") or "").startswith("qwen4")

    def serve_defaults(self) -> ServeDefaults:
        return ServeDefaults(kv_cache="qvb8", prefill_chunk=4096, drafter="n-gram_with_mtp", draft_k=8)

    def build_target(self, model_dir, *, device="cuda", dtype=None, kv_cache="bf16", kv_tau=0.1):
        dts = {None: None, "bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16,
               "float16": torch.float16}
        if dtype not in dts:
            raise ValueError(f"Qwen4: --dtype bf16 or fp16 (got {dtype})")
        dt = dts[dtype] or (torch.bfloat16 if caps_for(torch.device(device)).bf16 else torch.float16)
        try:
            from transformers import TokenizersBackend as _Tok
        except ImportError:
            from transformers import PreTrainedTokenizerFast as _Tok
        tok = _Tok.from_pretrained(model_dir, local_files_only=True)
        drafter, k = os.environ.get("QV_DRAFTER", ""), int(os.environ.get("QV_DRAFT", "8") or 0)
        from qv_band.run.placement import layers_here
        worker = bool((layers_here() or (0, None, False))[2])    # a stage worker: never drafts
        # its own drafter: the MTP layer (mtp, n-gram_with_mtp); any other --drafter is a plug-in the engine drives
        ngram = drafter == "n-gram_with_mtp"
        mtp = drafter in ("mtp", "n-gram_with_mtp") and k > 0 and not worker
        plug = bool(drafter) and not mtp and k > 0 and not worker   # verify width for the plug-in's drafts
        from qv_band.engine.target_stage import stages_from_env
        if stages_from_env() and os.environ.get("QV_PREFIX_STORE") == "shared":      # a combination that cannot run
            raise ValueError("Qwen4: --prefix-store shared with layers on another machine is not supported (the stage's "
                             "part of a prefix stays there); use the default prefix store")
        devs = [d.strip() for d in os.environ.get("QV_TP_DEVICES", "").split(",") if d.strip()] or [device]
        proc = int(os.environ.get("WORLD_SIZE", "1")) > 1      # torchrun: Tensor Parallel over processes (NCCL)
        if proc:
            from qv_band.engine.proc_tp import ProcTPTarget, serve_follower, setup
            lr = int(os.environ.get("LOCAL_RANK", "0"))
            dev = devs[lr] if len(devs) > 1 else f"cuda:{lr}"     # QV_TP_DEVICES: each rank's card (else by local rank)
            tp, ctrl = setup(dev)
            local = Qwen4Target(model_dir, device=dev, dtype=dt, kv_cache=kv_cache, tp=tp)
            if mtp:                                          # card 0 drafts (the MTP layer whole); the others verify
                local.enable_mtp(k, ngram) if tp.rank == 0 else local.enable_verify(k)
            elif plug:                                       # a plug-in drafts (the engine, card 0): all cards verify
                local.enable_verify(k)
            if tp.rank != 0:                                 # a follower card: rank 0's commands, forever
                serve_follower(local, ctrl)
                os._exit(0)
            t, m0, cards = ProcTPTarget(local, tp, ctrl), local.m, f"TP over {tp.world} processes ({os.environ.get('QV_TP_XNODE', 'nccl')})"
        elif len(devs) == 1:
            t = Qwen4Target(model_dir, device=devs[0], dtype=dt, kv_cache=kv_cache)
            if mtp:
                t.enable_mtp(k, ngram)
            elif plug:
                t.enable_verify(k)
            m0, cards = t.m, devs[0]
        else:                                                # Tensor Parallel: one share per card, run as one target
            from qv_band.backends import start
            from qv_band.engine.tp_target import TPTarget
            from qv_band.parallel.threads import Hub, ThreadTP
            start(devs)
            hub = Hub(devs)
            ranks = [Qwen4Target(model_dir, device=d, dtype=dt, kv_cache=kv_cache, tp=ThreadTP(hub, r))
                     for r, d in enumerate(devs)]
            if mtp:
                for r, rt in enumerate(ranks):
                    rt.enable_mtp(k, ngram) if r == 0 else rt.enable_verify(k)
            elif plug:
                for rt in ranks:
                    rt.enable_verify(k)
            t, m0, cards = TPTarget(ranks, devs, hub), ranks[0].m, f"TP over {', '.join(devs)} (threads)"
        if not mtp:                                      # (a plug-in drafter: the engine's, named in its own log line)
            drafter = f"plug-in {drafter}" if drafter and k > 0 and not worker else "none"
        eos = m0.raw.get("text_config", {}).get("eos_token_id")
        gen = os.path.join(model_dir, "generation_config.json")
        if os.path.isfile(gen):
            import json
            eos = json.load(open(gen)).get("eos_token_id", eos)
        t.stop_ids = set(eos if isinstance(eos, list) else [eos])
        t._qv_adapter = self
        t._qv_eos_ids = set(t.stop_ids)
        t._qv_kv_desc = (("qvb8 (per 256-token block and head the certified width 6..16 bits within tau, on pages; min / step per channel)" if kv_cache == "qvb8" else str(dt).replace("torch.", ""))
                         + " on the sparse attention layers; Gated-DeltaNet states fp32")
        print(f">>> qwen4 target: {len(m0.layers)} layers, qvb8 linears + experts, {str(dt).replace('torch.', '')}, {cards}, "
              f"own forward, KV {kv_cache}, drafter {drafter}", flush=True)
        return t, tok


ADAPTER = register(Qwen4Adapter())
