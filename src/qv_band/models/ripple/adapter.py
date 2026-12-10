"""Ripple-65B adapter: the model runs its own forward (models/ripple/model.py), served by the engine's scheduler.

  KV        qvb8 on the 16 global layers (paged, certified), the sliding window dense
  drafter   --drafter dflash --draft-model <its DFlash2 (NoPE) checkpoint or qvb8 pack> (QV_DRAFTER / QV_DRAFT /
            QV_DRAFT_MODEL, set by the engine); --draft 0: none
  chat      models/ripple/chat_format.py
"""
from __future__ import annotations

import os

import torch

from qv_band.engine.adapter import ModelAdapter, ServeDefaults, register


class RippleTarget(torch.nn.Module):
    """The engine's view (engine/adapter.BatchTarget) of models/ripple/model.RippleModel. An nn.Module only so the
    engine's module walks see the qvb8 linears."""
    def __init__(self, m):
        super().__init__()
        from qv_band.formats.qvb8.module import QVBandLinearV8
        from qv_band.run.start_plan import loaded
        self.m = m
        self.stop_ids = set()
        lins = [v for L in m.layers for v in vars(L).values() if isinstance(v, QVBandLinearV8)]
        if isinstance(m.lm_head, QVBandLinearV8):
            lins.append(m.lm_head)
        self.linears = torch.nn.ModuleList(lins)
        loaded(os.path.basename(os.path.normpath(m.pack)), self.linears)
        from types import SimpleNamespace
        t = m.raw.get("text_config", m.raw)
        tc = SimpleNamespace(max_position_embeddings=t.get("max_position_embeddings"), hidden_size=t["hidden_size"])
        self.config = SimpleNamespace(model_type=m.raw.get("model_type"), max_position_embeddings=tc.max_position_embeddings,
                                      text_config=tc, get_text_config=lambda: tc)
        self.dtype = m.dt
        self._qv_batch_target = True                      # its own forward: the engine's target scheduler serves it
        self.canonical_state = m.tp is None or m.tp.world == 1      # one card: its export is the whole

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
        for st, _ in rows:                                 # the drafter follows every token the model reads
            self.m.observe(st)
        return out

    def enable_verify(self, max_k):
        self.m.enable_verify(max_k)
        self.spec_max_draft = self.m.spec_max_draft
        self.spec_verify, self.spec_keep = self.m.spec_verify, self.m.spec_keep

    def enable_drafter(self, draft_dir, max_k):
        self.m.enable_drafter(draft_dir, pack_dir=draft_dir, max_k=max_k)
        self.spec_max_draft = self.m.spec_max_draft
        self.spec_propose, self.spec_verify, self.spec_keep = self.m.spec_propose, self.m.spec_verify, self.m.spec_keep


class RippleAdapter(ModelAdapter):
    name = "ripple"

    def matches(self, config) -> bool:
        return getattr(config, "model_type", None) == "ricursive"

    def serve_defaults(self) -> ServeDefaults:
        return ServeDefaults(kv_cache="qvb8", prefill_chunk=4096, drafter="dflash", draft_k=15)

    def build_target(self, model_dir, *, device="cuda", dtype=None, kv_cache="qvb8", kv_tau=0.2):
        from qv_band.models.ripple.chat_format import RippleChatFormat
        from qv_band.models.ripple.model import RippleModel
        if kv_cache != "qvb8":
            raise ValueError(f"Ripple: --kv-cache qvb8 (got {kv_cache!r})")
        dts = {"bf16": torch.bfloat16, "bfloat16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16}
        if dtype not in dts:
            raise ValueError(f"Ripple: --dtype bf16 or fp16 (got {dtype})")
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast.from_pretrained(model_dir, local_files_only=True)
        drafter, k, dm = os.environ.get("QV_DRAFTER", ""), int(os.environ.get("QV_DRAFT", "15") or 0), \
            os.environ.get("QV_DRAFT_MODEL", "")
        if k > 0 and drafter not in ("dflash", "n-gram"):
            raise ValueError(f"Ripple: --drafter dflash (its DFlash2 checkpoint, --draft-model) or --draft 0, got {drafter!r}")
        drafting = k > 0 and drafter == "dflash"
        if drafting and (not dm or not os.path.isdir(dm)):
            raise ValueError(f"Ripple: --drafter dflash needs --draft-model (its DFlash2 folder), got {dm!r}")
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:        # torchrun: Tensor Parallel over processes
            from qv_band.engine.proc_tp import ProcTPTarget, serve_follower, setup
            lr = int(os.environ.get("LOCAL_RANK", "0"))
            devs = [d.strip() for d in os.environ.get("QV_TP_DEVICES", "").split(",") if d.strip()]
            dev = devs[lr] if devs else f"cuda:{lr}"            # QV_TP_DEVICES: each rank's card (two ranks may share one)
            tp, ctrl = setup(dev)
            local = RippleTarget(RippleModel(model_dir, device=dev, dtype=dts[dtype], tp=tp))
            if drafting:                                     # card 0 drafts (the drafter whole); the others verify
                local.enable_drafter(dm, k) if tp.rank == 0 else local.enable_verify(local.m.drafter_block(dm, k))
            if tp.rank != 0:                                 # a follower card: rank 0's commands, forever
                serve_follower(local, ctrl)
                os._exit(0)
            t = ProcTPTarget(local, tp, ctrl)
            t.m = local.m
        else:
            from qv_band.backends import start
            start(device)
            t = RippleTarget(RippleModel(model_dir, device=device, dtype=dts[dtype]))
            if drafting:
                t.enable_drafter(dm, k)
        eos = t.m.raw.get("eos_token_id") or t.m.raw.get("text_config", {}).get("eos_token_id")
        t.stop_ids = set(eos if isinstance(eos, list) else [eos])
        t._qv_chat_format = RippleChatFormat()     # reasoning only when output opens <think>; JSON tool calls
        t._qv_adapter = self
        t._qv_eos_ids = set(t.stop_ids)
        t._qv_kv_desc = "qvb8 on the 16 global layers (paged, certified); sliding window dense"
        print(f">>> ripple target: {len(t.m.layers)} layers, qvb8 linears, {dtype}, own forward, KV qvb8 (global layers), "
              f"drafter {'dflash ' + os.path.basename(dm.rstrip('/')) if drafting else 'none'}", flush=True)
        return t, tok


ADAPTER = register(RippleAdapter())
