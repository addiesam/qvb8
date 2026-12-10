"""Looped Qwen3.8-27B (sliderforthewin/Looped-Qwen3.8-27B, "gated_workspace" v3): the plain Qwen3.8-27B whose middle
layers [core_start, core_end) run T times, with a small fp32 adapter. Reference: the author's vLLM plugin
(jasontitus/loopedqwen, vllm_looped_qwen38: modeling_looped_qwen3_5.py, layers.py, loop_guards.py).

The forward (T passes, p = 0 .. T-1):
  prelude   layers 0 .. core_start-1, plain                                  anchor = its output
  pass 0    layers core_start .. core_end-1, plain                           m_prev = its output (m0)
  pass p>0  x = WorkspaceEntry_p(anchor, m_prev); for each core layer i:  x = Mixer_i,p(x, m_prev); x = layer_i,p(x)
            (layer_i,p = the same weights + a pass-conditioned rank-16 LoRA, its own cache);  m_prev = x
  LoopCD    h = m_prev + omega (m_prev - m_ref), RMS matched to m_prev (m_ref = the state before the last pass)
  coda      layers core_end .. N-1; the first coda_lora_layers of them with a rank-16 LoRA (only when T > 1)
T = 1 is the plain model.

How it runs on the engine: the skeleton is the plain Qwen3.5 text model with the 27B's qvb8
weights; install() unrolls the execution plan into the module list (0..core_end-1, (core_start..core_end-1) x (T-1),
core_end..N-1). A repeated visit shares every weight and has its own cache slot (layer_idx = the slot), so the qvb8 KV
cache, the Gated-DeltaNet state, the scheduler, prefix reuse and speculative rollback see an ordinary deeper Qwen3.5.
The adapter's own maths (entry, mixer, LoopCD) is fp32 as in the reference; a LoRA runs in the model dtype with B
folded per pass at load (b * (1 + pass_delta[p] + rem_delta[r]) * alpha / rank).

The pack: a folder whose config.json is the base pack's plus a "looped_qwen" block (scripts/tools/make_looped_pack.py)
and loop/<adapter>.safetensors; the rest are the base pack's files. T comes from that block; QV_LOOP_PASSES (set by
the launcher) overrides it.
"""
from __future__ import annotations

import copy
import os

import torch
from torch import nn

from qv_band.engine.adapter import ModelAdapter, register


# ----------------------------------------------------------------------------------------- fp32 pieces
class _Fp32(nn.Module):
    """Buffers stay fp32 when the model is cast (model.to(dtype)); they follow the device."""

    def _apply(self, fn, recurse=True):
        def keep(t):
            r = fn(t)
            return r.float() if t.is_floating_point() and r.dtype != torch.float32 else r
        return super()._apply(keep, recurse=recurse)


def _rms(x, w, eps=1e-5):                       # StandardRMSNorm: x * rsqrt(mean(x^2) + eps) * w   (fp32)
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w


def _rms_match(src, ref, eps=1e-6):             # src scaled to ref's RMS (fp32)
    return src * (torch.sqrt(ref.square().mean(-1, keepdim=True) + eps) /
                  torch.sqrt(src.square().mean(-1, keepdim=True) + eps))


class WorkspaceEntry(_Fp32):
    """Entry of pass p: out = a + tanh(gs) (rms_match(norm_s(m), a) - a) + gm ((cat[norm_s(m), norm_a(a)] A^T) B^T)."""

    def __init__(self, t, p_idx, r_idx):
        super().__init__()
        f = lambda k: t[f"workspace_entry.{k}"].float()
        self.register_buffer("norm_s", f("norm_s.weight"))
        self.register_buffer("norm_a", f("norm_a.weight"))
        self.register_buffer("a", f("entry_a"))
        self.register_buffer("b", f("entry_b"))
        self.register_buffer("gs", torch.tanh(f("g_state_base") + f("g_state_pass")[p_idx] + f("g_state_rem")[r_idx]))
        self.register_buffer("gm", f("g_mix_base") + f("g_mix_pass")[p_idx] + f("g_mix_rem")[r_idx])

    def forward(self, anchor, m_prev):
        af = anchor.float()
        ns, na = _rms(m_prev.float(), self.norm_s), _rms(af, self.norm_a)
        delta = (torch.cat([ns, na], -1) @ self.a.t()) @ self.b.t()
        return (af + self.gs * (_rms_match(ns, af) - af) + self.gm * delta).to(anchor.dtype)


class CrossPassMixer(_Fp32):
    """Before core layer i of pass p: out = x + dk x + g ((norm(m_prev) A^T) B^T)."""

    def __init__(self, t, pre, p_idx, r_idx):
        super().__init__()
        f = lambda k: t[f"{pre}.{k}"].float()
        self.register_buffer("norm", f("norm.weight"))
        self.register_buffer("a", f("mix_a"))
        self.register_buffer("b", f("mix_b"))
        self.register_buffer("g", f("gamma") + f("gamma_pass")[p_idx] + f("gamma_rem")[r_idx])
        self.register_buffer("dk", f("delta_kappa") + f("dkappa_pass")[p_idx] + f("dkappa_rem")[r_idx])
        from qv_band.layers.bind import kernels
        self._mix = kernels("Looped Qwen cross-pass mix", ["loop.cross_mix"], torch.float32).cross_mix

    def forward(self, x, m_prev):
        # layer kind loop.cross_mix (layers/loop_mix.py; fused on CUDA): chosen once per process by the backend
        return self._mix(x, m_prev, self.norm, self.a, self.b, self.g, self.dk)


class LoRALinear(nn.Module):
    """base(x) + (x A^T) B^T, in the model dtype; `base` is the shared packed linear."""

    def __init__(self, base, a, b):
        super().__init__()
        self.base = base
        self.register_buffer("a", a)
        self.register_buffer("b", b)

    def forward(self, x):
        y = self.base(x)
        t = (x @ self.a.t()).reshape(-1, self.a.shape[0])
        return torch.addmm(y.reshape(-1, y.shape[-1]), t, self.b.t()).view(y.shape)    # the add inside the matmul

    def __getattr__(self, name):                 # in_features / out_features / weight ... of the packed linear
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._modules["base"], name)


# ----------------------------------------------------------------------------------------- the visit class
def _layer_class():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

    class LoopedVisit(Qwen3_5DecoderLayer):
        """One execution of a decoder layer in the looped plan; _loop_* set by install(). The loop's maths is the
        layer hooks qv_pre / qv_post (set only on visits that have some), which every decoder runs around the layer
        (HF forward here, run/tp_common.layer_step in the TP decoders)."""

        def _pre(self, h):
            ctx, role = self._loop_ctx, self._loop_role
            m = ctx["m_prev"].to(h.device)                  # pipeline: the previous pass may end on another card
            if role.get("entry") is not None:
                h = role["entry"](ctx["anchor"].to(h.device), m)
            if role.get("mixer") is not None:
                h = role["mixer"](h, m)
            return h

        def _post(self, h):
            ctx, role = self._loop_ctx, self._loop_role
            if role.get("anchor"):
                ctx["anchor"] = h
            if role.get("pass_end"):
                ctx["m_penult"], ctx["m_prev"] = ctx.get("m_prev"), h
                if role.get("last") and ctx["omega"] != 0.0:
                    ref = (ctx["m0"] if ctx["ref"] == "first" else ctx["m_penult"]).to(h.device)
                    mf = h.float()
                    h = _rms_match(mf + ctx["omega"] * (mf - ref.float()), mf).to(h.dtype)
                if self._loop_pass == 0:
                    ctx["m0"] = h
            return h

        def forward(self, hidden_states, *args, **kwargs):
            pre, post = self.__dict__.get("qv_pre"), self.__dict__.get("qv_post")
            if pre is not None:
                hidden_states = pre(hidden_states)
            out = super().forward(hidden_states, *args, **kwargs)
            if post is None:
                return out
            return (post(out[0]), *out[1:]) if isinstance(out, tuple) else post(out)

    return LoopedVisit


def _shell(mod: nn.Module) -> nn.Module:
    """A new module object sharing every parameter, buffer and child of `mod` (its own attribute dict)."""
    new = copy.copy(mod)
    new.__dict__ = dict(mod.__dict__)
    for k in ("_parameters", "_buffers", "_modules", "_forward_hooks", "_forward_pre_hooks"):
        if k in mod.__dict__:
            new.__dict__[k] = type(mod.__dict__[k])(mod.__dict__[k])
    return new


# LoRA targets ("routing_and_out"): the checkpoint names under a layer
_TARGETS = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.out_proj",
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.up_proj", "mlp.down_proj")


def _add_lora(layer, t, pre, scale_of, dtype, dev, own_shells: bool, phys: int = 0, tp_plan=None) -> int:
    """Wrap the targeted linears of `layer` with their LoRA. own_shells: the layer is a repeated visit, so its
    token mixer / MLP are shells (the wrappers must not reach the other visits)."""
    n = 0
    for tgt in _TARGETS:
        key = f"{pre}.{tgt}.lora_a"
        if key not in t:
            continue
        parent_name, lin_name = tgt.split(".")
        parent = layer._modules.get(parent_name)
        if parent is None:
            raise RuntimeError(f"looped_qwen: {pre} has LoRA for {tgt} but the layer has no {parent_name}")
        if own_shells and not getattr(parent, "_loop_shell", False):
            parent = _shell(parent)
            parent._loop_shell = True
            layer._modules[parent_name] = parent
        a = t[key].float()
        b = t[f"{pre}.{tgt}.lora_b"].float() * scale_of(f"{pre}.{tgt}")
        base = parent._modules[lin_name]
        kind = type(base).__name__
        if kind in ("ColumnParallelLinear", "RowParallelLinear"):
            # tensor parallel: the LoRA of this rank's share, inside the share (a row-parallel LoRA adds its partial
            # sum before the layer's one all-reduce: (sum_k x_k A_k^T) B^T = sum_k x_k A_k^T B^T)
            cut, part = tp_plan.linear(f"model.layers.{phys}.{tgt}.weight")
            if kind == "ColumnParallelLinear":
                b = torch.cat([b[r0:r1] for r0, r1 in part], 0)
            else:
                a = a[:, part[0]:part[1]]
            base = _shell(base)
            base._modules["local"] = LoRALinear(base._modules["local"], a.to(dev, dtype), b.to(dev, dtype))
            parent._modules[lin_name] = base
        else:
            parent._modules[lin_name] = LoRALinear(base, a.to(dev, dtype), b.to(dev, dtype))
        n += 1
    return n


def _settings(config) -> dict:
    lq = dict(getattr(config, "looped_qwen", None) or {})
    if not lq:
        raise RuntimeError("looped_qwen: config.json has no looped_qwen block (make it with "
                           "scripts/tools/make_looped_pack.py)")
    env = os.environ.get("QV_LOOP_PASSES")
    if env:
        lq["num_passes"] = int(env)
    T = int(lq["num_passes"])
    if not 1 <= T <= int(lq.get("max_passes", 8)):
        raise ValueError(f"looped_qwen: num_passes {T} out of 1..{lq.get('max_passes', 8)}")
    if "loop_cd_omega" not in lq or env:
        lq["loop_cd_omega"] = 0.15 if T >= 3 else 0.0         # the reference's default for this T
    return lq


def execution_plan(lq: dict, n: int) -> list[tuple[int, int]]:
    """(physical layer, pass) per execution slot."""
    cs, ce, T = int(lq["core_start"]), int(lq["core_end"]), int(lq["num_passes"])
    return ([(i, 0) for i in range(ce)] + [(i, p) for p in range(1, T) for i in range(cs, ce)]
            + [(i, 0) for i in range(ce, n)])


# ----------------------------------------------------------------------------------------- adapter
class LoopedQwenAdapter(ModelAdapter):
    name = "looped_qwen"

    def matches(self, config) -> bool:
        return bool(getattr(config, "looped_qwen", None))

    def vision_classes(self, config):                   # the Qwen3.5 tower (a looped pack is a Qwen3.5 text model + loop)
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
        return M.Qwen3_5VisionModel, M.Qwen3_5Model

    def layer_ops(self, model):
        from qv_band.models.qwen.ops import module_ops
        return module_ops(model)

    def tp_plan(self):
        from qv_band.models.looped_qwen.tp import LoopedQwenPlan
        return LoopedQwenPlan

    def execution_layer_types(self, raw_config):
        lq = _settings(type("C", (), raw_config))
        tc = raw_config.get("text_config") or raw_config
        types = tc["layer_types"]
        return [types[i] for i, _ in execution_plan(lq, len(types))]

    def install(self, model, *, model_dir, config, tok) -> None:
        from safetensors.torch import load_file
        lq = _settings(config)
        T, cs, ce = int(lq["num_passes"]), int(lq["core_start"]), int(lq["core_end"])
        text = getattr(model.model, "language_model", model.model)
        cfg = getattr(model.config, "text_config", model.config)
        layers = list(text.layers)
        n = len(layers)
        if any("forward" in L.__dict__ for L in layers):
            raise RuntimeError("looped_qwen: a decoder layer's forward is already wrapped: install() must run before "
                               "the pipeline hooks")
        if T == 1:
            print("looped_qwen runtime: T=1, the plain model (no adapter)", flush=True)
            return
        t = load_file(os.path.join(model_dir, lq["adapter"]))
        t_max = int(lq["t_max"])
        max_slot = max(0, t_max - 2)
        idx = lambda p: (min(p - 1, max_slot), min(T - 1 - p, max_slot))     # (pass slot, remaining-passes slot)
        alpha_r = float(lq["lora_alpha"]) / int(lq["lora_rank"])
        dtype = layers[0].input_layernorm.weight.dtype
        dev_of = lambda L: next(q.device for q in L.parameters() if q.device.type != "meta")
        ctx = {"omega": float(lq["loop_cd_omega"]), "ref": lq.get("loop_cd_ref", "prev")}
        tp_plan = getattr(model, "_qv_tp_plan", None)            # tensor parallel: how this rank's linears are cut
        model._loop_ctx = ctx
        cls = _layer_class()
        plan = execution_plan(lq, n)
        unrolled, n_lora = [], 0
        for slot, (i, p) in enumerate(plan):
            L = layers[i]
            dev = dev_of(L)
            if p > 0:                                             # a repeated visit: shared weights, own cache slot
                L = _shell(L)
                for name in ("self_attn", "linear_attn"):
                    if name in L._modules:
                        L._modules[name] = _shell(L._modules[name])
                        L._modules[name]._loop_shell = True
                L._modules["mlp"] = _shell(L._modules["mlp"])
                L._modules["mlp"]._loop_shell = True
                pi, ri = idx(p)
                pre = f"core_steps.{i - cs}.layer"

                def scale(k, pi=pi, ri=ri):
                    return (1.0 + t[f"{k}.pass_delta"][pi] + t[f"{k}.rem_delta"][ri]) * alpha_r
                n_lora += _add_lora(L, t, pre, scale, dtype, dev, own_shells=True, phys=i, tp_plan=tp_plan)
                role = {"mixer": CrossPassMixer(t, f"core_steps.{i - cs}.mixer", pi, ri).to(dev)}
                if i == cs:
                    role["entry"] = WorkspaceEntry(t, pi, ri).to(dev)
            else:
                role = {}
                if ce <= i < ce + int(lq["coda_lora_layers"]):    # coda LoRA: no pass gate
                    n_lora += _add_lora(L, t, f"coda.{i - ce}", lambda k: alpha_r, dtype, dev, own_shells=False,
                                        phys=i, tp_plan=tp_plan)
            if i == cs - 1:
                role["anchor"] = True
            if i == ce - 1:
                role["pass_end"], role["last"] = True, p == T - 1
            for name in ("self_attn", "linear_attn"):
                if name in L._modules:
                    L._modules[name].layer_idx = slot
            L.__class__ = cls
            L._loop_ctx, L._loop_pass, L._loop_role = ctx, p, role
            if role.get("entry") is not None or role.get("mixer") is not None:
                L.qv_pre = L._pre
            if role.get("anchor") or role.get("pass_end"):
                L.qv_post = L._post
            for k, m in role.items():
                if isinstance(m, nn.Module):
                    L._modules[f"loop_{k}"] = m                   # owned by the layer: moves with it
            L._qv_slot = slot
            unrolled.append(L)
        types = list(cfg.layer_types)
        text.layers = nn.ModuleList(unrolled)
        cfg.layer_types = [types[i] for i, _ in plan]
        cfg.num_hidden_layers = len(plan)
        cfg._qv_physical_layers = n
        cfg._qv_execution_plan = [i for i, _ in plan]
        model._qv_execution_plan = cfg._qv_execution_plan
        n_full = sum(x == "full_attention" for x in cfg.layer_types)
        print(f"looped_qwen runtime: {n} physical layers -> {len(plan)} execution slots (layers {cs}-{ce - 1} x{T}, "
              f"shared weights; {n_full} full-attention + {len(plan) - n_full} DeltaNet cache slots); "
              f"{n_lora} LoRA linears, LoopCD omega {ctx['omega']} ref {ctx['ref']}; adapter {lq['adapter']} "
              f"(T_max {t_max})", flush=True)


ADAPTER = register(LoopedQwenAdapter())
