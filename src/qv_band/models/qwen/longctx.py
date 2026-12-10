"""Qwen3.5 / 3.6 / 3.8 pieces of the TP layer-major long-context prefill (run/tp_longctx.FamilyAdapter)."""
from __future__ import annotations

import torch

from qv_band.run.tp_longctx import FamilyAdapter


class Qwen35Adapter(FamilyAdapter):
    """Qwen3.5 / 3.8 hybrid: Gated DeltaNet + gated full attention (M-RoPE, text positions)."""

    def __init__(self, model, device):
        super().__init__(model)
        from transformers.models.qwen3_5 import modeling_qwen3_5 as M
        self.M, self.dev = M, device
        self._layers = list(model.model.layers)


    def norm_classes(self):
        return (self.M.Qwen3_5RMSNorm,), (self.M.Qwen3_5RMSNormGated,)

    def mlp_classes(self):
        return (self.M.Qwen3_5MLP,)

    def layers(self):
        return self._layers

    def kind(self, i):
        return "recurrent" if getattr(self._layers[i], "linear_attn", None) is not None else "attn"

    def norm_in(self, i, h):
        return self._layers[i].input_layernorm(h)

    def recurrent(self, i, x, cache):
        return self._layers[i].linear_attn(hidden_states=x, cache_params=cache, attention_mask=None)

    def qkv(self, i, x, pos):
        m = self._layers[i].self_attn
        T, hd = x.shape[1], m.head_dim
        q, gate = torch.chunk(m.q_proj(x).view(1, T, -1, hd * 2), 2, dim=-1)
        q = m.q_norm(q).transpose(1, 2)
        k = m.k_norm(m.k_proj(x).view(1, T, -1, hd)).transpose(1, 2)
        v = m.v_proj(x).view(1, T, -1, hd).transpose(1, 2)
        cos, sin = self.model.model.rotary_emb(x, pos.view(1, 1, T).expand(3, 1, T))
        q, k = self.M.apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v, gate.reshape(1, T, -1)

    def attn_out(self, i, o, gate):
        return self._layers[i].self_attn.o_proj(o * torch.sigmoid(gate))

    def scale(self, i):
        return self._layers[i].self_attn.scaling

    def ffn(self, i, h):
        L = self._layers[i]
        return h + L.mlp(L.post_attention_layernorm(h))

    def embed(self, ids):
        return self.model.model.embed_tokens(torch.tensor([ids], device=self.dev))

    def logits(self, h_last):
        return self.model.lm_head(self.model.model.norm(h_last))[0, -1]

    def new_cache(self):
        from transformers import DynamicCache
        return DynamicCache(config=self.model.config)

    # recurrent state <-> host checkpoints / decoder buffers
    @staticmethod
    def rec_state(cache, i):
        L = cache.layers[i]
        return L.conv_states[0], L.recurrent_states[0]

    @staticmethod
    def seed_rec_state(cache, i, conv, rec):
        L = cache.layers[i]
        L.lazy_initialization(conv_states=conv, recurrent_states=rec, conv_kernel_size=conv.shape[-1])
        L.conv_states[0].copy_(conv)
        L.recurrent_states[0].copy_(rec)
        L.has_previous_state[0] = True
