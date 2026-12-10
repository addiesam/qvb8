"""The MTP drafter: the target checkpoint's own multi-token-prediction head as a k-token proposer (and its n-gram
combination). Used by decode/drafters/mtp.py."""
from __future__ import annotations

import os

import torch

from qv_band.engine.spec import sample_token

MTP_MIN_CUM = 0.35
MTP_CTX_WINDOW = 256


class MTPDrafter:
    """The checkpoint's one-layer MTP head, used as a k-token proposer.

    RoPE inside the head is position-sensitive, so it needs the ABSOLUTE
    sequence position of each draft step, not a position counted from 0
    every call -- reference usage (mtp_cpu.SpeculativeDecoder.draft) passes
    `pos + i` where `pos` is the true position of `last_token`. `reset()`/
    `append()` (called by speculative_generate the same way it drives
    NGramDrafter, for prefix bookkeeping) double as that position counter
    here: `reset(tokens)` after prefill records len(tokens) as the position
    of the next token, and each emitted token advances it by one.
    """

    needs_hidden = True

    def __init__(self, head, embed, lm_head):
        self.head = head
        self.embed = embed
        self.lm_head = lm_head
        self.hidden = None            # base model's last hidden state
        self.pos = 0                  # absolute position of the next token
        # Restricted-vocabulary draft head (see set_vocab_subset): None = full.
        self.sub_head = None
        self.sub_ids = None
        # Head context (see enable_context): window length, the committed K/V
        # of the last `ctx_window` positions, and TRUE inputs not yet run.
        self.ctx_window = 0
        self.ctx_k = None
        self.ctx_v = None
        self._pending = []

    def export_state(self) -> dict:
        """Per-sequence state (position, last hidden, the head's bounded context and its not-yet-run TRUE rows), so a
        sequence resumed from a saved prefix drafts without re-observing it -- and so the engine saves prefixes at
        all (it keeps none for a drafter without export_state). Drafter state only affects acceptance: every draft
        is verified, so a restored state can never change the output."""
        c = lambda t: None if t is None else t.clone()
        return {"pos": self.pos, "hidden": c(self.hidden), "ctx_k": c(self.ctx_k), "ctx_v": c(self.ctx_v),
                "pending": [(int(p), h.clone(), int(t)) for p, h, t in self._pending]}

    def import_state(self, st: dict) -> None:
        self.pos, self.hidden, self.ctx_k, self.ctx_v = st["pos"], st["hidden"], st["ctx_k"], st["ctx_v"]
        self._pending = [(int(p), h, int(t)) for p, h, t in st.get("pending") or []]

    def enable_context(self, window: int = 256) -> bool:
        """Give the head its own attention context over the last `window`
        positions (built from the main model's hidden states). Returns False
        -- leaving the one-row-at-a-time behaviour -- for heads that cannot do
        it (heads without forward_ctx) or when window <= 0."""
        if window <= 0 or not hasattr(self.head, "forward_ctx"):
            return False
        self.ctx_window = int(window)
        return True

    def observe(self, first_pos: int, hiddens: torch.Tensor,
                next_tokens: list[int]) -> None:
        """Record TRUE head inputs: row i is the main model's hidden state at
        sequence position first_pos + i, and next_tokens[i] is the token that
        FOLLOWS that position. The drafter runs them (batched) at its next
        propose(), which also commits their K/V to the context."""
        if not self.ctx_window:
            return
        for i, t in enumerate(next_tokens):
            self._pending.append((first_pos + i, hiddens[i], int(t)))
        if len(self._pending) > self.ctx_window:
            self._pending = self._pending[-self.ctx_window:]

    def _commit_ctx(self, kn: torch.Tensor, vn: torch.Tensor) -> None:
        if self.ctx_k is None:
            self.ctx_k, self.ctx_v = kn, vn
        else:
            self.ctx_k = torch.cat([self.ctx_k, kn], dim=1)
            self.ctx_v = torch.cat([self.ctx_v, vn], dim=1)
        if self.ctx_k.shape[1] > self.ctx_window:
            self.ctx_k = self.ctx_k[:, -self.ctx_window:]
            self.ctx_v = self.ctx_v[:, -self.ctx_window:]

    def _propose_ctx(self, k: int, temperature: float, top_k: int, top_p: float,
                     forced) -> tuple[list[int], list | None]:
        """Draft with context: ONE batched head call over the pending TRUE rows
        (the last row is the depth-1 input), then one row per further depth,
        each attending to the committed context plus the draft-time entries
        (which are discarded -- only true entries ever enter the cache).
        `forced` tokens (e.g. from the n-gram drafter) are fed in place of the
        head's own pick for the first len(forced) depths, so the head's state
        stays consistent with the tokens that will actually be verified."""
        rows, self._pending = self._pending, []
        dev = rows[0][1].device
        H = torch.stack([r[1] for r in rows]).float()
        e = self.embed(torch.tensor([r[2] for r in rows], device=dev)).reshape(len(rows), -1).float()
        pos = torch.tensor([r[0] for r in rows], device=dev)
        past = (self.ctx_k, self.ctx_v) if self.ctx_k is not None else None
        out_h, (kn, vn) = self.head.forward_ctx(e, H, pos, past)
        self._commit_ctx(kn, vn)
        h = out_h[-1:]
        cur = rows[-1][0]
        tk = tv = None
        cum = 1.0
        forced = forced or []
        tokens: list[int] = []
        logits_out: list | None = [] if temperature > 0 else None
        for j in range(k):
            lg = None
            if j < len(forced):
                tid = int(forced[j])
            elif temperature <= 0 and self.sub_head is not None:
                tid = int(self.sub_ids[self.sub_head(h)[0].argmax()])
            else:
                lg = self.lm_head(h)[0]
                if temperature > 0:
                    tid = sample_token(lg, temperature, top_k, top_p)
                elif MTP_MIN_CUM > 0:
                    conf, tt = torch.softmax(lg.float(), dim=-1).max(0)
                    cum *= float(conf)
                    if cum < MTP_MIN_CUM:
                        break                    # not worth verifying this one
                    tid = int(tt)
                else:
                    tid = int(lg.argmax())
            tokens.append(tid)
            if temperature > 0:
                logits_out.append(lg)
            if j == k - 1:
                break
            e = self.embed(torch.tensor([tid], device=dev)).reshape(1, -1).float()
            pj = self.ctx_k, self.ctx_v
            if tk is not None:
                pj = (torch.cat([self.ctx_k, tk], dim=1), torch.cat([self.ctx_v, tv], dim=1))
            h, (kt, vt) = self.head.forward_ctx(
                e, h, torch.tensor([cur + 1 + j], device=dev), pj)
            tk = kt if tk is None else torch.cat([tk, kt], dim=1)
            tv = vt if tv is None else torch.cat([tv, vt], dim=1)
        return tokens, logits_out

    def set_vocab_subset(self, token_ids) -> bool:
        """Draft over `token_ids` only (greedy drafting; sampling keeps the
        full head). The lm_head pass is ~1 GB of packed weights per draft
        token -- ~5.6 ms on the 27B -- and the full model verifies every draft
        anyway, so a draft head over the most frequent tokens trades a little
        acceptance for a much cheaper draft. Output is unchanged. Returns
        False (leaving the full head) if the head cannot be sliced."""
        sub = getattr(self.lm_head, "row_subset", None)
        if sub is None:
            return False
        ids = torch.as_tensor(token_ids, dtype=torch.long)
        try:
            self.sub_head = self.lm_head.row_subset(ids)
        except Exception:
            self.sub_head = None
            return False
        self.sub_ids = ids.to(self.lm_head.min_s.device)
        return True

    def reset(self, tokens: list[int]) -> None:
        self.pos = len(tokens)
        self.ctx_k = self.ctx_v = None
        self._pending = []

    def append(self, tok: int) -> None:
        self.pos += 1

    @torch.no_grad()
    def propose(self, last_token: int, k: int, temperature: float = 0.0,
                top_k: int = 0, top_p: float = 1.0, forced=None
                ) -> tuple[list[int], list[torch.Tensor] | None]:
        """Propose k tokens after `last_token`.

        Returns (tokens, logits).  temperature <= 0 drafts greedy and returns
        logits=None: the caller treats the draft as one-hot and verifies by
        exact match against the target's argmax (see speculative_generate).
        temperature > 0 drafts by SAMPLING each token from the head's own
        temperature/top-k/top-p filtered softmax and returns the raw
        per-position logits, so the caller can reconstruct the draft's true
        distribution p_draft and verify with the speculative-sampling
        identity min(1, p_target/p_draft).  Sampling from exactly the
        distribution we report as p_draft is what makes that identity valid
        -- an argmaxed token billed as a sample would have the wrong p_draft
        at its own position."""
        if self.ctx_window and self._pending:
            return self._propose_ctx(k, temperature, top_k, top_p, forced)
        if self.hidden is None:
            return [], None

        out: list[int] = []
        logits_out: list[torch.Tensor] | None = [] if temperature > 0 else None
        h, tid = self.hidden, last_token
        dev = h.device
        for i in range(k):
            e = self.embed(torch.tensor([tid], device=dev)).reshape(1, -1).float()
            h = self.head.forward(e, h.reshape(1, -1).float(),
                                  torch.tensor([self.pos + i], device=dev))
            if temperature <= 0 and self.sub_head is not None:
                tid = int(self.sub_ids[self.sub_head(h)[0].argmax()])
                lg = None
            else:
                lg = self.lm_head(h)[0]
                if temperature > 0:
                    tid = sample_token(lg, temperature, top_k, top_p)
                else:
                    tid = int(lg.argmax())
            if temperature > 0:
                logits_out.append(lg)
            out.append(tid)
        return out, logits_out


class NGramWithMTPDrafter:
    """N-gram lookup and the checkpoint's MTP head, used TOGETHER in one
    draft rather than as a fallback pair: n-gram fills what it can from
    demonstrated repetition (near-zero cost, ~90% acceptance where it
    fires -- see ngram_draft.NGramDrafter), and the MTP head fills
    whatever budget n-gram left unfilled (including the whole draft, on a
    context n-gram has never seen).

    Order matters here, not preference: MTP is a model call every step, so
    it only pays for the tokens n-gram did not already supply for free.
    n-gram's own miss-cooldown backoff (self.ngram._skip) still applies
    independently -- if n-gram is cooling off after a run of misses, this
    reduces to plain MTP-only drafting for that step, not a stall.

    `reset`/`append`/`feedback` fan out to both children so each keeps its
    own bookkeeping (n-gram's suffix index, MTP's absolute position
    counter) in sync with the real committed sequence, exactly as if it
    were the sole drafter.
    """

    needs_hidden = True

    def __init__(self, ngram, mtp):
        self.ngram = ngram
        self.mtp = mtp

    def export_state(self):
        return {"mtp": self.mtp.export_state(), "tokens": list(self.ngram.tokens)}

    def import_state(self, st):
        self.mtp.import_state(st["mtp"])
        self.ngram.reset(st["tokens"])

    @property
    def hidden(self):
        return self.mtp.hidden

    @hidden.setter
    def hidden(self, value):
        self.mtp.hidden = value

    def enable_context(self, window: int = 256) -> bool:
        return self.mtp.enable_context(window)

    @property
    def ctx_window(self) -> int:
        return self.mtp.ctx_window

    def observe(self, first_pos: int, hiddens, next_tokens) -> None:
        self.mtp.observe(first_pos, hiddens, next_tokens)

    def reset(self, tokens: list[int]) -> None:
        self.ngram.reset(tokens)
        self.mtp.reset(tokens)

    def append(self, tok: int) -> None:
        self.ngram.append(tok)
        self.mtp.append(tok)

    def propose(self, last_token: int, k: int, temperature: float = 0.0,
               top_k: int = 0, top_p: float = 1.0
               ) -> tuple[list[int], list[torch.Tensor] | None]:
        out, logits = self.ngram.propose(last_token, k, temperature=temperature,
                                         top_k=top_k, top_p=top_p)
        # ngram is one-hot (no distribution): pad its slice of logits with
        # None placeholders so the combined list stays index-aligned with
        # `out` for the caller (speculative_generate reads draft_logits[i]
        # positionally). Only meaningful once MTP tokens are appended below,
        # since a temperature<=0 caller ignores logits regardless.
        if logits is None and temperature > 0:
            logits = [None] * len(out)
        remaining = k - len(out)
        if remaining <= 0:
            return out, logits
        if self.mtp.ctx_window and self.mtp._pending:
            # With head context the n-gram tokens are FORCED through the head
            # (so its state matches the tokens that will be verified) and the
            # head's own picks continue from there.
            toks, mtp_logits = self.mtp.propose(
                last_token, k, temperature=temperature, top_k=top_k,
                top_p=top_p, forced=out)
            if temperature > 0:
                logits = [None] * len(out) + list(mtp_logits[len(out):])
            return toks, logits
        # MTP continues from the last committed OR n-gram-proposed token, at
        # the absolute position that token actually occupies -- self.pos
        # (MTPDrafter.append() was not called for n-gram's tokens, since
        # they are not yet verified, so it must be offset here explicitly
        # rather than by mutating self.mtp.pos permanently.
        mtp_last = out[-1] if out else last_token
        saved_pos = self.mtp.pos
        self.mtp.pos = saved_pos + len(out)
        try:
            mtp_out, mtp_logits = self.mtp.propose(
                mtp_last, remaining, temperature=temperature,
                top_k=top_k, top_p=top_p)
        finally:
            self.mtp.pos = saved_pos
        out = out + mtp_out
        if temperature > 0:
            logits = (logits or []) + (mtp_logits or [])
        return out, logits

    def feedback(self, n_accepted: int, n_proposed: int) -> None:
        # n-gram's own backoff is driven by whether ITS tokens were accepted,
        # not the combined draft's outcome -- crediting it for MTP-sourced
        # acceptances (or blaming it for MTP-sourced rejections) would teach
        # it the wrong lesson about whether repetition is actually present.
        if hasattr(self.ngram, "feedback"):
            self.ngram.feedback(n_accepted, n_proposed)


def build_n_gram_with_mtp_drafter(model, pack_dir: str, model_dir: str, *, max_ctx: int = 8,
                                  min_match: int | None = None):
    """N-gram + MTP combined drafter (see NGramWithMTPDrafter) for the CPU path."""
    from qv_band.decode.ngram_draft import make_ngram_drafter
    ngram = make_ngram_drafter(max_ctx, min_match)
    mtp = build_drafter(model, pack_dir, model_dir)
    return NGramWithMTPDrafter(ngram, mtp)


def build_n_gram_with_mtp_drafter_cuda(model, pack_dir: str, model_dir: str, *,
                              max_ctx: int = 8, min_match: int | None = None, device: str = "cuda"):
    """N-gram + MTP combined drafter (see NGramWithMTPDrafter) for the CUDA path."""
    from qv_band.decode.ngram_draft import make_ngram_drafter
    ngram = make_ngram_drafter(max_ctx, min_match)
    mtp = build_drafter_cuda(model, pack_dir, model_dir, device=device)
    return NGramWithMTPDrafter(ngram, mtp)


def _mtp_head_kwargs(config) -> dict:
    """Read the MTP head's shape/rope config off the checkpoint's own
    Qwen3_5TextConfig instead of assuming the 9B's numbers.
    MTPHead/MTPHeadCUDA both defaulted to hidden_size=4096, num_heads=16,
    head_dim=256 (the 9B's text_config), which build_drafter()/
    build_drafter_cuda() never overrode. That happens to be exactly right
    for the 9B pack (hidden_size 4096) and silently wrong for any other
    size -- e.g. the 4B pack's hidden_size is 2560, so every reshape inside
    MTPHead.forward assumed a tensor 1.6x too wide, and the head produced
    pure noise (proposed tokens with no relation to the true continuation)
    rather than a clean shape-mismatch error, because every intermediate
    op is `.view`/`.reshape` on already-flat tensors with no shape
    assertions. Reading these off `config` makes the head correct for any
    checkpoint size, matching how attention_kwargs is threaded elsewhere.
    """
    rope = getattr(config, "rope_parameters", {}) or {}
    return dict(
        hidden_size=config.hidden_size,
        num_heads=config.num_attention_heads,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        rms_eps=config.rms_norm_eps,
        rope_theta=rope.get("rope_theta", getattr(config, "rope_theta", 1e7)),
        partial_rotary_factor=getattr(config, "partial_rotary_factor",
                                      rope.get("partial_rotary_factor", 0.25)),
        attn_output_gate=getattr(config, "attn_output_gate", True),
        # MoE MTP head only (see MTPHeadCUDA.forward's is_moe branch);
        # ignored by a dense checkpoint's MTPHead/MTPHeadCUDA. Read off
        # config rather than hardcoded, same reasoning as every other
        # value here -- a MoE checkpoint with a different top_k would
        # otherwise silently route to the wrong number of experts.
        num_experts_per_tok=getattr(config, "num_experts_per_tok", 8),
    )


def build_drafter(model, pack_dir: str, model_dir: str):
    """Load the MTP head and bind it to the base model's embedding + lm_head."""
    from qv_band.decode.mtp_cpu import load_mtp, MTPHead
    w = load_mtp(pack_dir, model_dir)
    head = MTPHead(w, **_mtp_head_kwargs(model.config))
    embed = model.get_input_embeddings()
    lm_head = model.get_output_embeddings()
    print(f"MTP head: {w.packed_bytes/1e6:.0f} MB packed")
    return MTPDrafter(head, embed, lm_head)


def build_drafter_cuda(model, pack_dir: str, model_dir: str, device: str = "cuda"):
    """CUDA counterpart of build_drafter(): MTP head on GPU-resident packs."""
    from qv_band.decode.mtp_cuda import load_mtp_cuda, MTPHeadCUDA
    w = load_mtp_cuda(pack_dir, model_dir, device=device)
    head = MTPHeadCUDA(w, device=device, **_mtp_head_kwargs(model.config))
    embed = model.get_input_embeddings()
    lm_head = model.get_output_embeddings()
    print(f"MTP head (cuda): loaded on {device}")
    return MTPDrafter(head, embed, lm_head)
