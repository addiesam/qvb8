"""MTP drafter: the target's own multi-token-prediction head, from its pack."""
TP = True                   # runs in the TP decoders through for_tp(): whole on every rank


def build(target, opts):
    if target.use_cuda:
        from qv_band.decode.mtp_drafter import build_drafter_cuda
        return build_drafter_cuda(target.model, target.pack, target.pack, device=target.device)
    from qv_band.decode.mtp_drafter import build_drafter
    return build_drafter(target.model, target.pack, target.pack)


def build_with_ngram(target, opts):
    """Its own combination (the n-gram drafts and the MTP head share one verify step)."""
    mm = getattr(opts, "min_match", None)
    if target.use_cuda:
        from qv_band.decode.mtp_drafter import build_n_gram_with_mtp_drafter_cuda
        return build_n_gram_with_mtp_drafter_cuda(target.model, target.pack, target.pack, max_ctx=opts.max_ctx,
                                                  min_match=mm, device=target.device)
    from qv_band.decode.mtp_drafter import build_n_gram_with_mtp_drafter
    return build_n_gram_with_mtp_drafter(target.model, target.pack, target.pack, max_ctx=opts.max_ctx, min_match=mm)


class _TPView:
    """The MTP drafter in the TP decoders' block protocol (run/tp_graph.py: capture_layers, observe_features, pos,
    _ctx_end, block_size, reset, propose, export / import_state, _reset_state).

    The head's true inputs are (hidden state at position q, the token at q + 1). The TP loop hands the hidden states of
    the positions it committed (observe_features, the last layer's output = the head's pre-norm input) before it hands
    the token that follows the last of them (the next propose's last_token); the rows wait here until their next token
    is known, then go to the head (MTPDrafter.observe) with its context."""

    whole_blocks = True               # the TP graphs verify k drafts or none

    def __init__(self, mtp, n_slots: int, block: int = 8):
        from qv_band.decode.mtp_drafter import MTP_CTX_WINDOW
        self.m, self.block_size = mtp, block
        self.capture_layers = [n_slots - 1]
        self.m.enable_context(MTP_CTX_WINDOW)
        self._reset_state()

    def _reset_state(self):
        self.m.hidden, self.m.ctx_k, self.m.ctx_v, self.m._pending = None, None, None, []
        self.pos, self._end, self.tokens, self._rows, self._drafts = 0, 0, [], [], []

    @property
    def _ctx_end(self) -> int:
        return self._end

    def observe_features(self, first_pos, feats):
        if first_pos != self._end:                      # rollback or a gap: start the head's context again
            self._reset_state()
        from qv_band.decode.mtp_drafter import MTP_CTX_WINDOW
        n = feats.shape[0]
        for i in range(max(0, n - MTP_CTX_WINDOW - 1), n):     # the head keeps MTP_CTX_WINDOW rows of context
            self._rows.append((first_pos + i, feats[i]))
        self._rows = self._rows[-(MTP_CTX_WINDOW + 1):]
        self._end = first_pos + n

    def reset(self, tokens):
        self.tokens, self._drafts = list(tokens), []
        self.pos = len(self.tokens)

    def _feed(self):
        ready = [(q, h) for q, h in self._rows if q + 1 < len(self.tokens)]
        if not ready:
            return
        self._rows = [(q, h) for q, h in self._rows if q + 1 >= len(self.tokens)]
        import torch
        self.m.observe(ready[0][0], torch.stack([h for _, h in ready]), [self.tokens[q + 1] for q, _ in ready])
        self.m.hidden = ready[-1][1]

    def propose(self, last_token, k, temperature=0.0, top_k=0, top_p=1.0):
        # the tokens since the last block: its accepted drafts, then last_token (at position _end - 1 + 1 = pos - 1)
        n_new = self.pos - len(self.tokens)
        if n_new > 0:
            self.tokens += self._drafts[:n_new - 1] + [int(last_token)]
        self._drafts = []
        if len(self.tokens) != self.pos:
            return [], None
        self._feed()
        self.m.pos = self.pos
        drafts, logits = self.m.propose(int(last_token), k, temperature, top_k, top_p)
        if len(drafts) != k:
            return [], None
        self._drafts = list(drafts)
        return drafts, logits

    def export_state(self):
        return {"m": self.m.export_state(), "pos": self.pos, "end": self._end, "tokens": list(self.tokens),
                "rows": [(q, h.clone()) for q, h in self._rows]}

    def import_state(self, st):
        self.m.import_state(st["m"])
        self.pos, self._end, self.tokens, self._rows = st["pos"], st["end"], list(st["tokens"]), list(st["rows"])
        self._drafts = []


def for_tp(drafter, target):
    """The drafter the TP decoders drive (the block protocol), from the one build() made."""
    return _TPView(drafter, len(target.model.model.layers))
