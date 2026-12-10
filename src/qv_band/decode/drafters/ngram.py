"""n-gram drafter: copies the continuation of the last matching span of the request (no model, no card)."""


def build(target, opts):
    from qv_band.decode.ngram_draft import make_ngram_drafter
    return make_ngram_drafter(opts.max_ctx, getattr(opts, "min_match", None))
