"""n-gram drafter: copies the continuation of the last matching span of the request (no model, no card)."""


def build(target, opts):
    from qv_band.decode.ngram_draft import NGramDrafter
    return NGramDrafter(max_ctx=opts.max_ctx)
