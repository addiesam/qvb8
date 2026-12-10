"""Speculative decoding: the drafters the decoders can use (the decoders are run/tp_* and each model's own forward).

    drafters/         the plug-in table (--drafter): n-gram, dflash, mtp, dspark, deeponet
    dflash_draft.py   DFlash / DFlash 2 block drafter: a separately trained draft model fed by intermediate target-
                      layer outputs (the decoder captures them in prefill and verify). Optionally qvb8-packed.
    ngram_draft.py    n-gram / prompt-lookup drafter, needs no draft model at all
"""
