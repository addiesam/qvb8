"""Runtime K/V cache storage, one file per concern.

    codec.py        the certified codec: each (block, head) at the fewest bits (6..16) within tau
    pages.py        the card page pool the closed blocks live in (exact width, no padding)
    block_qkv.py    the paged store a model's own forward uses (engine/static_decode.py: the TP decoders' one)

The retired rANS experiment's measured reason this package uses no entropy coding -- see ../entropy/, which is the
retired rANS experiment.
"""
