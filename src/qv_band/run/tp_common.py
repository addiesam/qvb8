"""What the TP decoders share (tp_graph.StaticDecoder, tp_batch.BatchDecoder, tp_batch_spec.SpecBatchDecoder): one
decoder layer of a step, the CUDA-graph capture of their step functions, and putting a prefilled HF cache into a slot's
state. Each decoder keeps only what differs: its state layout and its own attention / Gated DeltaNet calls."""
from __future__ import annotations

from qv_band.backends import device as qdev


def layer_step(layer, st, h, gdn, attn, add_norm):
    """One decoder layer on the residual h: norm, its mixer (gdn(linear_attn, x, st) for a Gated DeltaNet layer,
    attn(self_attn, x, st) for an attention layer), residual, MLP, residual. A layer may carry the hooks qv_pre(h) and
    qv_post(h) (a model adapter's per-token maths around the layer, e.g. a loop's entry / mixer): run around it here as
    in the layer's own forward. add_norm(h, o, norm) -> (h + o, norm(h + o)) in one kernel (tp.add_norm)."""
    pre, post = getattr(layer, "qv_pre", None), getattr(layer, "qv_post", None)
    if pre is not None:
        h = pre(h)
    x = layer.input_layernorm(h)
    o = gdn(layer.linear_attn, x, st) if st[0] == "gdn" else attn(layer.self_attn, x, st)
    h, pn = add_norm(h, o, layer.post_attention_layernorm)
    h = h + layer.mlp(pn)
    return post(h) if post is not None else h



def capture_graph(dev, fn, pool=None, warm: int = 2, stream=None):
    """fn() captured as one graph of `dev` in `pool` (None: a new pool), after `warm` plain runs on the capture stream.
    stream: capture on this stream (several captures that share a pool); default a new one. Every decoder and the
    static decode engine capture through here."""
    s = stream
    if s is None:
        s = qdev.Stream(dev)
        s.wait_stream(qdev.current_stream(dev))
    with qdev.stream(s):
        for _ in range(warm):
            fn()
    s.synchronize()
    g = qdev.get(dev).graph()
    with g.capture(stream=s, pool=pool):
        fn()
    if stream is None:
        qdev.synchronize(dev)
    return g


def capture_steps(dev, step, sizes, warm: int = 2, commit=None, commit_in_warm: bool = False, between=None):
    """CUDA graphs of step(T) for every T in sizes (one memory pool), then of commit() when given. warm: plain runs
    first (commit() after each when commit_in_warm). between(stream, pool): more captures on the same stream and pool,
    before commit's (tp_graph's offload segments). Returns ({T: graph}, commit graph or None)."""
    if not qdev.get(dev).caps.graphs:               # this card has no step graphs (its backend says so):
        print(f"[tp] {qdev.get(dev).caps.name}: no step graphs, steps run eagerly", flush=True)
        return {}, None
    s = qdev.Stream(dev)
    s.wait_stream(qdev.current_stream(dev))
    pool, graphs = None, {}
    for T in sorted(set(sizes)):
        if commit_in_warm and commit is not None:
            with qdev.stream(s):
                for _ in range(warm):
                    step(T)
                    commit()
            g = capture_graph(dev, lambda: step(T), pool, 0, s)
        else:
            g = capture_graph(dev, lambda: step(T), pool, warm, s)
        pool = g.pool()
        graphs[T] = g
    if between is not None:
        between(s, pool)
    cg = None
    if commit is not None:
        cg = capture_graph(dev, commit, pool, 1, s)
    qdev.synchronize(dev)
    return graphs, cg


def load_slot_state(state, cache, b: int, n: int) -> None:
    """Slot b's state := the first n positions of a prefilled HF cache (conv and recurrent states of Gated DeltaNet
    layers, K / V of attention layers)."""
    for li, st in enumerate(state):
        L = cache.layers[li]
        if st[0] == "gdn":
            st[1][b].copy_(L.conv_states[0][0])
            st[2][b].copy_(L.recurrent_states[0][0].float())
        else:
            st[1].load(b, L.keys[:, :, :n], L.values[:, :, :n])
