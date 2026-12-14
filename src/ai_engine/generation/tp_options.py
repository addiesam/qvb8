"""The tensor parallel options of the language model server (qv_band engine/tp_service.TPOptions). Every process that
torchrun starts reads the same ones."""
from __future__ import annotations

import os


def add_flags(ap) -> None:
    g = ap.add_argument_group("tensor parallel (torchrun --nproc-per-node N -m ai_engine.cli.serve llm PACK --tp ...)")
    g.add_argument("--tp", action="store_true", help="split the model over the processes that torchrun started, one for "
                   "each card. The first one answers requests. --ctx-size is the length of each request's buffers "
                   "(default: the model's own limit). --max-live N: requests computed together (default 1: one at a "
                   "time, the fastest for one user, with saved prefixes and pictures). --kv-window N and --prefix-checkpoint-every N (default 8192) work "
                   "as without --tp. The other flags here are for models of the common TP loader")
    g.add_argument("--tp-timeout", type=float, default=600.0, metavar="S", help="the longest a process waits for "
                   "another before it is taken for hung and the server ends (default 600). Time without requests does "
                   "not count: the first process keeps sending to the others")
    g.add_argument("--tp-weights", metavar="A,B,...", help="the share of each card, for example 0.55,0.45 (default: equal)")
    g.add_argument("--draft-split", action="store_true", help="split the drafter over the cards too (default: all of it "
                   "on every card)")
    g.add_argument("--prefix-max", type=int, default=8, metavar="N", help="saved states per card, in host memory")
    g.add_argument("--pp", action="store_true", help="one pipeline stage per machine and TP inside each machine, for slow "
                   "links. The last machine answers. Layers of each stage: QV_TP_PP_LAYERS=20,44")


def from_args(args, params):
    """TPOptions, or None without --tp. Settings that TP cannot follow stop the start."""
    from qv_band.api import set_peer_timeout
    set_peer_timeout(args.tp_timeout)          # every process, before its groups are made
    given = [f for f in ("tp_weights", "draft_split", "pp") if getattr(args, f)]
    if not args.tp:
        if given:
            raise SystemExit("these flags need --tp: " + ", ".join("--" + f.replace("_", "-") for f in given))
        return None
    for used, text in ((os.environ.get("QV_PIPELINE"), "--pipeline"), (os.environ.get("QV_STAGES"), "--pipeline HOST:PORT")):
        if used:
            raise SystemExit(f"--tp does not work with {text}")
    if args.pp and (args.draft_split or args.tp_weights):
        raise SystemExit("--pp does not work with --draft-split (the drafter is whole on each card of the last stage) or "
                         "--tp-weights")
    from qv_band.api import TPOptions
    drafts, window, slots = params.draft_k > 0, args.kv_window, args.max_live or 1
    from qv_band.api import drafters
    tp_drafters = [n for n in drafters.TABLE if getattr(drafters.plugin(n), "TP", False)]
    # a model with its own TP may take these; the common TP loader stops the start with them
    problems = [text for used, text in (
        (params.kv_cache != "qvb8", f"--kv-cache {params.kv_cache}: its KV is qvb8"),
        (drafts and params.drafter not in tp_drafters,
         f"--drafter {params.drafter}: the TP decoders draft with {', '.join(tp_drafters)} (--draft 0: no drafter)"),
        (window is not None and not window.isdigit(), f"--kv-window {window}: it needs a number of positions"),
        (window is not None and slots > 1 and not args.pp, "--kv-window with --max-live above 1: only one request at a "
         "time, or --pp, can keep older KV in host memory"),
        (params.prefill_linear != "qvb8", f"--prefill-linear {params.prefill_linear}")) if used]
    return TPOptions(problems=tuple(problems), slots=slots, ctx=params.ctx_size, pp=args.pp, draft_split=args.draft_split,
                     weights=tuple(float(x) for x in args.tp_weights.split(",")) if args.tp_weights else None,
                     drafter=params.draft_model if drafts else None, drafter_kind=params.drafter,
                     draft_k=params.draft_k if drafts else None,
                     kv_window=int(window) if window is not None and window.isdigit() else None,
                     prefix_grid=args.prefix_checkpoint_every or 8192, prefix_max=args.prefix_max,
                     prefill_chunk=int(params.prefill_chunk))


__all__ = ["add_flags", "from_args"]
