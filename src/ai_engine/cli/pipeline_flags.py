"""Multi-card placement as server flags (qv_band/run/placement.py reads QV_PIPELINE / QV_PIPELINE_SPLIT when the
model loads; the flags set them first thing in an entry point, like kv_offload.py).

    --pipeline auto                         every visible card, in index order (one card: no pipeline); the split is
                                            computed as below
    --pipeline cuda:0,cuda:1,...,cuda:N-1   any number of cards N >= 2, in layer order; each holds a contiguous range
                                            of decoder layers; the LAST card is the main card (embedding, norm,
                                            lm_head, drafter, sampling)
    --pipeline-split s1,...,sN-1            the first layer of cards 2..N; omitted: by weight bytes and free memory
                                            (deterministic, printed at load)
Served by the continuous-batching scheduler like one card.

Layers on another machine (qv_band/decode/remote_stage.py; the other machine runs ai_engine.cli.stage_worker):

    --pipeline HOST:PORT,local --pipeline-split s    layers 0..s-1 on the stage at HOST:PORT, layers s.. here
    --pipeline H1:P,H2:P,local --pipeline-split s,t  layers 0..s-1 on the first stage, s..t-1 on the second, t.. here
    --pipeline HOST:PORT,cuda:0,cuda:1 --pipeline-split s[,u]
                                                     the same, and the layers that run here go over this machine's
                                                     cards, as above (u: the first layer of cuda:1; omitted: by weight
                                                     bytes and free memory). Prefill of several requests then does not
                                                     overlap on the cards (stage_gate.py).
"""
from qv_band.api import device as qdev
import argparse
import os
import re
import sys


def add_flags(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--pipeline", default=None, metavar="cuda:0,cuda:1,...",
                    help="place the layers over these cards (any number >= 2; the last = main card), or 'auto' = every "
                         "visible card. "
                         "See ai_engine/cli/pipeline_flags.py")
    ap.add_argument("--pipeline-reserve-mb", type=int, default=None, metavar="MB",
                    help="memory kept free on every card for activations and KV when the split is computed (default "
                         "2048); the split follows each card's free memory, so unequal or partly used cards work")
    ap.add_argument("--pipeline-split", default=None, metavar="s1,...",
                    help="--pipeline: first layer of cards 2..N (default: by weight bytes and each card's free memory)")
    ap.add_argument("--stage-ids", action="store_true",
                    help="remote stages: send the first one the token ids of a text prompt (4 bytes a token) instead of "
                         "hidden states; its worker needs --stage-embedding. Images still send hidden states")


def auto_cards() -> str | None:
    """--pipeline auto: "cuda:0,cuda:1,..." for every visible card, None for one card or none."""
    import torch
    n = qdev.device_count()
    return ",".join(f"cuda:{i}" for i in range(n)) if n >= 2 else None


def remote_layout(pipeline: str, split: str | None) -> tuple[list, list, list]:
    """(stages, this machine's cards or [] for one card, layer indices) of a --pipeline that starts with HOST:PORT."""
    parts = [p.strip() for p in pipeline.split(",") if p.strip()]
    stages = []
    while parts and parts[0] != "local" and not parts[0].startswith("cuda:"):
        stages.append(parts.pop(0))
    cards = [] if parts == ["local"] else parts
    try:
        splits = [int(x) for x in (split or "").split(",") if x.strip()]
    except ValueError:
        splits = []
    good = (stages and all(s.rpartition(":")[0] and s.rpartition(":")[2].isdigit() for s in stages)
            and (parts == ["local"] or len(cards) >= 2 and all(re.fullmatch(r"cuda:\d+", c) for c in cards))
            and all(a < b for a, b in zip([0] + splits, splits))
            and len(splits) in (len(stages), len(stages) + max(0, len(cards) - 1)))
    if not good:
        raise SystemExit("--pipeline with remote stages: HOST:PORT[,HOST:PORT ...] and then 'local' or at least two cards "
                         "(cuda:0,cuda:1,...), together with --pipeline-split: one increasing layer index where each "
                         "stage ends, and optionally the first layer of cards 2..N")
    return stages, cards, splits


def apply_from_argv(argv=None) -> None:
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_flags(ap)
    a, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    if a.pipeline is not None and a.pipeline.strip() == "auto":
        a.pipeline = auto_cards()
        print(f"[pipeline] auto: {a.pipeline or 'one card, no pipeline'}", flush=True)
    if a.pipeline is not None and not a.pipeline.replace(" ", "").startswith("cuda:"):
        stages, cards, splits = remote_layout(a.pipeline, a.pipeline_split)
        edges = [0] + splits[:len(stages)]
        os.environ["QV_STAGES"] = ",".join(f"{s}={lo}:{hi}" for s, lo, hi in zip(stages, edges, edges[1:]))
        os.environ["QV_LAYERS_HERE"] = f"{edges[-1]}:"      # the loader reads only the layers that run here
        if a.stage_ids:
            os.environ["QV_STAGE_IDS"] = "1"
        if cards:
            os.environ["QV_PIPELINE"] = ",".join(cards)
            if a.pipeline_reserve_mb is not None:
                os.environ["QV_PIPELINE_RESERVE_MB"] = str(a.pipeline_reserve_mb)
            if splits[len(stages):]:
                os.environ["QV_PIPELINE_SPLIT"] = ",".join(map(str, splits[len(stages):]))
        return
    if a.stage_ids:
        raise SystemExit("--stage-ids needs remote stages (--pipeline HOST:PORT,...)")
    if a.pipeline is not None:
        os.environ["QV_PIPELINE"] = a.pipeline
    if a.pipeline_reserve_mb is not None:
        os.environ["QV_PIPELINE_RESERVE_MB"] = str(a.pipeline_reserve_mb)
    if a.pipeline_split is not None:
        if a.pipeline is None:
            raise SystemExit("--pipeline-split needs --pipeline")
        os.environ["QV_PIPELINE_SPLIT"] = a.pipeline_split
