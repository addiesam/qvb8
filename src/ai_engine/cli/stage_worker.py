"""Stage worker: runs a range of decoder layers of a pack for a main server on another machine
(qv_band/decode/remote_stage.py; design: qv_band/design_doc/engine_architecture.md section 9).

    python -m ai_engine.cli.serve llm-stage PACK --stage-port 8081 --stage-layers 0:12 [the server's model flags]

Started through scripts/lib/keep_running.sh, the worker starts again after a crash, and the main server connects to it
again by itself:

    scripts/lib/keep_running.sh tcp:8081 .venv/bin/python -m ai_engine.cli.serve llm-stage PACK --stage-port 8081 ...

Then, on the main machine:

    scripts/qwen_server.sh --pipeline HOST:8081,local --pipeline-split 12

Both read the same pack with the same --dtype and --kv-* flags. Each loads only its own layers; the worker loads
no drafter and samples nothing. With --stage-embedding here (layers from 0) and --stage-ids on the main server, the
worker also loads the token embedding, and text goes over the link as token ids. Several cards on the worker: add
--pipeline cuda:0,cuda:1. Set the same QV_POOL_TOKEN on both machines: without it, any machine that reaches the port can
use the stage. The link is encrypted only with QV_TLS_*.
"""
import argparse

import os
import sys

from ai_engine.cli import kv_offload, pipeline_flags

kv_offload.apply_from_argv()          # must precede the first qv_band.kv import
pipeline_flags.apply_from_argv()      # --pipeline cuda:0,cuda:1: the stage's own cards


def _layers_from_argv() -> None:
    """--stage-layers a:b -> QV_LAYERS_HERE=a:b,only, before the loader is imported: only those layers are read."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--stage-layers", default=None)
    ap.add_argument("--stage-embedding", action="store_true")
    a, _ = ap.parse_known_args(sys.argv[1:])
    if a.stage_embedding and not (a.stage_layers or "").startswith("0:"):
        raise SystemExit("--stage-embedding: only a worker that starts at layer 0 uses the token embedding")
    if a.stage_layers:
        os.environ["QV_LAYERS_HERE"] = f"{a.stage_layers},{'embed' if a.stage_embedding else 'only'}"


_layers_from_argv()

from ai_engine.cli.llm import tolerate_autotune_launch_oom  # noqa: E402


def main() -> None:
    tolerate_autotune_launch_oom()
    from ai_engine.generation import add_generation_args, load_qvb8_llm, params_from_args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="self-contained pack folder (the same pack as the main server)")
    ap.add_argument("--stage-port", type=int, required=True)
    ap.add_argument("--stage-host", default="0.0.0.0")
    ap.add_argument("--stage-layers", required=True, metavar="a:b", help="decoder layers a..b-1 run here")
    ap.add_argument("--stage-embedding", action="store_true",
                    help="also load the token embedding (layers from 0): the main server's --stage-ids needs it")
    kv_offload.add_flags(ap)
    pipeline_flags.add_flags(ap)
    add_generation_args(ap)
    ap.set_defaults(drafter="n-gram")           # a stage never drafts: no drafter is loaded or asked for
    args = ap.parse_args()
    a, _, b = args.stage_layers.partition(":")
    if not (a.isdigit() and b.isdigit()):
        raise SystemExit("--stage-layers a:b")
    args.draft_k = 0
    params = params_from_args(args)
    llm = load_qvb8_llm(args.model, params, verbose=True)
    if os.environ.get("QV_PREFIX_STORE") == "shared":
        # this machine's pool for the stage's layers of saved prefixes (the main server keeps its own layers in its pool)
        from qv_band.api import config_tag, pack_signature
        os.environ["QV_PREFIX_SHARED_TAG"] = config_tag(pack_signature(str(llm.bundle.pack)), params.effective_kv_tau,
                                                        int(params.kv_residual), str(llm.model.dtype), args.stage_layers,
                                                        __import__("qv_band.api", fromlist=["kv_format_tag"]).kv_format_tag())
        os.environ.setdefault("QV_PREFIX_SHARED_NAME", "qv_prefix_" + os.path.basename(str(llm.bundle.pack).rstrip("/"))
                              + "_stage" + args.stage_layers.replace(":", "-"))
    part = getattr(llm.model, "stage_part", None)
    if part is None:
        raise SystemExit("llm-stage: only a model with its own forward serves layers for another machine (the TP "
                         "decoder uses --pp)")
    from qv_band.api import TargetStageHost
    TargetStageHost(part, int(a), int(b)).serve(args.stage_port, args.stage_host)


if __name__ == "__main__":
    raise SystemExit("start it with: python -m ai_engine.cli.serve llm-stage ...")
