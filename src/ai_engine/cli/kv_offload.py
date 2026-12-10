"""KV-cache and saved-prefix placement as server flags. The engine reads the QV_* variables they set once, at import,
so call apply_from_argv() first thing in an entry point. Set the flags, not the variables.

    --kv-window N        the own decoders (TP / one card): the newest N KV positions per layer on the card, older ones
                         in this machine's host RAM (nothing is refused); not given: the decoder's default
    --kv-host            Qwen4 / Inkling: KV blocks, the CUDA-graph KV and the indexer keys rest in pinned host RAM
                                                                           -> QV_KV_HOST
    --static-ctx N       CUDA-graph decoders: tokens per slot (a longer context decodes eagerly) -> QV_STATIC_MAX_LEN
                         (slots decoded together = --max-live)             -> QV_STATIC_SLOTS
    --expert-host IDS    MoE (the shared qvb8 expert stack): these experts (global ids: 1,5,15,23 or 100-127) keep their
                         packed ids in pinned host RAM, read over PCIe by the fused kernel  -> QV_EXPERT_HOST
    --prefix-store gpu|host|shared  where saved prompt prefixes live: on the card, in pinned host RAM, or one /dev/shm
                         pool shared by every server of the machine with the same pack (--prefix-shared-gb,
                         --prefix-shared-name)                             -> QV_PREFIX_STORE, QV_PREFIX_SHARED_*
    --prefix-backup URL  shared: a prefix store holding copies (the DRAM PC: ai_engine.servers.prefix_store)
    --prefix-checkpoint-every N  mid-prompt checkpoints on a grid of N tokens  -> QV_PREFIX_CKPT_EVERY
    --prefix-state exact|qvb8  a checkpoint's linear-attention state: fp32, or the KV codec at the model's tau
                                                                           -> QV_PREFIX_STATE
"""
import argparse
import os
import sys


def add_flags(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--kv-window", default=None, metavar="N",
                    help="the newest N KV positions per layer on the card, older ones in host RAM (see ai_engine/cli/kv_offload.py)")
    ap.add_argument("--kv-host", action="store_true", default=None,
                    help="packed KV that attention no longer reads -> pinned host RAM (see ai_engine/cli/kv_offload.py)")
    ap.add_argument("--expert-host", default=None, metavar="IDS",
                    help="MoE: these experts (global ids, e.g. 1,5,15,23 or 100-127) live in pinned host RAM in every layer "
                         "(see ai_engine/cli/kv_offload.py)")
    ap.add_argument("--static-ctx", type=int, default=None, metavar="N",
                    help="CUDA-graph decode: tokens per slot (default 32768; longer contexts decode eagerly). With --kv-host the "
                         "ids rest in host RAM, so N costs host RAM only (a few KiB per token per card)")
    ap.add_argument("--prefix-checkpoint-every", type=int, default=None, metavar="N",
                    help="mid-prompt checkpoints on a grid of N tokens (a multiple of --prefill-chunk; default >= 8192), exact states")
    ap.add_argument("--prefix-state", choices=("exact", "qvb8"), default=None,
                    help="checkpointed linear-attention state: exact fp32 (default) or qvb8 at the model's tau "
                         "(see ai_engine/cli/kv_offload.py)")
    ap.add_argument("--prefix-store", choices=("gpu", "host", "shared"), default=None,
                    help="saved prompt prefixes of the scheduler: gpu (default), pinned host RAM, or one host-RAM pool "
                         "shared by every server on the machine (see ai_engine/cli/kv_offload.py)")
    ap.add_argument("--prefix-shared-gb", type=float, default=None,
                    help="size of the prefix store in GiB: the shared pool (default 12), or the stored-prefix cache of an engine-owned model (default 8)")
    ap.add_argument("--prefix-backup", default=None, metavar="URL",
                    help="--prefix-store shared: a prefix store holding copies (the DRAM PC); prefixes it holds are evicted "
                         "here first, so a small pool loses nothing")
    ap.add_argument("--prefix-shared-name", default=None,
                    help="--prefix-store shared: the pool's name in /dev/shm (default qv_prefix_<pack folder>); the "
                         "launcher creates <name>.arena so its RAM is not charged to one server")


def apply_from_argv(argv=None) -> None:
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_flags(ap)
    a, _ = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    if a.kv_window is not None and not (a.kv_window.isdigit() and int(a.kv_window) >= 1):
        raise SystemExit(f"--kv-window {a.kv_window!r}: a token count >= 1")
    if a.kv_host:
        os.environ["QV_KV_HOST"] = "1"
    if a.expert_host is not None:
        import re
        if not re.fullmatch(r"\s*\d+(-\d+)?(\s*,\s*\d+(-\d+)?)*\s*", a.expert_host):
            raise SystemExit(f"--expert-host {a.expert_host!r}: expected expert ids like 1,5,15,23 or 100-127")
        os.environ["QV_EXPERT_HOST"] = a.expert_host.replace(" ", "")
    if a.static_ctx is not None:
        os.environ["QV_STATIC_MAX_LEN"] = str(a.static_ctx)
    ml = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ml.add_argument("--max-live", type=int, default=0)
    live = ml.parse_known_args(sys.argv[1:] if argv is None else argv)[0].max_live
    if live > 0:                                    # one setting: the CUDA-graph decode has as many slots as live requests
        os.environ["QV_STATIC_SLOTS"] = str(live)
    if a.prefix_store is not None:
        os.environ["QV_PREFIX_STORE"] = a.prefix_store
    if a.prefix_backup is not None:
        os.environ["QV_PREFIX_BACKUP"] = a.prefix_backup
    if a.prefix_shared_name is not None:
        os.environ["QV_PREFIX_SHARED_NAME"] = a.prefix_shared_name
    if a.prefix_shared_gb is not None:
        os.environ["QV_PREFIX_SHARED_GB"] = os.environ["QV_TARGET_PREFIX_GB"] = str(a.prefix_shared_gb)
    if a.prefix_state is not None:
        os.environ["QV_PREFIX_STATE"] = a.prefix_state
    if a.prefix_checkpoint_every is not None:
        if a.prefix_checkpoint_every < 1:
            raise SystemExit("--prefix-checkpoint-every: a token count >= 1")
        os.environ["QV_PREFIX_CKPT_EVERY"] = str(a.prefix_checkpoint_every)

