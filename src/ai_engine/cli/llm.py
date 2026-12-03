"""Serve an LLM.

Run exactly like the server it wraps:

    python -m ai_engine.cli.serve llm PACK --host ... --port ...   (several cards: add --pipeline cuda:0,cuda:1)
"""
from __future__ import annotations

from ai_engine.cli import kv_offload, pipeline_flags
kv_offload.apply_from_argv()
pipeline_flags.apply_from_argv()      # --kv-offload ...: must precede the first qv_band.kv import


def tolerate_autotune_launch_oom() -> None:
    """qv_band.api.tolerate_autotune_launch_oom; imported when called, after the flags above are applied."""
    from qv_band.api import tolerate_autotune_launch_oom as apply
    apply()


def main() -> None:
    tolerate_autotune_launch_oom()
    from ai_engine.servers.llm_server import main as server_main
    server_main()
