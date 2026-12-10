"""ai_engine: serve language models from QVB8 packs.

    runtime/     device resolution, memory ceiling, sampling presets (knows nothing about formats or servers)
    web/         the HTTP request handler the servers share
    generation/  the text-generation core: GenParams, model load, drafter selection
    servers/     the LLM server, the router and the prefix store
    cli/         the serve entry point and the terminal chat client
"""
from ai_engine.runtime import (          # noqa: F401
    DEVICE_CHOICES, DevicePlan, accelerator_stats, add_memory_limit_arg,
    apply_unified_memory_limit, has_unified_memory, load_timed,
    prepare_inference, resolve_device, resolve_sampling, rss_gb,
    sampling_preset, valid_device, vram_abort_check, vram_used_bytes,
)
from ai_engine.web import QVHTTPHandler    # noqa: F401

__all__ = [
    "DEVICE_CHOICES", "DevicePlan", "QVHTTPHandler", "accelerator_stats",
    "add_memory_limit_arg", "apply_unified_memory_limit", "has_unified_memory",
    "load_timed", "prepare_inference", "resolve_device", "resolve_sampling",
    "rss_gb", "sampling_preset", "valid_device", "vram_abort_check",
    "vram_used_bytes",
]