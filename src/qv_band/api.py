"""The names that other projects (ai_engine) use. They import only from here:

    from qv_band.api import load_qv_model, device as qdev

Importing this module loads nothing else, not even torch: a name is looked up when it is asked for. Inside qv_band, code
imports from the module that has the name. A name that is moved or renamed inside qv_band keeps its name here;
ai_engine/tests/test_public_names.py refuses every other import, and qv_band/tests/test_api.py checks that each name
exists. "module:name" is a name in a module; without ":" it is the module itself."""
from __future__ import annotations

import importlib

EXPORTS = {
    # Hardware, memory and errors
    "caps_for": "qv_band.backends:caps_for",
    "device": "qv_band.backends.device",
    "memory_report": "qv_band.backends:memory_report",
    "run_on": "qv_band.backends:run_on",
    "backend_of": "qv_band.backends:open",
    "start": "qv_band.backends:start",
    "detect": "qv_band.backends.base:detect",
    "qvb8_kernels": "qv_band.backends.cuda.qvb8:ext",
    "qvb8r_kernels": "qv_band.backends.cuda.qvb8r:ext",
    "tls": "qv_band.common.tls",
    "get_format": "qv_band.common.formats:get_format",
    "check_devices": "qv_band.common.recover:check_devices",
    "clear_frames": "qv_band.common.recover:clear_frames",
    "free_memory": "qv_band.common.recover:free_memory",
    "is_oom": "qv_band.common.recover:is_oom",
    # Language models
    "NGramWithDFlashDrafter": "qv_band.decode.dflash_draft:NGramWithDFlashDrafter",
    "build_dflash_drafter": "qv_band.decode.dflash_draft:build_dflash_drafter",
    "find_dflash_draft": "qv_band.decode.dflash_draft:find_dflash_draft",
    "find_dflash_pack_for": "qv_band.decode.dflash_draft:find_dflash_pack_for",
    "suggest_dflash_draft": "qv_band.decode.dflash_draft:suggest_dflash_draft",
    "NGramDrafter": "qv_band.decode.ngram_draft:NGramDrafter",
    "drafters": "qv_band.decode.drafters",
    "chat_format": "qv_band.engine.chat_format",
    "TargetStageHost": "qv_band.engine.target_stage:StageHost",     # stages of a model with its own forward
    "config_tag": "qv_band.decode.shared_prefix:config_tag",
    "pack_signature": "qv_band.decode.shared_prefix:pack_signature",
    "store_from_env": "qv_band.decode.shared_prefix:store_from_env",
    "HEARTBEAT_INTERVAL_S": "qv_band.engine.serve_text:HEARTBEAT_INTERVAL_S",
    "IncStreamer": "qv_band.engine.serve_text:IncStreamer",
    "PREFIX_MIN": "qv_band.engine.serve_text:PREFIX_MIN",
    "PREFIX_TAIL": "qv_band.engine.serve_text:PREFIX_TAIL",
    "REQ_ID": "qv_band.engine.serve_text:REQ_ID",
    "decode_text": "qv_band.engine.serve_text:decode_text",
    "bytes_of": "qv_band.engine.serve_text:bytes_of",
    "ckpt_every_for": "qv_band.engine.serve_text:ckpt_every_for",
    "mem_groups": "qv_band.engine.serve_text:mem_groups",
    "find_adapter": "qv_band.engine.adapter:find_adapter",
    "TPOptions": "qv_band.engine.tp_service:TPOptions",
    "tp_answers": "qv_band.engine.tp_service:answers",
    "set_peer_timeout": "qv_band.parallel.group:set_peer_timeout",
    "TargetBatchEngine": "qv_band.engine.target_engine:TargetBatchEngine",
    "tolerate_autotune_launch_oom": "qv_band.backends.cuda.autotune_oom:tolerate_autotune_launch_oom",
    "plan_layers": "qv_band.run.layer_plan:plan_layers",
    "home_device": "qv_band.run.placement:home_device",
    "requested": "qv_band.run.placement:requested",
    "load_qv_model": "qv_band.run.run_inference:load_qv_model",
    "resolve_module": "qv_band.run.run_inference:resolve_module",
    "Link": "qv_band.run.stage_link:Link",
    "StageFailed": "qv_band.run.stage_link:StageFailed",
    "StageLost": "qv_band.run.stage_link:StageLost",
    "accept": "qv_band.run.stage_link:accept",
    "listen": "qv_band.run.stage_link:listen",
    "bind_loaded": "qv_band.run.start_plan:bind_loaded",
    "bind_parts": "qv_band.run.start_plan:bind_parts",
    "allocated_now": "qv_band.run.start_plan:allocated_now",
    "note_grown": "qv_band.run.start_plan:note_grown",
    "note_held": "qv_band.run.start_plan:note_held",
    "device_memory": "qv_band.run.start_plan:device_memory",
    "local_memory": "qv_band.run.start_plan:local_memory",
    "PlanError": "qv_band.core:PlanError",
    "add_remote_memory": "qv_band.run.start_plan:add_remote_memory",
    "only_check": "qv_band.run.start_plan:only_check",
    # Tensor Parallel
    "guard": "qv_band.parallel.guard",
    "weight_source": "qv_band.run.weight_source",
    "keeps_page_cache": "qv_band.run.weight_source:keeps_page_cache",
    # Image, video, voice and embedding models
    "ModuleOp": "qv_band.layers.bind:ModuleOp",
    "bind": "qv_band.layers.bind:bind",
    "pin_exact": "qv_band.common.pinned:pin_exact",
    "kv_format_tag": "qv_band.kv.pages:format_tag",
    # Packed formats
    "QVBandExpertsV8": "qv_band.formats.qvb8.backends_experts:QVBandExpertsV8",
    "require_fp16_tables": "qv_band.formats.qvb8.escape_split:require_fp16_tables",
    "QVBandLinearV8": "qv_band.formats.qvb8.module:QVBandLinearV8",
    "enable_bf16_gemm": "qv_band.formats.qvb8.module:enable_bf16_gemm",
    "footprint_report": "qv_band.formats.qvb8.module:footprint_report",
    "QVBandLinearV8R": "qv_band.formats.qvb8r.module:QVBandLinearV8R",
}


def __getattr__(name: str):
    target = EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"qv_band.api has no name {name!r}")
    module, _, attribute = target.partition(":")
    found = importlib.import_module(module)
    return getattr(found, attribute) if attribute else found


def __dir__():
    return sorted(EXPORTS)
