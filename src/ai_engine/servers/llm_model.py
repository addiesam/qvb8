"""The LLM server's model: load a pack, build prompts in the model's chat format, generate one request.

Model-independent: the model family's differences come from its adapter and chat format (qv_band)."""
from __future__ import annotations
from qv_band.api import device as qdev
from qv_band.api import free_memory

import json
import os
import queue
import sys
import time


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from ai_engine.runtime.memlimit import rss_gb
from qv_band.decode.spec_decode import decode_text
from ai_engine.generation.gen_core import GenParams, build_drafter, run_generate
from ai_engine.generation.loader import load_qvb8_llm
from ai_engine.servers import llm_runtime as _rt
from ai_engine.servers.llm_runtime import (STATE, BatchScheduler, _REST_TRIM, _enter_home, _maybe_empty_cache,
                                          _rest_trim, _ts)

def load(model_dir: str, think: bool, params: "GenParams"):
    """Load the model and stash a base GenParams + ModelBundle in STATE.

    The three steps -- apply_kv_shadow, load_model, build_drafter -- live in
    ai_engine.generation.loader so every caller does them identically; this
    function is now just: load it, keep the result, print the server's banner.

    A drafter that cannot be built stops the server with an error (no fallback).
    """
    llm = load_qvb8_llm(model_dir, params, verbose=True)
    bundle, drafter_obj, shadow = llm.bundle, llm.drafter, llm.shadow

    print(f"[serve] backend {bundle.gpu_dev or 'cpu'}   pack {bundle.pack}",
          flush=True)
    if getattr(bundle.model, "_qv_batch_target", False):
        print(f"[serve] KV cache: the model adapter's own ({getattr(bundle.model, '_qv_kv_desc', 'bf16')})", flush=True)
    else:
        print(f"[serve] KV cache: {params.describe_kv()}", flush=True)

    STATE.update(
        model=bundle.model, tok=bundle.tok, pack=bundle.pack, think=think,
        bundle=bundle, params=params,
        cuda=bundle.use_gpu, gpu_dev=bundle.gpu_dev,
        # The drafter actually built: "dflash" falls back to n-gram for a
        # model that has no DFlash draft model.
        drafter_name=(params.drafter if params.drafter not in ("dflash", "n-gram_with_dflash")
                      or hasattr(drafter_obj, "fork") or drafter_obj is None
                      else "n-gram"),
        drafter_obj=drafter_obj,
        # loose keys kept for /health JSON + backward-compatible reads
        ctx_size=params.ctx_size, max_memory_gb=params.max_memory_gb,
        kv_cache=params.kv_cache, kv_tau=params.effective_kv_tau,
        int8_kv=params.int8_kv, **shadow,
        temperature=params.temperature, top_k=params.top_k, top_p=params.top_p)

    # Continuous-batching scheduler (real multi-request parallel serving)
    # -- only wired up when this server's own config matches what
    # speculative_generate_batched actually supports: qvb8_resident (the
    # per-slot KV cache rewrite this backs onto). Every other config keeps
    # using the old STATE["lock"]-serialised path unchanged -- see
    # BatchScheduler's own docstring above for the full scope rationale.
    # A fresh drafter instance is needed PER SLOT (drafters
    # are stateful/per-sequence), so the scheduler gets a FACTORY
    # (build_drafter called again on demand), not the single shared
    # drafter_obj every other path reuses.
    STATE["scheduler"] = None
    # Pipeline placement over N cards (QV_PIPELINE, --pipeline) is served by the scheduler too: every per-slot cache
    # tensor lives on its layer's card (BandedKVLayer._adopt_device / add_slot) and drafter taps are gathered on the
    # main card (unified_scheduler.md section 4).
    _pipeline = bool(os.environ.get("QV_PIPELINE", "").strip())      # N-card placement: served by the scheduler too
    if getattr(bundle.model, "_qv_batch_target", False):
        # engine/target_engine runs the model whole on one card (its prefixes do use the machine pool):
        # N-card placement and remote stages are BandedKVCache features.
        for _env, _flag in (("QV_PIPELINE", "--pipeline"), ("QV_STAGES", "--pipeline HOST:PORT")):
            if os.environ.get(_env, "").strip():
                raise SystemExit(f"{_flag}: not supported for a model adapter target ({type(bundle.model).__name__})")
    if params.qvb8_resident and not _rt._SCHEDULER_OFF:
        from qv_band.api import ckpt_every_for
        try:
            ckpt_every_for(int(params.prefill_chunk))
        except ValueError as e:
            raise SystemExit(str(e))
    # --prefix-state qvb8: the checkpointed linear-attention state at the MODEL's tau, read here from the pack manifest
    # and handed to the engine (QV_PREFIX_STATE_TAU, internal). Heads that cannot meet it in 16 bits stay exact.
    if os.environ.get("QV_PREFIX_STATE", "exact") == "qvb8" and not params.qvb8_resident:
        print("[prefix] --prefix-state qvb8 has no effect here: the KV cache is not qvb8 (no prefix checkpoints of the "
              "linear-attention state) -- exact", flush=True)
        os.environ["QV_PREFIX_STATE"] = "exact"
    if os.environ.get("QV_PREFIX_STATE", "exact") == "qvb8":
        try:
            with open(os.path.join(str(bundle.pack), "manifest.json")) as _f:
                _ptau = json.load(_f).get("tau")
        except OSError as e:
            raise SystemExit(f"--prefix-state qvb8: cannot read the pack manifest for the model's tau ({e})")
        if not _ptau:
            raise SystemExit(f"--prefix-state qvb8: {bundle.pack}/manifest.json has no tau")
        os.environ["QV_PREFIX_STATE_TAU"] = str(float(_ptau))
    else:
        os.environ.pop("QV_PREFIX_STATE_TAU", None)
    if os.environ.get("QV_PREFIX_STORE") == "shared":
        # One pool per machine for every server with the SAME configuration (decode/shared_prefix.py): its name comes
        # from everything that decides a saved slot's bytes.
        if not (params.qvb8_resident and not _rt._SCHEDULER_OFF):
            raise SystemExit("--prefix-store shared needs the scheduler (--kv-cache qvb8, no --no-scheduler)")
        # A split model (remote stages): this pool holds the layers that run HERE, each stage worker keeps its layers in
        # its own machine's pool (start it with --prefix-store shared too). The pool's fingerprint and the transfer
        # signature carry the split, so a whole-model server never meets these partial entries.
        # ... and the tensor-parallel processes (engine/proc_tp): an entry then holds one share per rank, never readable by a
        # server with another rank count
        _split = (os.environ.get("QV_STAGES", "").strip(), os.environ.get("QV_LAYERS_HERE", "").strip(),
                  *((f"tp{os.environ['WORLD_SIZE']}",) if int(os.environ.get("WORLD_SIZE", "1")) > 1 else ()))
        from qv_band.api import config_tag, pack_signature
        from qv_band.api import ckpt_every_for
        _dm = str(getattr(params, "draft_model", "") or "")
        os.environ["QV_PREFIX_SHARED_TAG"] = config_tag(
            pack_signature(str(bundle.pack)), os.environ.get("QV_PREFIX_STATE_TAU"), params.effective_kv_tau, int(params.kv_residual),
            int(params.prefill_chunk), ckpt_every_for(int(params.prefill_chunk)), str(getattr(bundle.model, "dtype", "")),
            os.environ.get("QV_PIPELINE", ""), params.drafter, pack_signature(_dm) if _dm else "",
            int(params.draft_ctx), int(params.draft_k), _split)
        # Between MACHINES only what decides a saved prefix's bytes must match: not the prefill chunk (checkpoints sit
        # on the grid, the same positions for 512 and 12288) nor the card layout.
        _xparts = (pack_signature(str(bundle.pack)), os.environ.get("QV_PREFIX_STATE_TAU"), params.effective_kv_tau,
                   int(params.kv_residual), ckpt_every_for(int(params.prefill_chunk)),
                   params.drafter,                   # (model dtype: cast at restore, shared_prefix.get)
                   pack_signature(_dm) if _dm else "",      # (drafter context length: speed only)
                   *((_split,) if any(_split) else ()))
        os.environ["QV_PREFIX_XFER_SIG"] = config_tag(*_xparts)
        print(f"[prefix] transfer signature {os.environ['QV_PREFIX_XFER_SIG']} = {_xparts}", flush=True)
        if not os.environ.get("QV_POOL_TOKEN"):
            print("[prefix] WARNING: QV_POOL_TOKEN is not set: /v1/pool/export, /piece and /pull are open to the LAN "
                  "(saved prefixes hold prompt token ids). Set the same token on servers, router and prefix store.",
                  flush=True)
        os.environ.setdefault("QV_PREFIX_SHARED_NAME", "qv_prefix_" + os.path.basename(str(bundle.pack).rstrip("/"))
                              + ("_main" + _split[1].rstrip(":").replace(":", "-") if any(_split) else ""))
        if any(_split):
            os.environ["QV_PREFIX_LOCAL_ONLY"] = "1"       # partial entries: not exported, not mirrored
        from qv_band.api import store_from_env
        try:
            store_from_env()                   # opens (or creates) the pool now: a mismatch stops the server at start
        except (ValueError, OSError) as e:
            raise SystemExit(f"--prefix-store shared: {e}")
        if os.environ.get("QV_PREFIX_BACKUP"):
            from ai_engine.servers.pool_xfer import start_backup_watch
            start_backup_watch(os.environ["QV_PREFIX_BACKUP"])
    if os.environ.get("QV_STAGES", "").strip():
        # Layers on another machine (--pipeline HOST:PORT,local): the scheduler is the only path that serves them.
        if not (params.qvb8_resident and not _rt._SCHEDULER_OFF):
            raise SystemExit("--pipeline with a remote stage needs the scheduler (--kv-cache qvb8, no --no-scheduler)")
        from qv_band.api import attach_from_env
        attach_from_env(bundle.model)
    _target = bool(getattr(bundle.model, "_qv_batch_target", False))     # adapter with its own forward
    if _target and _rt._SCHEDULER_OFF:
        raise SystemExit("--no-scheduler: this model runs its own forward, and only the scheduler serves it")
    if STATE.get("vision") and not getattr(bundle.model, "takes_pictures", True):
        print("[serve] pictures: off, this TP mode does not take them (--tp-slots 1 without --pp does)", flush=True)
        STATE["vision"] = False
    if (params.qvb8_resident or _target) and not _rt._SCHEDULER_OFF:
        # A DFlash drafter carries gigabytes of weights: every slot gets a
        # fork() of the one already built (shared weights, own context)
        # instead of loading the draft model once per concurrent request.
        if params.draft_k > 0 and hasattr(drafter_obj, "fork"):
            drafter_factory = drafter_obj.fork
        else:
            drafter_factory = (
                (lambda: build_drafter(params.drafter, bundle,
                                       max_ctx=params.draft_ctx, params=params))
                if params.draft_k > 0 else None)
        scheduler = BatchScheduler(
            bundle.model, bundle.tok, drafter_factory, params.draft_k,
            params.effective_kv_tau, params.kv_residual,
            prefill_chunk=params.prefill_chunk, limits=STATE.get("limits"))
        lim, most = scheduler.limits, scheduler.max_live()
        if lim.any() or most:
            print(f"[serve] admission: at most {most or 'any number of'} live requests, "
                  f"{lim.max_live_tokens or 'any number of'} live tokens (prompt + output), "
                  f"{lim.max_queue or 'any number'} waiting, wait limit {lim.queue_wait_s or 'none'} s", flush=True)
        else:
            print("[serve] admission: no limits (--max-live / --max-live-tokens / --max-queue / --queue-wait set them): "
                  "every request starts at once, as far as memory allows", flush=True)
        scheduler.start()
        STATE["scheduler"] = scheduler
        print("[serve] scheduler ACTIVE "
              f"({type(bundle.model).__name__ + ', its own forward' if _target else 'qvb8_resident'}): "
              + ("one request at a time" if most == 1 else "concurrent requests share batched forward passes"), flush=True)
    else:
        # Serialised path: one request at a time behind STATE["lock"], using
        # the stock attention implementation. Chosen by --no-scheduler, or
        # forced when the config does not support the batched engine
        # (non-resident KV cache).
        print("[serve] continuous-batching scheduler NOT active "
              f"(qvb8_resident={params.qvb8_resident}, "
              f"pipeline={_pipeline}, disabled={_rt._SCHEDULER_OFF}) "
              "-- requests are serialised behind STATE[\"lock\"]",
              flush=True)

    # QV_EXPANDABLE_AFTER_LOAD=1 (with PYTORCH_CUDA_ALLOC_CONF=
    # expandable_segments:False at launch): load into plain segments, then
    # serve with expandable ones. Loading interleaves resident weights with
    # decode temporaries; in ONE expandable segment the freed temporaries
    # become sub-page holes that can never be unmapped (measured 1.39 GB per
    # card stuck on the 27B), while plain segments free them whole. Serving
    # keeps expandable segments: without them decode ran 11.6 vs 19.6 tok/s.
    if bundle.use_cuda and os.environ.get("QV_EXPANDABLE_AFTER_LOAD") == "1":
        import torch
        torch.cuda.memory._set_allocator_settings("expandable_segments:True")

    # Start at rest: return what loading left cached (decoded temporaries,
    # the drafter build) -- the same trim every request ends with.
    if bundle.use_cuda and _REST_TRIM:
        _rest_trim()
        if os.environ.get("QV_MEM_DEBUG"):
            import torch
            ms = qdev.memory_stats()
            print("[mem-debug] " + "  ".join(
                f"{k}={ms.get(k, 0) / 1e9:.2f}GB" for k in (
                    "allocated_bytes.all.current", "reserved_bytes.all.current",
                    "inactive_split_bytes.all.current",
                    "reserved_bytes.large_pool.current",
                    "reserved_bytes.small_pool.current")), flush=True)
            from collections import Counter
            free_by = Counter()
            for seg in qdev.memory_snapshot():
                free_by[(seg.get("stream"), seg.get("segment_pool_id"), seg.get("is_expandable"))] += (
                    seg["total_size"] - seg["allocated_size"])
            print("[mem-debug] free bytes by (stream, pool, expandable): " + ", ".join(
                f"{k}={v / 1e9:.2f}GB" for k, v in free_by.most_common(6)), flush=True)
            if os.environ.get("QV_MEM_DEBUG") == "3":
                from qv_band.api import mem_groups
                print("[mem-debug] " + mem_groups(), flush=True)

    print(f"[serve] ready in {bundle.load_seconds:.1f}s, "
          f"RSS {rss_gb():.1f} GB", flush=True)


def _denormalise_tool_calls(msgs: list[dict]) -> list[dict]:
    """Undo the OpenAI-wire-format string-encoding of tool_calls[].function.
    arguments before handing messages to the checkpoint's own chat template.

    parse_tool_calls() (the server's response side) deliberately encodes
    arguments as a JSON string, because that's the OpenAI wire format every
    client -- Cline included -- expects and will echo straight back on the
    next turn. But this checkpoint's chat template does `arguments|items`
    on it directly (line 120), which requires an actual mapping, not a
    string -- that mismatch is exactly what raised "Can only get item pairs
    from a mapping." here. Only tool_calls need touching; everything else
    passes through untouched.
    """
    out = []
    for m in msgs:
        calls = m.get("tool_calls")
        if not calls:
            out.append(m)
            continue
        m = dict(m)
        new_calls = []
        for c in calls:
            fn = c.get("function", c)
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, ValueError):
                    pass
            new_calls.append({**c, "function": {**fn, "arguments": args}})
        m["tool_calls"] = new_calls
        out.append(m)
    return out


def build_prompt(body: dict) -> str:
    """Chat messages or a raw prompt, to the exact string the model sees.

    The checkpoint's own chat template has a native tool-calling contract
    (the "tools" list renders as a <tools> system block, and it expects
    <tool_call><function=NAME><parameter=X>val</parameter></function>
    </tool_call> back) -- passing "tools" straight through to
    apply_chat_template is all that's needed on the request side; the
    matching piece is parse_tool_calls() on the response side.
    """
    tok = STATE["tok"]
    msgs = body.get("messages")
    if msgs:
        msgs = _denormalise_tool_calls(msgs)
        msgs = _chat_format().prepare_messages(msgs)     # the model's own message shaping (Ripple: parts -> text)
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True,
            tools=body.get("tools") or None,
            enable_thinking=bool(body.get("think", STATE.get("think", True))))
    prompt = body.get("prompt", "")
    if body.get("chat"):
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(body.get("think", STATE.get("think", True))))
    return prompt


def _chat_format():
    """How the loaded model writes reasoning and tool calls (qv_band engine/chat_format.py: its adapter's format, or the
    Qwen-family default). The only model difference this server knows of."""
    from qv_band.api import chat_format
    return chat_format.of(STATE.get("model"))


def _strip_think(text: str) -> str:
    """The answer without the reasoning block; a reply cut off while reasoning says so (the model's chat format)."""
    return _chat_format().strip_reasoning(text)


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """(text without tool-call blocks, OpenAI tool_calls with arguments as a JSON string), in the model's format."""
    return _chat_format().parse_tool_calls(text)


class _ClientGone(Exception):
    """The streaming client disconnected mid-generation.

    Not an error: a cancelled request is normal (Cline does it routinely).
    Raised from the stdout shim in _stream() to unwind speculative_generate,
    which otherwise runs to max_tokens for a client that will never read the
    result -- holding the global generation lock the whole time.
    """


def _stop_list(body: dict) -> list[str]:
    stop = body.get("stop")
    if not stop:
        return []
    return [stop] if isinstance(stop, str) else [s for s in stop if s]


def _truncate_at_stop(text: str, stops: list[str]) -> tuple[str, bool]:
    """Cut text at the earliest stop string.  The model still decodes to
    max_tokens/EOS regardless -- speculative_generate has no interruption
    hook, and adding one risks the same class of correctness bug the MTP
    head had -- but the client only ever sees output truncated exactly
    where a real stop would have landed, which is what it actually cares
    about. Returns (text, stopped)."""
    cut = min((text.index(s) for s in stops if s in text), default=None)
    if cut is None:
        return text, False
    return text[:cut], True


def _request_params(max_tokens: int, draft: int,
                    temperature: float | None, top_k: int | None,
                    top_p: float | None) -> "GenParams":
    """The server's base GenParams (from launch flags, in STATE["params"])
    cloned with this request's overrides. The KV-cache config is fixed at
    load time and never varies per request; only the output budget,
    draft-k and the sampling knobs do. GenParams.__post_init__ re-clamps
    max_output_tokens to ctx_size."""
    base: GenParams = STATE["params"]
    import dataclasses as _dc
    return _dc.replace(
        base,
        max_output_tokens=(max_tokens if max_tokens
                           else base.max_output_tokens),
        draft_k=(draft if draft is not None else base.draft_k),
        temperature=(temperature if temperature is not None
                     else base.temperature),
        top_k=(top_k if top_k is not None else base.top_k),
        top_p=(top_p if top_p is not None else base.top_p),
    )


def _timings(st, n_out: int, dt: float, n_prompt: int) -> dict:
    """llama.cpp-style per-request timings. Prefill (prompt tokens through the model until the first token's logits)
    and decode are reported SEPARATELY: a long prompt with a normal decode rate otherwise looks 'slow overall'.
    Prefill fields are absent where the engine does not time it (the batching scheduler shares prefill steps);
    decode_tok_s = generated tokens / (request time - prefill time)."""
    t = {"prompt_n": int(n_prompt), "predicted_n": int(n_out)}
    tp = float(getattr(st, "t_prefill", 0) or 0)
    npf = int(getattr(st, "n_prefill", 0) or 0)
    if tp > 0 and npf > 0:
        t.update(prefill_n=npf, prefill_ms=round(tp * 1000, 1), prefill_tok_s=round(npf / tp, 1))
    td = dt - tp if tp > 0 else dt
    if n_out > 0 and td > 0:
        t.update(decode_ms=round(td * 1000, 1), decode_tok_s=round(n_out / td, 2))
    return t


def _timings_str(t: dict) -> str:
    parts = []
    if "prefill_tok_s" in t:
        parts.append(f"prefill {t['prefill_n']} tok in {t['prefill_ms'] / 1000:.2f}s ({t['prefill_tok_s']:.0f} tok/s)")
    if "decode_tok_s" in t:
        parts.append(f"decode {t['decode_tok_s']:.1f} tok/s")
    return "  |  ".join(parts)


def _stages() -> list:
    """Remote stages of the served model (--pipeline HOST:PORT,...): what went over each link so far."""
    model = STATE.get("model")
    if model is None:
        return []
    from qv_band.api import stage_report
    return stage_report(model)


def _model_family() -> str:
    """The source model's name from the pack manifest (Qwen3.8-27B for every pack of it), cached; the pack folder's
    name when the manifest has none."""
    fam = STATE.get("family")
    if fam is None:
        pack = str(STATE.get("pack") or "")
        try:
            with open(os.path.join(pack, "manifest.json")) as f:
                fam = os.path.basename(str(json.load(f).get("hf_model", "")).rstrip("/"))
        except (OSError, ValueError):
            fam = ""
        fam = STATE["family"] = fam or os.path.basename(pack.rstrip("/"))
    return fam


def generate(text: str, max_tokens: int, draft: int, on_token=None,
             temperature: float | None = None, top_k: int | None = None,
             top_p: float | None = None, think: bool = True,
             req_id: int = 0, client_gone=None) -> dict:
    """One generation, serialised.  Returns text and timing.

    `req_id`: the server-side log tag for this request. The non-streaming
    route used to print NOTHING -- no "arrived", no "done", no timing --
    so a long non-streaming answer looked exactly like a hung server.
    """
    bundle = STATE["bundle"]
    tok = bundle.tok          # model is reached via run_generate(bundle, ...)
    _enter_home(bundle.model)
    ids = tok(text, return_tensors="pt").input_ids
    if bundle.use_gpu:
        ids = ids.to(bundle.gpu_dev)
    drafter = STATE["drafter_obj"] if draft > 0 else None

    # Drafting is not tied to greedy: speculative_generate does real
    # speculative sampling whenever temperature > 0. The one KV-mode ->
    # kwargs mapping is GenParams.to_speculative_kwargs(), inside
    # run_generate; nothing here re-derives it.
    rp = _request_params(max_tokens, draft, temperature, top_k, top_p)

    # Scheduler active: the scheduler thread is the ONLY thread that may run the model. A forward pass on this HTTP
    # thread would fire the scheduler's layer-capture hooks and see its global attention-implementation switch
    # (wrong-size feature tensors, "ragged_kv_views" on an empty slot). Submit like the streaming route does, collect.
    sch = STATE.get("scheduler")
    if sch is not None:
        print(f"[serve] {_ts()} req #{req_id} scheduler path", file=sys.__stdout__, flush=True)
        out_q = sch.submit(ids, rp.max_output_tokens, rp.temperature or 0.0, rp.top_k or 0, rp.top_p or 1.0, req_id)
        out, st, t0 = [], None, time.time()
        t_peek = time.monotonic()
        try:
            while True:
                # A non-streaming client that hung up: stop decoding for nobody (the streaming route always did). Checked
                # once a second by the clock, not only when the queue is idle: tokens arrive several times a second.
                if client_gone is not None and time.monotonic() - t_peek >= 1.0:
                    t_peek = time.monotonic()
                    if client_gone():
                        raise _ClientGone()
                try:
                    item = out_q.get(timeout=1.0)
                except queue.Empty:
                    continue
                if isinstance(item, Exception):
                    raise item
                if hasattr(item, "stats"):          # _StreamDone
                    st = item.stats
                    break
                out.append(int(item))
        except BaseException:
            sch.cancel(req_id)
            raise
        dt = time.time() - t0
        STATE["served"] += 1
        STATE["tokens"] += len(out)
        _decoded = decode_text(tok, out)
        line = (f"[serve] {_ts()} req #{req_id} done: {len(out)} tok in {dt:.1f}s "
                f"({len(out)/max(dt, 1e-9):.2f} tok/s) [scheduler]")
        if st is not None and st.proposed:
            line += (f"  |  drafted {st.proposed}, accepted {st.accepted} ({st.acceptance:.0%}), "
                     f"{st.steps} steps, draft {st.t_draft:.1f}s verify {st.t_verify:.1f}s")
        print(line, file=sys.__stdout__, flush=True)
        return {
            "text": _strip_think(_decoded) if think else _decoded,
            "prompt_tokens": int(ids.shape[1]),
            "completion_tokens": len(out),
            "seconds": round(dt, 2),
            "tokens_per_second": round(len(out) / dt, 3) if dt else None,
            "accepted": st.accepted if st else 0, "proposed": st.proposed if st else 0,
            "timings": _timings(st, len(out), dt, int(ids.shape[1])) if st else {},
        }

    with STATE["lock"]:
        t0 = time.time()
        prefix_cache_in = STATE["prefix_cache"]
        try:
            # Invalidate up front -- see _stream's identical guard for why:
            # an exception here means the cache object was mutated in
            # place past what the OLD handle's token_ids can account for,
            # so that handle must never be reused again. A clean return
            # overwrites this with the fresh handle on the next line.
            STATE["prefix_cache"] = None
            out, st, STATE["prefix_cache"] = run_generate(
                bundle, drafter, ids, rp, stream=False,
                prefix_cache=prefix_cache_in, return_cache=True)
        finally:
            # Trim the allocator only if it is genuinely fragmented -- an
            # unconditional empty_cache() per request serialised the server
            # (see _maybe_empty_cache).
            _maybe_empty_cache(bundle)
        dt = time.time() - t0

    STATE["served"] += 1
    STATE["tokens"] += len(out)
    _decoded = decode_text(tok, out)
    line = (f"[serve] {_ts()} req #{req_id} done: {len(out)} tok in {dt:.1f}s "
            f"({len(out)/dt:.2f} tok/s)")
    tm = _timings(st, len(out), dt, int(ids.shape[1]))
    if _timings_str(tm):
        line += "  |  " + _timings_str(tm)
    if st.proposed:
        line += (f"  |  drafted {st.proposed}, accepted {st.accepted} "
                 f"({st.acceptance:.0%}), {st.steps} steps, draft {st.t_draft:.1f}s verify {st.t_verify:.1f}s")
    print(line, file=sys.__stdout__, flush=True)
    return {
        "text": _strip_think(_decoded) if think else _decoded,
        "prompt_tokens": int(ids.shape[1]),
        "completion_tokens": len(out),
        "seconds": round(dt, 2),
        "tokens_per_second": round(len(out) / dt, 3) if dt else None,
        "accepted": st.accepted, "proposed": st.proposed,
        "timings": tm,
    }




def warm_up(sizes) -> None:
    """--warm-up: one prompt of about n tokens for each n, through the same path as a request. A failure (out of memory)
    only prints a warning: the server starts all the same."""
    tok = STATE["tok"]
    for n in sizes:
        t0 = time.time()
        words = [f"warm {i}" for i in range(n)]              # different from every real prompt's start, not repetitive
        ids = tok(" ".join(words)).input_ids[:n]
        try:
            r = generate(tok.decode(ids), 4, 0, temperature=0.0, req_id=-n)
            print(f"[serve] warm-up: {n} prompt tokens in {time.time() - t0:.1f}s", flush=True)
            del r
        except Exception as e:                               # noqa: BLE001
            print(f"[serve] warm-up of {n} tokens failed, starting anyway ({type(e).__name__}: {e})", flush=True)
            free_memory(e)


