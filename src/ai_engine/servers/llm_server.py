"""Local HTTP API for a QV-band packed model (.qvband).

The model costs ~4 s to load and ~6 GB resident, so it is loaded once at
startup and shared by every request; a per-request load would dominate the
response time entirely.  Generation itself is serialised behind a lock,
because two concurrent forwards would each stream the full 6.7 GB of packed
weights and thrash a machine whose measured RAM bandwidth is ~7 GB/s -- they
would not run twice as fast, they would run more than twice as slow.

Built on http.server rather than FastAPI/Flask: neither is installed, and at
~0.6 tok/s the framework overhead is far below the noise floor.  Adding a
dependency here would buy nothing.

Endpoints
    GET  /health                  liveness plus what is loaded
    GET  /v1/models               OpenAI-shaped model list
    POST /v1/completions          {"prompt": ..., "max_tokens": ...}
    POST /v1/chat/completions     {"messages": [...], "max_tokens": ...}
    POST /generate                {"prompt"|"messages", ...}  native form

The two /v1 routes follow the OpenAI request/response shape so existing
clients work unchanged:

    curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
         -d '{"messages":[{"role":"user","content":"香港今日天氣點?"}],"max_tokens":60}'

Set "stream": true on any generate route for Server-Sent Events, which matters
at this speed -- a 200-token answer takes minutes, and you want the tokens as
they arrive rather than after.

  python -m ai_engine.cli.serve llm ./models/Qwen3.5-9B_qvb8_fp16_1e-3 --port 8080
  python -m ai_engine.cli.serve llm ./models/Qwen3.8-27B_qvb8_1e-3_fp16 --host 0.0.0.0

First argument is a self-contained pack folder (config, tokenizer and
weights all live there) -- just a model path, nothing else needed to pick
a model. Either pack format works: the folder's manifest names it and the
format registry supplies the readers, so nothing here branches on the
codec.
"""
from __future__ import annotations
from qv_band.api import check_devices, free_memory

import argparse
import json
import os
import sys
import threading
import time
import traceback
from ai_engine.servers import host

from ai_engine.web.base_handler import QVHTTPHandler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from ai_engine.runtime.sampling import resolve_sampling
from ai_engine.runtime.device import memory_by_device
from ai_engine.runtime.memlimit import rss_gb
from ai_engine.generation.gen_core import add_generation_args, params_from_args
from ai_engine.generation.gen_core import run_generate  # noqa: F401  (llm_server_stream reads it here)
from ai_engine.runtime.memlimit import vram_abort_check  # noqa: F401
from ai_engine.servers.llm_runtime import (  # noqa: F401  (llm_server_stream and the tests read them here)
    Limits, MODEL_ID, Overloaded, STATE, _batch_paused, _maybe_empty_cache, _next_req_id, _set_scheduler, _ts,
    BatchScheduler, _PendingRequest, _enter_home)
from ai_engine.servers.llm_model import (  # noqa: F401
    _ClientGone, _chat_format, _denormalise_tool_calls, _model_family, _stages, _stop_list, _strip_think, _timings_str, _truncate_at_stop, build_prompt, generate, load, parse_tool_calls, warm_up,
    _request_params, _timings)
from ai_engine.servers.llm_server_stream import (StreamMixin, _SSEOut, _StreamState,  # noqa: F401
                                                 _ThinkSplitter)

class Handler(StreamMixin, QVHTTPHandler):
    LOG_TAG = "serve"

    def _send_busy(self, e: "Overloaded") -> None:
        """429 / 503 with Retry-After: the request is fine, this server has no room for it now."""
        raw = json.dumps({"error": str(e), "retry_after": e.retry_after}).encode()
        self.send_response(e.code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Retry-After", str(e.retry_after))
        if self.ENABLE_CORS:
            self.send_header("Access-Control-Allow-Origin", self._cors_value())
            self.send_header("Vary", "Origin")
        self._end_close()
        self.end_headers()
        self.wfile.write(raw)

    def _peer_closed(self) -> bool:
        return self.peer_closed()                       # web/base_handler.py: the one check

    # -- routes -----------------------------------------------------

    def do_GET(self):
        from ai_engine.servers import pool_xfer
        if pool_xfer.handle_get(self, self.path):        # /v1/pool/export, /v1/pool/piece (another machine pulls)
            return
        if self.path.rstrip("/") == "/v1/pool/state":
            sch = STATE.get("scheduler")
            if sch is not None and sch.dead is not None:
                return self._send(503, {"error": str(sch._dead_error())})
            st = sch.pool_state() if sch is not None else {"load": None, "prefixes": []}
            p = STATE.get("params")
            st.update({"model": os.path.basename(str(STATE.get("pack") or "")), "pack": str(STATE.get("pack") or ""),
                       "ctx_size": STATE.get("ctx_size"), "vision": STATE.get("vision", True),
                       "kv_tau": getattr(p, "kv_tau", None), "dtype": getattr(p, "dtype", None),
                       "scheduler": sch is not None})
            st.update(pool_xfer.state_extra())           # which machine's pool, transfer signature
            st["family"] = _model_family()               # the source model's name: the router's group
            return self._send(200, st)
        if self.path.rstrip("/") in ("/health", ""):
            return self._send(200, {
                "status": "ok", "memory": memory_by_device(), "stages": _stages(), "max_memory_gb": STATE.get("max_memory_gb"),
                "model": os.path.basename(STATE["pack"]),
                "pack": STATE["pack"],
                "device": STATE.get("gpu_dev") or "cpu",
                "drafter": STATE.get("drafter_name", "n-gram"),
                "vision": STATE.get("vision", True),
                "ctx_size": STATE["ctx_size"],
                "max_output_tokens": (STATE["params"].max_output_tokens
                                      if STATE.get("params") else None),
                "kv_cache": STATE.get("kv_cache"),
                "kv_tau": STATE.get("kv_tau"),
                "kv_shadow": STATE.get("kv_shadow_mode"),
                "kv_shadow_mb": STATE.get("kv_shadow_mb"),
                "kv_shadow_global_mb": STATE.get("kv_shadow_global_mb"),
                # Context the shadow budget actually holds cached. Compare
                # against ctx_size to see whether the decode accelerator
                # applies at the length you are running, or quietly does
                # not -- the distinction the old fixed default hid.
                "kv_shadow_covers_tokens": STATE.get("kv_shadow_covers_tokens"),
                "rss_gb": round(rss_gb(), 2),
                "requests_served": STATE["served"],
                "tokens_generated": STATE["tokens"],
                "busy": STATE["lock"].locked(),
                "scheduler_active": STATE.get("scheduler") is not None,
            })
        if self.path.rstrip("/") == "/v1/models":
            return self._send(200, host.models_list(MODEL_ID))
        self._send(404, {"error": "not found"})

    def _vision_chat(self, body, max_tokens, think, temperature, top_k, top_p,
                     req_id: int = 0):
        """Chat completion whose messages carry images (non-streaming; a
        "stream": true request is handled by _vision_chat_stream)."""
        from ai_engine.generation import vision as _vision
        bundle = STATE["bundle"]
        if body.get("stream"):
            return self._vision_chat_stream(body, max_tokens, think, temperature, top_k, top_p,
                                            req_id=req_id)
        # The image route used to print NOTHING on a successful request: no
        # "arrived", no "done", no token count, no timing. The text route
        # prints all four, so an operator watching the console could not tell
        # a working vision request from a hung one -- the server looks
        # completely idle while it is happily generating. Print the same
        # req #N lines the text path prints, so the two are comparable.
        print(f"[serve] {_ts()} req #{req_id} arrived "
              f"(thread={threading.current_thread().name}), vision",
              file=sys.__stdout__, flush=True)
        t0 = time.time()
        # Progress heartbeat. The non-streaming image path used to be SILENT
        # for its whole run: the client got no bytes and the console got no
        # lines, so a 2-minute generation looked exactly like a hung server.
        # on_token fires per sampled token; print a line every 64 so the
        # operator can see it advancing (and see the rate settle) instead of
        # staring at a silent terminal.
        prog = {"n": 0, "last": t0}

        def _on_token(_tid: int) -> None:
            prog["n"] += 1
            if prog["n"] % 64 == 0:
                now = time.time()
                print(f"[serve] {_ts()} req #{req_id} vision progress: "
                      f"{prog['n']} tok in {now - t0:.1f}s "
                      f"({prog['n']/(now-t0):.2f} tok/s)",
                      file=sys.__stdout__, flush=True)
                prog["last"] = now

        def _on_progress() -> None:
            # Called after every prefill chunk: the image tower is loaded and
            # the prompt is being prefilled -- the slowest part of a cold
            # request, and previously a total silence.
            print(f"[serve] {_ts()} req #{req_id} vision prefill: "
                  f"{time.time() - t0:.1f}s elapsed",
                  file=sys.__stdout__, flush=True)

        try:
            with STATE["lock"], _batch_paused():
                ad = _vision.adapter(bundle, STATE.get("drafter_obj"))
                r = ad.generate(_denormalise_tool_calls(body["messages"]),
                                tools=body.get("tools"), think=think,
                                max_new=max_tokens,
                                temperature=0.0 if temperature is None else float(temperature),
                                top_k=20 if top_k is None else int(top_k),
                                top_p=0.95 if top_p is None else float(top_p),
                                on_token=_on_token, on_progress=_on_progress,
                                prefill_chunk=getattr(STATE.get("params"), "prefill_chunk", None))
                _maybe_empty_cache(bundle)
        except ValueError as e:
            print(f"[serve] {_ts()} req #{req_id} vision failed: {e}",
                  file=sys.__stdout__, flush=True)
            return self._send(400, {"error": str(e)})
        except Exception as e:
            print(f"[serve] {_ts()} req #{req_id} vision failed: {type(e).__name__}: {e}",
                  file=sys.__stdout__, flush=True)
            traceback.print_exc()
            return self._send(500, {"error": f"vision: {e}"})
        STATE["served"] += 1
        STATE["tokens"] += r["completion_tokens"]
        dt = time.time() - t0
        n_out = r["completion_tokens"]
        print(f"[serve] {_ts()} req #{req_id} done: {n_out} tok in {dt:.1f}s "
              f"({n_out/dt:.2f} tok/s), {r['prompt_tokens']} prompt tok, "
              f"{r.get('images', 0)} image(s)"
              + (f"  |  vision encode {r['timings']['vision_ms'] / 1000:.2f}s  |  " + _timings_str(r["timings"])
                 if r.get("timings") else ""),
              file=sys.__stdout__, flush=True)
        text = _strip_think(r["text"]) if think else r["text"]
        text, hit_stop = _truncate_at_stop(text, _stop_list(body))
        content, tool_calls = parse_tool_calls(text)
        message = {"role": "assistant", "content": content or None}
        finish = "stop" if hit_stop or r["completion_tokens"] < max_tokens else "length"
        if tool_calls:
            message["tool_calls"] = tool_calls
            finish = "tool_calls"
        created = int(time.time())
        return self._send(200, {
            "id": f"chatcmpl-{created}", "object": "chat.completion",
            "created": created, "model": MODEL_ID,
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": r["prompt_tokens"],
                      "completion_tokens": r["completion_tokens"],
                      "total_tokens": r["prompt_tokens"] + r["completion_tokens"]},
            "timings": r.get("timings")})


    def do_POST(self):
        route = self.path.rstrip("/")
        req_id = _next_req_id()
        try:
            body = self._body()
        except ValueError as e:
            return self._send(400, {"error": str(e)})
        except Exception as e:
            return self._send(400, {"error": f"bad JSON: {e}"})

        from ai_engine.servers import pool_xfer
        if pool_xfer.handle_post(self, route, body):     # /v1/pool/pull, /v1/pool/release
            return
        if route == "/v1/pool/keys":
            # the router's prefix keys of a request, from this server's own prompt builder and tokenizer
            if STATE["model"] is None:
                return self._send(503, {"error": "model still loading"})
            try:
                from ai_engine.servers.pool_keys import block_keys
                ids = STATE["tok"](build_prompt(body), return_tensors="pt").input_ids[0].tolist()
            except Exception as e:                  # noqa: BLE001 - a bad body is the client's error
                return self._send(400, {"error": f"keys: {e}"})
            return self._send(200, {"n_tokens": len(ids), "keys": block_keys(ids)})
        if route not in ("/generate", "/v1/completions", "/v1/chat/completions"):
            return self._send(404, {"error": "not found"})

        if STATE["model"] is None:
            return self._send(503, {"error": "model still loading"})

        # int(...) here can raise on a malformed value (e.g. "max_tokens":
        # "abc") -- that used to be unguarded, and an uncaught exception in
        # do_POST is NOT caught by BaseHTTPRequestHandler (it only catches
        # TimeoutError), so the request thread died silently and the client
        # just hung waiting for a response that was never coming, instead
        # of getting a clean 400. Every request-parsing step that can raise
        # belongs inside the try block below.
        parsed = False                           # True once the request is understood: later errors are the server's
        try:
            # absent -> the server's base output budget (GenParams default),
            # NOT ctx_size (that binding once decoded 200k tokens on a
            # runaway generation). Resolve it to the concrete number now so
            # every downstream check (the non-stream guard, the
            # finish_reason comparison) sees the SAME value the generation
            # will actually use. _request_params re-clamps to ctx_size.
            _req_max = int(body.get("max_tokens") or body.get("max_new_tokens") or 0)
            max_tokens = min(
                _req_max or STATE["params"].max_output_tokens,
                STATE["ctx_size"])
            # Speculative draft tokens per step. Default = the server's
            # launch --draft (STATE["params"].draft_k), NOT a hardcoded
            # 8 -- an operator who launched with --draft 0 to disable drafting
            # must get that for requests that omit "draft". A request may
            # still override per-call; 0 disables (no rollback, the simple
            # path -- a rejected draft costs a cache rebuild since the
            # linear-attention layers have no partial rollback).
            draft = int(body.get("draft", STATE["params"].draft_k))
            # A request may override temperature/top_k/top_p directly, and/or
            # override "think" (which also shifts the server's --think/
            # --no-think preset -- see resolve_sampling). Left unset, these
            # fall back to the server's configured preset inside
            # generate()/_stream(); they now apply to drafted runs too, since
            # speculative_generate verifies with speculative sampling when
            # temperature > 0 instead of forcing greedy.
            # OpenAI-compatible clients (the vLLM / SGLang convention) switch thinking with chat_template_kwargs:
            # the same switch as "think"
            _ctk = body.get("chat_template_kwargs")
            if "think" not in body and isinstance(_ctk, dict) and "enable_thinking" in _ctk:
                body["think"] = bool(_ctk["enable_thinking"])
            temperature = body.get("temperature")
            top_k = body.get("top_k")
            top_p = body.get("top_p")
            if "think" in body:
                temperature, top_k, top_p = resolve_sampling(
                    bool(body["think"]), False, temperature, top_k, top_p)
            if route == "/v1/chat/completions" and not body.get("messages"):
                # "not in body" alone let "messages": [] through -- build_prompt
                # treats an empty list as falsy and silently falls back to the
                # (also empty) "prompt" field, which then fails deep inside
                # tokenization with an opaque numpy error instead of a clear
                # 400 naming the actual problem.
                return self._send(400, {"error": "messages required"})

            # Opt-in capture (LLM_DUMP_DIR): each DISTINCT system prompt once (by hash) + one tiny params line per request
            # (temperature/top_p/max_tokens/...). Used to learn what a real client (Cline/OpenCode) sends; never breaks serving.
            _dd = os.environ.get("LLM_DUMP_DIR")
            if _dd:
                try:
                    import hashlib, time as _t
                    os.makedirs(_dd, exist_ok=True)
                    _ms = body.get("messages") or []
                    for _m in _ms:
                        if _m.get("role") == "system":
                            _txt = _m["content"] if isinstance(_m["content"], str) else json.dumps(_m["content"])
                            _fn = os.path.join(_dd, "system_" + hashlib.sha1(_txt.encode()).hexdigest()[:12] + ".txt")
                            if not os.path.exists(_fn):
                                open(_fn, "w").write(_txt)
                    import gzip                       # full body (messages + tools) so a bad output can be replayed exactly
                    os.makedirs(os.path.join(_dd, "bodies"), exist_ok=True)
                    _bid = f"{int(_t.time() * 1000)}_{os.getpid()}"
                    with gzip.open(os.path.join(_dd, "bodies", _bid + ".json.gz"), "wt") as _g:
                        json.dump(body, _g)
                    with open(os.path.join(_dd, "requests.jsonl"), "a") as _f:
                        _f.write(json.dumps({"ts": int(_t.time()), "body": _bid, "route": route, "n_messages": len(_ms),
                                             **{k: body.get(k) for k in ("temperature", "top_p", "top_k", "max_tokens", "think", "stream")},
                                             "has_tools": bool(body.get("tools"))}) + "\n")
                except Exception:
                    pass
            think_enabled = bool(body.get("think", STATE.get("think", True)))
            # image_url content -> the vision route (generation/vision.py);
            # text-only requests never take it.
            from ai_engine.generation import vision as _vision
            if route == "/v1/chat/completions" and _vision.has_images(body["messages"]) and not STATE.get("vision", True):
                return self._send(400, {"error": "image input is disabled on this server (started with --vision off; use --vision on, or LLM_VISION=on)"})
            if route == "/v1/chat/completions" and _vision.has_images(body["messages"]):
                if STATE.get("scheduler") is not None:
                    STATE["scheduler"].check_queue()     # image requests obey --max-queue as text requests do
                return self._vision_chat(body, max_tokens, think_enabled,
                                         temperature, top_k, top_p, req_id=req_id)
            text = build_prompt(body)
            if not text.strip():
                return self._send(400, {"error": "empty prompt"})
            # Cap prompt size before any forward pass runs, the same way
            # llama.cpp's --ctx-size does: prefill memory (attention/KV for
            # the 8 full-attention layers, plus the prefill activations)
            # scales with sequence length, and max_tokens above only bounds
            # OUTPUT length. Without this, a
            # single oversized request -- an agent tool dumping a whole
            # project tree into one prompt, say -- has no limit on how much
            # memory prefill alone can consume.
            n_prompt = STATE["tok"](text, return_tensors="pt").input_ids.shape[1]
            if n_prompt > STATE["ctx_size"]:
                return self._send(400, {"error": (
                    f"prompt has {n_prompt} tokens, exceeds the configured "
                    f"context size of {STATE['ctx_size']} (--ctx-size). "
                    f"Send a shorter prompt or restart with a larger "
                    f"--ctx-size.")})
            if n_prompt + max_tokens > STATE["ctx_size"]:
                max_tokens = STATE["ctx_size"] - n_prompt
                if max_tokens < 1:
                    return self._send(400, {"error": (
                        f"prompt has {n_prompt} tokens: no room for an answer in the context size of "
                        f"{STATE['ctx_size']} (--ctx-size)")})
            stream_opts = body.get("stream_options") or {}
            stops_in = _stop_list(body)
            parsed = True
            sch = STATE.get("scheduler")
            if sch is not None:
                sch.check_queue()            # full: 429 now, before a streamed answer has sent its 200
            if body.get("stream"):
                return self._stream(text, max_tokens, draft, route,
                                    has_tools=bool(body.get("tools")),
                                    think=think_enabled,
                                    stops=stops_in,
                                    temperature=temperature, top_k=top_k,
                                    top_p=top_p, req_id=req_id,
                                    include_usage=stream_opts.get("include_usage", True))
            # "arrived" for the non-streaming text route. The streaming route
            # printed this; this one did not, so a long non-streaming answer
            # produced no console output at all until it finished.
            print(f"[serve] {_ts()} req #{req_id} arrived "
                  f"(thread={threading.current_thread().name}), "
                  f"prompt {n_prompt} tok",
                  file=sys.__stdout__, flush=True)
            r = generate(text, max_tokens, draft, temperature=temperature,
                        top_k=top_k, top_p=top_p, think=think_enabled,
                        req_id=req_id, client_gone=self._peer_closed)
        except Overloaded as e:
            print(f"[serve] {_ts()} req #{req_id} refused ({e.code}): {e}", file=sys.__stdout__, flush=True)
            return self._send_busy(e)
        except _ClientGone:
            print(f"[serve] {_ts()} req #{req_id} client left before the answer: generation stopped",
                  file=sys.__stdout__, flush=True)
            self.close_connection = True
            return
        except Exception as e:
            if not parsed and isinstance(e, (ValueError, TypeError, KeyError, AttributeError)):
                # a field of the wrong type ("max_tokens": "abc", "stream_options": 3): the client's error, and a
                # router must not try the same request on every other replica as it does for a 5xx
                return self._send(400, {"error": f"bad request: {type(e).__name__}: {e}"})
            traceback.print_exc()
            text = str(e)
            free_memory(e)
            self._send(500, {"error": text})
            return check_devices()

        stops = stops_in
        r["text"], hit_stop = _truncate_at_stop(r["text"], stops)

        if route == "/generate":
            return self._send(200, r)

        created = int(time.time())
        model_id = MODEL_ID
        usage = {"prompt_tokens": r["prompt_tokens"],
                 "completion_tokens": r["completion_tokens"],
                 "total_tokens": r["prompt_tokens"] + r["completion_tokens"]}
        finish = "stop" if hit_stop else (
            "length" if r["completion_tokens"] >= max_tokens else "stop")
        if route == "/v1/completions":
            return self._send(200, {
                "id": f"cmpl-{created}", "object": "text_completion",
                "created": created, "model": model_id,
                "choices": [{"text": r["text"], "index": 0,
                             "finish_reason": finish}], "usage": usage, "timings": r.get("timings")})
        fmt = _chat_format()
        if fmt.split(r["text"])[2]:
            r["text"] = fmt.strip_reasoning(r["text"])
        content, tool_calls = parse_tool_calls(r["text"])
        message = {"role": "assistant", "content": content or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
            finish = "tool_calls"
        return self._send(200, {
            "id": f"chatcmpl-{created}", "object": "chat.completion",
            "created": created, "model": model_id,
            "choices": [{"index": 0, "finish_reason": finish,
                         "message": message}], "usage": usage, "timings": r.get("timings")})




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", help="self-contained pack folder to serve")
    ap.add_argument("--host", default="127.0.0.1",
                    help="127.0.0.1 keeps it on this machine; 0.0.0.0 exposes "
                         "it to the LAN with NO authentication")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--think", dest="think", action="store_true", default=True,
                    help="let the model reason before answering (default). "
                         "Slow: measured 900+ planning tokens per call. A "
                         "request may override it per-call with a \"think\" "
                         "field in the JSON body.")
    ap.add_argument("--no-think", dest="think", action="store_false",
                    help="disable reasoning: the template emits a closed "
                         "<think></think> so the model answers at token one.")
    # device / memory / ctx-size / KV mode+tau+entropy / drafter / draft-k
    # / draft-ctx -- the ONE definition, shared with chat.py, in gen_core.
    add_generation_args(ap)
    ap.add_argument("--temperature", type=float, default=None,
                    help="default per --think preset (Qwen's recommendation). "
                         "0 = greedy. A request overrides per-call with a "
                         "\"temperature\" field.")
    ap.add_argument("--top-k", type=int, default=None,
                    help="top-K logits kept (temperature > 0 only).")
    ap.add_argument("--top-p", type=float, default=None,
                    help="nucleus threshold (temperature > 0 only).")
    from ai_engine.cli.kv_offload import add_flags as _add_kv_offload_flags
    from ai_engine.cli.pipeline_flags import add_flags as _add_pipeline_flags
    _add_kv_offload_flags(ap)
    _add_pipeline_flags(ap)       # applied before the engine import by the entry point (cli/kv_offload.py)
    from ai_engine.generation import tp_options
    tp_options.add_flags(ap)
    ap.add_argument("--greedy", action="store_true",
                    help="plain greedy/deterministic decoding (== "
                         "--temperature 0).")
    ap.add_argument("--vision", choices=("on", "off"), default=os.environ.get("LLM_VISION", "on").lower(),
                    help="image input (image_url chat content). on (default): the vision tower is built lazily on "
                         "the first image request, so a text-only workload pays no memory for it; off: such "
                         "requests are refused with 400 and nothing vision-related is ever loaded. (Env: LLM_VISION.)")
    ap.add_argument("--vision-tower", choices=("gpu", "host", "cpu"), default=None,
                    help="where the vision tower waits between image requests: gpu (default) or pinned host RAM, moved to "
                         "the card only while it encodes a picture (a full 16 GB card: 27B on one V100). (Env: LLM_VISION_TOWER.)")
    ap.add_argument("--no-scheduler", dest="scheduler", action="store_false",
                    default=True,
                    help="do not start the continuous-batching scheduler; "
                         "serve requests one at a time behind a lock (slower "
                         "with several users). Works on every machine; decided "
                         "once at start-up. (Env: QV_NO_SCHEDULER=1.)")
    ap.add_argument("--max-live", type=int, default=0, metavar="N",
                    help="admission: at most N requests in the live batch (0 = no limit); the others wait in order")
    ap.add_argument("--max-live-tokens", type=int, default=0, metavar="T",
                    help="admission: sum of prompt + max output tokens over the live requests (0 = no limit): the bound "
                         "on what their KV cache can grow to: each live request counts prompt + generated + "
                         "min(output left, --clip-max-new-tokens); past T the request admitted last is retracted (back "
                         "to the queue, continues later). A request larger than T still runs, alone")
    ap.add_argument("--clip-max-new-tokens", type=int, default=4096, metavar="N",
                    help="admission: output tokens reserved per request at most (as SGLang, default 4096; 0 = the "
                         "whole max_tokens)")
    ap.add_argument("--max-queue", type=int, default=0, metavar="N",
                    help="admission: at most N requests waiting; one more gets 429 + Retry-After (0 = no limit)")
    ap.add_argument("--queue-wait", type=float, default=0.0, metavar="S",
                    help="admission: a request not admitted after S seconds gets 503 + Retry-After (0 = waits for ever)")
    ap.add_argument("--warm-up", default="", metavar="N[,N...]",
                    help="before the first request: run one prompt of about N tokens for each N, with a few new tokens "
                         "(compiles the kernels of those sizes; e.g. 24,512 on an Intel GPU). Default: none")
    ap.add_argument("--describe", action="store_true",
                    help="only make the start check: print the kernels and the memory that this start would use (or why "
                         "it would fail), without loading the packed weights, then end")
    args = ap.parse_args()
    warm_sizes = [int(x) for x in args.warm_up.split(",") if x.strip()]
    STATE["limits"] = Limits(max(0, args.max_live), max(0, args.max_live_tokens), max(0, args.max_queue),
                             max(0.0, args.queue_wait), max(0, args.clip_max_new_tokens))
    _set_scheduler(args.scheduler)

    args.temperature, args.top_k, args.top_p = resolve_sampling(
        args.think, args.greedy, args.temperature, args.top_k, args.top_p)

    # One GenParams from the launch flags -- llm_server.py holds it in
    # STATE["params"] and each request clones it (see _request_params).
    params = params_from_args(args)
    params.tp = tp_options.from_args(args, params)
    STATE["vision"] = (args.vision != "off")
    if args.vision_tower is not None:
        os.environ["LLM_VISION_TOWER"] = args.vision_tower
    if args.describe:
        from qv_band.api import only_check
        with only_check() as plans:
            load(args.model, args.think, params)
        if not plans:
            raise SystemExit("--describe: the loader of this model makes no plan before it loads")
        return
    # Bind the socket BEFORE loading the model: loading a 27B pack takes
    # minutes and ~24 GB of VRAM, and a port clash discovered afterwards
    # wastes all of that (the process then dies with "Address already in
    # use" only after the whole model is resident). Fail fast instead.
    from qv_band.api import tp_answers
    if not tp_answers(args.pp):
        # torchrun, a process that does not answer (engine/tp_service, engine/proc_tp): load() runs its share and then
        # the commands of the one that does, until it quits. It does not return here
        load(args.model, args.think, params)
        return
    srv = host.bind(args.host, args.port, Handler, "serve")
    load(args.model, args.think, params)
    warm_up(warm_sizes)

    print(f"[serve] http://{args.host}:{args.port}")
    print("  GET  /health")
    print("  POST /v1/chat/completions   (OpenAI-shaped)")
    print("  POST /v1/completions")
    print("  POST /generate")
    if STATE["scheduler"] is None:
        print("\nGeneration is serialised: concurrent requests queue rather "
              "than compete for memory bandwidth.")
    print("\nCtrl-C to stop.", flush=True)

    def stop_scheduler():
        # Stop the scheduler's step-loop thread before the interpreter tears down: a daemon thread printing to a
        # finalizing stdout aborts the process ("_enter_buffered_busy"). stop() also drains queued requests so no
        # handler is left blocked.
        sched = STATE.get("scheduler")
        if sched is not None:
            sched.stop()
            sched.join(timeout=5.0)
    host.serve(srv, "serve", stop_scheduler)


if __name__ == "__main__":
    raise SystemExit("start it with: python -m ai_engine.cli.serve llm ...")
