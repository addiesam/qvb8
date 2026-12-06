"""The LLM server's runtime: its state, the batching scheduler and the memory housekeeping between requests.

Model-independent: what differs between model families is the chat format (qv_band engine/chat_format.py) and the
adapter (qv_band models/<name>/adapter.py). llm_model.py loads and generates, llm_server.py answers HTTP."""
from __future__ import annotations
from qv_band.api import device as qdev
from qv_band.api import check_devices, clear_frames, free_memory, is_oom

import contextlib
import os
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from ai_engine.runtime.memlimit import vram_abort_check
from ai_engine.generation.gen_core import DEFAULTS

MODEL_ID = "qv-band-local"

# All generation defaults (ctx size, output budget, KV mode/tau/entropy,
# drafter, sampling, memory ceiling) live in ai_engine.generation.gen_core.DEFAULTS
# -- the ONE definition, shared with chat.py.

# STATE["params"] is the base GenParams built at load() from the launch
# flags; each request clones it with per-call overrides (max_tokens,
# temperature, ...). STATE["bundle"] is gen_core's ModelBundle (model,
# tok, resolved device). The loose per-field keys below are kept
# only for /health's JSON and backward-compatible reads.
# STATE["prefix_cache"]: single-conversation KV-cache reuse (see
# qv_band.decode.spec_decode.PrefixCache) across consecutive requests -- an
# OpenAI-style client resends the FULL message history every call, so a
# request whose tokens start with exactly what the last one left the cache
# holding skips re-prefilling that shared prefix, the same win llama.cpp's
# server gets from its single-slot cache. Saved/read behind STATE["lock"]
# (generation is already fully serialised there), reset on /v1/... when a
# request's tokens diverge -- PrefixCache itself detects that and simply
# does not reuse, so there is nothing to clear explicitly; a stale entry is
# just replaced by the next call's returned cache.
STATE: dict = {"model": None, "tok": None, "lock": threading.Lock(),
               "pack": None, "served": 0, "tokens": 0,
               "params": None, "bundle": None, "prefix_cache": None,
               "ctx_size": DEFAULTS.CTX_SIZE, "kv_tau": DEFAULTS.KV_TAU,
               "req_seq": 0, "req_seq_lock": threading.Lock()}

# Per-request sequence number, purely for log correlation -- lets an
# operator watching the console tell requests apart (e.g. confirm two
# Cline connections really overlapped once the batched scheduler lands,
# vs the current STATE["lock"]-serialised path where request N+1's
# prefill only starts once request N's own generation finishes). NOT a
# request id in the OpenAI-API sense (no such field exists on chat
# completion responses) -- purely a server-side log tag, assigned once
# per do_POST call under its own tiny lock so two concurrently-arriving
# requests never race onto the same number.
def _next_req_id() -> int:
    with STATE["req_seq_lock"]:
        STATE["req_seq"] += 1
        return STATE["req_seq"]


# Seconds of scheduler idleness before the CUDA allocator cache is returned
# to the driver (once per idle period). 30 min by default so a pause between
# chat turns never pays the re-allocation; QV_IDLE_TRIM_S=0 trims at once.
IDLE_TRIM_S = float(os.environ.get("QV_IDLE_TRIM_S", "1800"))

# --no-scheduler / QV_NO_SCHEDULER=1: one switch, read once at start-up, the same on every machine (the dev GPU, V100,
# sm_80+ cards). On (default): the continuous-batching scheduler serves every request. Off: one request at a time
# behind STATE["lock"]. load() builds the scheduler or not from this value; a request takes its path once, on
# arrival (STATE["scheduler"] set or None) -- no step or token loop tests it.
_SCHEDULER_OFF = os.environ.get("QV_NO_SCHEDULER", "").lower() in (
    "1", "true", "yes", "on")


def _set_scheduler(enabled: bool) -> None:
    """Record the --no-scheduler decision in the module global load() reads."""
    global _SCHEDULER_OFF
    _SCHEDULER_OFF = not enabled


def _ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


# QV_REST_TRIM=1 (default): after every request, give back what the card holds
# for nothing between requests -- the allocator's cached blocks AND the CUDA
# local-memory reservation. The second is the large one on Volta: Triton cannot
# use tensor cores there, so fla's Gated-DeltaNet kernels and the fused qvb8
# attention spill registers (chunk_fwd_kernel_o: 28 KB of stack per thread),
# and the driver keeps that spill space reserved for every resident thread
# after the kernel ends -- measured +1.4 GB per card from the first request on,
# +2.0 GB after a long prompt, none of it visible to torch. Resetting the stack
# limit releases it; the next request re-grows it in a few ms. That part is
# skipped while CUDA graphs are on (QVB8_MLP_GRAPH, see _rest_trim). Runs inside each
# request's lock, never from a background thread.
_REST_TRIM = os.environ.get("QV_REST_TRIM", "1") != "0"
_CUDART = None


def _rest_trim() -> None:
    global _CUDART
    import ctypes
    import torch
    # Pipeline placement spans every visible card in this one process; a
    # single-card server owns only its current one -- touching another card
    # would create a stray context there.
    if os.environ.get("QV_PIPELINE", "").strip():
        devices = sorted({torch.device(d).index for d in os.environ["QV_PIPELINE"].split(",") if d.strip()})
    else:
        devices = [qdev.current_device()]
    for d in devices:
        qdev.synchronize(d)
    qdev.empty_cache()
    if os.environ.get("QVB8_MLP_GRAPH", "0") == "1":
        # NEVER with CUDA graphs: a captured graph keeps the local-memory
        # window the context had at capture, and shrinking it underneath
        # makes the next replay fault the GPU (Xid 13, SKEDCHECK05_LOCAL_
        # MEMORY_TOTAL_SIZE, both cards, seen on 2x V100). With graphs on,
        # only the allocator trim above runs.
        return
    try:
        if _CUDART is None:
            _CUDART = ctypes.CDLL("libcudart.so.12")
        # cudaLimitStackSize = 0. Setting it (even to its default) makes the
        # driver drop the grown local-memory reservation. Per device.
        cur = qdev.current_device()
        for d in devices:
            qdev.set_device(d)
            rc = _CUDART.cudaDeviceSetLimit(ctypes.c_int(0), ctypes.c_size_t(1024))
            if rc != 0 and not getattr(_rest_trim, "_warned", False):
                _rest_trim._warned = True
                print(f"[serve] rest-trim: cudaDeviceSetLimit returned {rc} on "
                      f"cuda:{d}; local memory stays reserved", flush=True)
        qdev.set_device(cur)
    except OSError:
        pass                    # no libcudart to call: the allocator trim above still ran


def _maybe_empty_cache(bundle) -> None:
    """Trim the CUDA caching allocator ONLY when it is actually holding a
    lot of reserved-but-unused memory -- i.e. fragmentation really
    happened. qdev.empty_cache() is a full device sync (~ms, and it
    forces the next allocations to go back to the driver), so calling it
    after every request serialised the server and was a large part of why
    llm_server.py ran slower than chat.py. SGLang keeps a persistent KV pool and
    never frees; this is the middle ground -- free only the slack.
    """
    if not bundle.use_gpu:
        return
    import torch
    dev_mod = torch.xpu if bundle.gpu_dev == "xpu" else torch.cuda
    if _REST_TRIM and dev_mod is torch.cuda:
        _rest_trim()
        return
    try:
        reserved = dev_mod.memory_reserved()
        allocated = dev_mod.memory_allocated()
    except Exception:
        dev_mod.empty_cache()
        return
    slack = reserved - allocated
    # > 2 GiB of cached free blocks, and they are most of what is reserved:
    # a genuinely fragmented pool worth returning. A normal steady-state
    # request leaves far less and is skipped.
    if slack > 2 * 2**30 and slack > reserved * 0.5:
        dev_mod.empty_cache()


# ---------------------------------------------------------------------------
# Continuous-batching scheduler
# ---------------------------------------------------------------------------
# WHY THIS EXISTS: llm_server.py's default path runs speculative_generate()
# behind ONE global STATE["lock"] -- every request is fully serialised, so
# two concurrent Cline connections queue rather than share a forward pass.
# qv_band.decode.spec_decode.ContinuousBatchEngine is the real fix: a
# persistent decode loop that admits a NEW request into the
# currently-running batch at the top of every step (not "collect a batch,
# run it to completion" -- see that class's own docstring for why the
# earlier round-based design here still reproduced serialised-looking
# behaviour for any two requests that were not almost exactly
# simultaneous). The three classes below are the piece that makes llm_server.py's
# HTTP layer actually USE it: a single background thread owns the engine
# and calls step() in a tight loop -- checking the request queue before
# EVERY step, not just before a round -- while each HTTP handler thread
# pushes its own request in and blocks reading ITS OWN output queue, so a
# slow client never blocks a fast one's tokens from arriving, and the
# scheduler thread is the only thing that ever touches the model/cache.
#
# WHY IT LIVES HERE AND NOT IN qv_band.engine
# -------------------------------------------
# It was engine.batch_scheduler, then briefly qv_band.engine.batch_scheduler.
# Both were wrong, for the same reason: this is not a reusable primitive,
# it is one server's request-routing policy. There is exactly one caller
# (load() below constructs it, generate()/stream() submit to it, main()
# reports on it) and no second consumer will ever appear -- chat.py has no
# HTTP layer to route, and the pipelines are single-shot scripts.
#
# Its only qv_band contact is one lazy import of ContinuousBatchEngine in
# _run() below, and llm_server.py ALREADY reaches into that same module
# directly for IncStreamer and REQ_ID. So the "keep qv_band details out
# of the app layer" argument that justified the move cuts the other way
# here: the app layer was never insulated from spec_decode, and splitting
# the scheduler out only moved the STATE["scheduler"] contract across a
# package boundary it has no reason to cross. Inlining it also means the
# wiring in load() and the consumption in generate() can be read in one
# file, which is where a reader actually looks.
#
# SCOPE (matches ContinuousBatchEngine's own documented gaps): only
# qvb8_resident (BandedKVCache) requests use this path. int8/bf16
# KV caches have NO per-slot state built for them -- load() must keep routing
# those through the OLD STATE["lock"] path rather than silently degrading
# them under this scheduler, which would either crash (batch-size
# mismatch) or hang.
#
# NOT YET SUPPORTED, same as ContinuousBatchEngine: prefix-cache reuse
# across requests (every request prefills cold), abort/disconnect
# detection mid-generation for one slot without stopping the loop (a
# disconnect currently just lets that slot run to max_new/EOS with nobody
# reading its out_q -- wasted compute, not a hang, since drop happens on
# completion regardless of whether a reader remains).


def _batch_paused():
    """Context for code that runs the model outside the scheduler (vision):
    pauses the batch step loop if there is one, else a no-op."""
    sch = STATE.get("scheduler")
    return sch.exclusive() if sch is not None else contextlib.nullcontext()


class Overloaded(Exception):
    """The server cannot take this request now (waiting queue full, or it waited longer than --queue-wait): HTTP 429 /
    503 with Retry-After. Never a fault of the request itself, so a router tries another replica."""

    def __init__(self, msg: str, code: int = 429, retry_after: int = 5):
        super().__init__(msg)
        self.code, self.retry_after = code, retry_after


@dataclass
class Limits:
    """Admission control of the batch scheduler. 0 = no limit.

    WHY. The scheduler used to admit every queued request into the live batch at once; under a burst the only brake was
    the VRAM ceiling check inside a step, which fails the WHOLE batch. Now a request enters the batch only when it fits:

      max_live         requests decoding / prefilling together (slots). One request's speed falls as slots are added
                       (each verify step covers every live slot), and a one-card V100 cannot prefill two long prompts.
      max_live_tokens  token budget of the live batch (the KV cache grows with tokens). As SGLang: a live request
                       counts prompt + generated so far + min(output still allowed, clip_new) -- a client's large
                       max_tokens is NOT reserved whole. When the real tokens (prompt + generated) of the live
                       requests pass the budget, the request admitted last is RETRACTED: its slot is freed and it
                       goes back to the head of the queue with what it generated, and continues later (prefill of
                       prompt + generated, the saved prefix restores most of it). The client's stream just pauses.
      clip_new         output tokens reserved per request at most (SGLang SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION,
                       4096); 0 = reserve the whole max_tokens.
      max_queue        requests waiting for admission; one more is refused at once with 429 + Retry-After (a client
                       or router can go elsewhere instead of holding a socket open on a server that is hours behind).
      queue_wait_s     a request that waited this long without being admitted gets 503 + Retry-After.

    Order is strict first-in first-out: the head of the queue is admitted when it fits, nothing overtakes it (a short
    request never starves a long one). An EMPTY batch always admits the head, whatever its size, so a request larger
    than max_live_tokens still runs -- alone (it is never retracted: it is the only one).
    At the --max-memory-gb ceiling the engine stops the request admitted last; with other requests still live it is
    retracted the same way instead of ending."""
    max_live: int = 0
    max_live_tokens: int = 0
    max_queue: int = 0
    queue_wait_s: float = 0.0
    clip_new: int = 4096

    def any(self) -> bool:
        return bool(self.max_live or self.max_live_tokens or self.max_queue or self.queue_wait_s)


@dataclass
class _PendingRequest:
    """One HTTP request waiting for admission into the live batch.
    `out_q` is this request's own output channel -- the handler thread
    blocks reading it; the scheduler thread is the only writer."""
    ids: object                     # torch.Tensor (1, prompt_len)
    max_new: int
    temperature: float
    top_k: int
    top_p: float
    req_id: int
    out_q: "queue.Queue" = field(default_factory=queue.Queue)
    # Wall-clock time this request entered the live batch, set on
    # admission -- used only to report its own tok/s when it finishes.
    t_admitted: float = 0.0
    t_submitted: float = 0.0        # entered the waiting queue (Limits.queue_wait_s counts from here)
    cost: int = 0                   # admission estimate: prompt + min(max_new, clip_new) (Limits)
    n_prompt: int = 0               # the client's prompt (ids grows by the generated tokens on a retraction)
    max_new0: int = 0               # the client's output limit
    out_tokens: list = field(default_factory=list)   # every token sent to the client so far
    retracted: int = 0              # times its slot was freed and it went back to the queue
    ids0: object = None             # the client's prompt ids


class _StreamDone:
    """Sentinel pushed to a request's out_q when its generation is
    complete (whether by EOS, max_new, or the engine stopping)."""
    __slots__ = ("stats",)

    def __init__(self, stats):
        self.stats = stats


def _without_frames(e: Exception) -> Exception:
    """The same error for the client, without its traceback. The traceback keeps every frame of the failed call, and
    with them its GPU tensors (about 1.3 GB, measured on a one-card V100 after an OOM)."""
    clear_frames(e)
    try:
        return type(e)(*e.args)
    except Exception:
        return RuntimeError(repr(e))


class BatchScheduler:
    """One instance per server process. start() launches the background
    step-loop thread; submit() is what the HTTP handlers below call."""

    dead: str | None = None      # the reason, once the step-loop thread has ended for good (see _die)
    limits = Limits()            # admission control (see Limits); an instance gets its own in __init__
    refused = expired = 0
    _excl_waiting = 0            # callers waiting for the model outside the batch (image requests)

    def __init__(self, model, tok, drafter_factory, k: int,
                 kv_tau: float, kv_residual: int,
                 idle_poll_s: float = 0.01,
                 prefill_chunk: int | None = None, limits: "Limits | None" = None):
        self.limits = limits or Limits()
        self.refused = self.expired = 0          # counters for /health
        self.model = model
        self.tok = tok
        self.drafter_factory = drafter_factory
        self.k = k
        self.kv_tau = kv_tau
        self.kv_residual = kv_residual
        # Forwarded to the engine so --prefill-chunk applies to the
        # continuous-batching path too; without this it silently ran at
        # spec_decode's module default no matter what was asked for.
        self.prefill_chunk = prefill_chunk
        # How long to block waiting for the FIRST request when the engine
        # has no live slots at all (nothing to step()) -- irrelevant once
        # any slot is live, since the loop then checks the queue with a
        # zero-wait poll between every single step() instead (see _run):
        # a request must never wait for an in-progress generation, only
        # for the current step's forward (tens of ms), which is what
        # actually delivers real continuous batching.
        self.idle_poll_s = idle_poll_s
        self._q: "queue.Queue[_PendingRequest]" = queue.Queue()
        # Keyed by req_id, NOT slot bi -- ContinuousBatchEngine.step()
        # shifts every later slot's bi down by one whenever an earlier
        # slot finishes and is dropped (drop_slot's own index-shift
        # contract), so a bi captured at admission time goes stale the
        # instant any OTHER request completes. req_id is stable for the
        # request's whole lifetime.
        self._pending: dict[int, _PendingRequest] = {}
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._engine = None
        self._opened, self._cannot_start = threading.Event(), None      # the first engine, or why it cannot be built
        # The scheduler thread holds _model_lock for every drain+step(), so a
        # caller that must run the model itself (the vision route) can take
        # it via exclusive() and be sure no batched forward is in flight.
        # _excl_waiting makes the loop stand aside first: a bare Lock is not
        # FIFO and a tight step loop would otherwise re-take it forever.
        self._model_lock = threading.Lock()
        self._excl_waiting = 0
        self._excl_guard = threading.Lock()
        # Requests whose client is gone or whose stop string was hit: the step loop drops their
        # slots between steps. Without this a disconnected request kept decoding until max_new
        # (minutes), taking a share of every step from the requests still being read.
        self._cancel_ids: set[int] = set()
        self._queued_ids: set[int] = set()        # submitted, not yet admitted (guarded by _cancel_lock)
        self._cancel_lock = threading.Lock()
        # Set (to the reason) while the step loop is down after an error: every waiting request has been failed, new
        # ones fail at once, and the state endpoint answers 503 so a router stops sending here. _run starts it again.
        self.dead: str | None = None

    @contextlib.contextmanager
    def exclusive(self):
        """Run the model from another thread while the step loop is paused.

        step() flips the shared text config to the "qv_varlen" attention and
        points every attention module's _qv_active_past at the engine's cache
        for the duration of the call. A forward from any other thread in that
        window is routed into the batch's cache: it reads/writes the other
        requests' KV, and the batch's own tokens get corrupted. Live slots
        keep their state while paused and resume afterwards."""
        with self._excl_guard:
            self._excl_waiting += 1
        try:
            with self._model_lock:
                yield
        finally:
            with self._excl_guard:
                self._excl_waiting -= 1

    def cancel(self, req_id: int) -> None:
        """Ask the step loop to drop request `req_id` (still queued, or already live) at its
        next opportunity. Safe from any thread; a request that already finished is ignored."""
        with self._cancel_lock:
            self._cancel_ids.add(req_id)

    def _cancel_snapshot(self) -> set:
        with self._cancel_lock:
            return set(self._cancel_ids)

    def _apply_cancels(self) -> None:
        with self._cancel_lock:
            ids = set(self._cancel_ids)
        if not ids or self._engine is None:
            return
        done = set()
        for req_id in ids:
            for bi, slot in enumerate(self._engine.slots):
                if slot is not None and slot.req_id == req_id:
                    self._engine._drop(bi)
                    self._engine.finished.pop(req_id, None)
                    self._pending.pop(req_id, None)
                    print(f"[scheduler] req #{req_id} cancelled -- slot freed, batch now "
                          f"{[x.req_id for x in self._engine.slots if x is not None]}",
                          file=sys.__stdout__, flush=True)
                    done.add(req_id)
                    break
        with self._cancel_lock:
            # Matched ids are done. An id that is neither live nor still queued belongs to a request
            # that already finished (the client left just as it completed): nothing left to cancel.
            self._cancel_ids -= done | (ids - self._queued_ids)

    def start(self) -> None:
        """Start the loop and wait until it has tried to build its engine. A problem that trying again cannot solve
        (anything but too little memory) stops the start."""
        self._thread = threading.Thread(target=self._run, name="batch-scheduler",
                                        daemon=True)
        self._thread.start()
        self._opened.wait()
        if self._cannot_start is not None:
            raise self._cannot_start

    def stop(self) -> None:
        """Signal the step-loop thread to exit, and unblock any caller
        whose request is still sitting in the submit queue (never admitted
        into a live batch, so it would otherwise never receive anything on
        its out_q -- the caller's `out_q.get()` would block forever, since
        nothing shuts down and drains this queue on its own once the loop
        thread has exited).

        A request already admitted into the live batch (in self._pending,
        not self._q) is NOT touched here: the step-loop thread checks
        self._stop itself and is responsible for finishing or aborting
        those in flight before it exits.
        """
        self._stop.set()
        while True:
            try:
                req = self._q.get_nowait()
            except queue.Empty:
                break
            with self._cancel_lock:
                self._queued_ids.discard(req.req_id)
            req.out_q.put(RuntimeError("scheduler stopped before this "
                                       "request was admitted"))

    def join(self, timeout: float | None = None) -> None:
        """Wait for the step-loop thread to actually exit.

        stop() only SETS the flag -- the thread may still be mid-step()
        (a forward pass takes tens of ms). The interpreter is about to
        finalize, so the caller needs to know the thread is really gone
        before stdout is torn down; otherwise the daemon thread can print()
        into a finalizing interpreter and abort the process with
        "_enter_buffered_busy: could not acquire lock".
        """
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout)

    def pool_state(self) -> dict:
        """Load and restorable prefixes, for the router (servers/router.py). Read from the HTTP thread while the
        engine runs: a best-effort snapshot (list copies), never a lock on the scheduler."""
        from ai_engine.servers.pool_keys import prefix_key
        with self._q.mutex:                      # a plain list(deque) can meet a put/get from another thread
            queued = list(self._q.queue)
        load = {"queued": len(queued), "queued_prompt_tokens": sum(int(r.ids.shape[-1]) for r in queued),
                "queued_decode_tokens": sum(int(r.max_new) for r in queued), "running": 0,
                "running_prefill_tokens": 0, "running_decode_tokens": 0}
        prefixes, held = [], []
        eng = self._engine
        if eng is not None:
            pending = dict(eng._pending_prompts)
            for sl in list(eng.slots):
                if sl is None or sl.done:
                    continue
                load["running"] += 1
                p = pending.get(sl.bi)
                load["running_prefill_tokens"] += int(p.shape[-1]) if p is not None else 0
                load["running_decode_tokens"] += max(0, int(sl.max_new) - len(sl.out_ids))
            sh = getattr(eng, "_shared", None)
            if sh is not None:                      # the machine's pool: every entry by its last whole block
                from ai_engine.servers.pool_xfer import keyed_entries
                ke = keyed_entries(sh)
                prefixes.extend(sorted({(L, h) for _, L, h, _ in ke}))
                if not os.environ.get("QV_PREFIX_LOCAL_ONLY"):       # a split model's entries are not mirrored
                    held.extend(sorted({(h, n) for _, _, h, n in ke}))
            else:
                cache = self.__dict__.setdefault("_pool_key_cache", {})
                live = set()
                for e in list(eng._prefix_store):
                    t = e["tokens"]
                    live.add(id(t))
                    if id(t) not in cache:
                        cache[id(t)] = (t, prefix_key(list(t)))  # the list is kept with its key: its id stays unique
                    k = cache[id(t)][1]
                    if k is not None:
                        prefixes.append(k)
                for i in [i for i in cache if i not in live]:
                    del cache[i]
        lim = self.limits
        load["live_tokens"] = self.live_tokens()
        # what a router needs to stop sending before it is refused: "accepting" False = the waiting queue is full
        return {"load": load, "prefixes": prefixes, "held": held,
                "limits": {"max_live": self.max_live() or 0,
                           "max_live_tokens": lim.max_live_tokens,
                           "max_queue": lim.max_queue, "queue_wait_s": lim.queue_wait_s},
                "accepting": not (lim.max_queue and load["queued"] >= lim.max_queue),
                "refused": self.refused, "expired": self.expired}

    def submit(self, ids, max_new: int, temperature: float, top_k: int,
               top_p: float, req_id: int) -> "queue.Queue":
        """Push a request; returns the Queue the caller must block-read
        from. Each item read is either an int (a real token id, emit it)
        or a _StreamDone (generation over -- .stats holds the final
        Stats). Admitted into the LIVE batch at the top of the scheduler
        thread's very next step() -- never behind a whole other
        generation finishing first."""
        req = _PendingRequest(ids=ids, max_new=max_new, temperature=temperature,
                              top_k=top_k, top_p=top_p, req_id=req_id)
        req.t_submitted = time.time()
        req.ids0, req.n_prompt, req.max_new0 = ids, int(ids.shape[-1]), int(max_new)
        req.cost = self._reserve(req)
        self.check_queue()                       # Overloaded when the waiting queue is full
        if self.dead is not None:                # nobody would ever read the queue
            req.out_q.put(self._dead_error())
            return req.out_q
        with self._cancel_lock:
            self._queued_ids.add(req_id)
        self._q.put(req)
        if self.dead is not None:                # it died between the check and the put: _die may have missed this one
            self._fail_queued(self._dead_error())
        return req.out_q

    def check_queue(self) -> None:
        """Raise Overloaded when one more request may not wait here (Limits.max_queue). Called by submit, and by the
        HTTP handler BEFORE it sends any header, so a refusal is a clean 429."""
        lim = self.limits
        # image requests wait for the model outside the batch queue (exclusive()): they count as waiting too
        waiting = self._q.qsize() + self._excl_waiting
        if lim.max_queue and waiting >= lim.max_queue:
            self.refused += 1
            raise Overloaded(f"{waiting} requests are already waiting on this server (--max-queue "
                             f"{lim.max_queue}): try again shortly", 429, self.retry_after())

    def retry_after(self) -> int:
        """Seconds a refused client should wait: the time the work in front of it takes at the speed of the last
        finished request, between 1 and 120."""
        tps = getattr(self, "_last_tps", 0.0) or 10.0
        with self._q.mutex:
            ahead = sum(r.max_new for r in self._q.queue)
        ahead += sum(max(0, r.max_new) for r in list(self._pending.values()))
        return int(min(120, max(1, ahead / tps / max(1, self.max_live() or len(self._pending) or 1))))

    def _reserve(self, r: "_PendingRequest") -> int:
        """Tokens a request holds in the budget: prompt + generated + min(output still allowed, clip_new)."""
        n = len(r.out_tokens)
        left = max(0, r.max_new0 - n)
        clip = self.limits.clip_new
        return r.n_prompt + n + (min(left, clip) if clip > 0 else left)

    def live_tokens(self) -> int:
        return sum(self._reserve(r) for r in list(self._pending.values()))

    def _requeue(self, req: "_PendingRequest", why: str) -> None:
        """Retraction: the request (its slot already freed) goes back to the HEAD of the queue and continues from what
        it generated: its prompt becomes prompt + generated, its limit what is left. Nothing is sent to the client."""
        import torch
        n = len(req.out_tokens)
        if n >= req.max_new0:                    # nothing left to generate: it is done
            req.out_q.put(_StreamDone(None))
            return
        req.ids = torch.cat([req.ids0.reshape(1, -1),
                             torch.tensor([req.out_tokens], dtype=req.ids0.dtype, device=req.ids0.device)], dim=1) if n else req.ids0
        req.max_new = req.max_new0 - n
        req.retracted += 1
        req.cost = self._reserve(req)
        req.t_submitted = time.time()
        with self._cancel_lock:
            self._queued_ids.add(req.req_id)
        with self._q.mutex:
            self._q.queue.appendleft(req)
            self._q.unfinished_tasks += 1
            self._q.not_empty.notify()
        print(f"[scheduler] req #{req.req_id} retracted ({why}) after {n} generated tokens: back at the head of the "
              f"queue, continues with {int(req.ids.shape[-1])} tokens of context", file=sys.__stdout__, flush=True)

    def _retract_over_budget(self) -> None:
        """Real tokens of the live batch past max_live_tokens: free the request admitted last, while more than one runs."""
        lim, eng = self.limits, self._engine
        if not lim.max_live_tokens or eng is None:
            return
        while len(self._pending) > 1:
            real = sum(r.n_prompt + len(r.out_tokens) for r in self._pending.values())
            if real <= lim.max_live_tokens:
                return
            req = max(self._pending.values(), key=lambda r: r.t_admitted)
            for bi, slot in enumerate(eng.slots):
                if slot is not None and slot.req_id == req.req_id:
                    eng._drop(bi)
                    break
            eng.finished.pop(req.req_id, None)
            self._pending.pop(req.req_id, None)
            self._requeue(req, f"live batch {real} tokens > --max-live-tokens {lim.max_live_tokens}")

    def max_live(self) -> int | None:
        """The most requests that run at once: the smaller of the launcher's limit and the model's own (a TP service has
        a fixed number of slots). None: any number."""
        return min((n for n in (self.limits.max_live, getattr(self.model, "max_live", None)) if n), default=None)

    def _fits(self, req: "_PendingRequest") -> bool:
        """May `req` enter the live batch now? (Limits.) An empty batch always admits."""
        lim, n, most = self.limits, len(self._pending), self.max_live()
        if n == 0:
            return True
        if most and n >= most:
            return False
        return not (lim.max_live_tokens and self.live_tokens() + req.cost > lim.max_live_tokens)

    def _dead_error(self) -> RuntimeError:
        return RuntimeError(f"the server's scheduler is starting again after an error ({self.dead}): try again soon")

    def _fail_queued(self, err: Exception) -> None:
        while True:
            try:
                req = self._q.get_nowait()
            except queue.Empty:
                return
            with self._cancel_lock:
                self._queued_ids.discard(req.req_id)
            req.out_q.put(err)

    def _die(self, e: BaseException) -> None:
        """The step loop raised outside a step, or the engine could not be rebuilt after a failed one. Every admitted
        and queued request gets the error, and the server reports itself unusable until the loop runs again (_run)."""
        self.dead = f"{type(e).__name__}: {e}"
        print(f"[scheduler] the step loop ended: {self.dead} -- its requests fail", file=sys.__stdout__, flush=True)
        err = self._dead_error()
        for req in list(self._pending.values()):
            req.out_q.put(err)
        self._pending.clear()
        self._fail_queued(err)

    def _drain_new_requests(self) -> None:
        """Admit every currently-queued request into the engine's live
        batch, right before the next step() -- this is what makes
        admission happen at STEP granularity instead of round
        granularity: a request that arrives while other slots are
        mid-generation is picked up here on the very next iteration of
        the loop below (worst case one in-flight step's latency, not one
        whole generation)."""
        while True:
            # Strict FIFO with admission control: look at the head; a cancelled or expired head leaves the queue, a
            # head that does not fit the live batch STAYS (and nothing behind it is admitted before it).
            with self._q.mutex:
                head = self._q.queue[0] if self._q.queue else None
            if head is None:
                return
            with self._cancel_lock:
                cancelled = head.req_id in self._cancel_ids
            waited = time.time() - head.t_submitted
            # a retracted request has already streamed tokens: it waits, it is never refused
            expired = bool(self.limits.queue_wait_s and waited > self.limits.queue_wait_s and self._pending
                           and not head.out_tokens)
            if not cancelled and not expired and not self._fits(head):
                if not getattr(head, "_held_logged", False):
                    head._held_logged = True
                    print(f"[scheduler] req #{head.req_id} waits for room: {len(self._pending)} live "
                          f"(max {self.max_live() or 'none'}), {self.live_tokens()} live tokens + {head.cost} "
                          f"(max {self.limits.max_live_tokens or 'none'}); {self._q.qsize()} waiting",
                          file=sys.__stdout__, flush=True)
                return
            try:
                req = self._q.get_nowait()       # this thread is the only consumer: it is the head just looked at
            except queue.Empty:
                return
            with self._cancel_lock:
                self._queued_ids.discard(req.req_id)
                if req.req_id in self._cancel_ids:
                    self._cancel_ids.discard(req.req_id)
                    print(f"[scheduler] req #{req.req_id} cancelled before admission",
                          file=sys.__stdout__, flush=True)
                    continue
            if expired:
                self.expired += 1
                print(f"[scheduler] req #{req.req_id} waited {waited:.0f}s for a slot (--queue-wait "
                      f"{self.limits.queue_wait_s:g}): refused", file=sys.__stdout__, flush=True)
                req.out_q.put(Overloaded(f"waited {waited:.0f}s for a free slot on this server: try again", 503,
                                         self.retry_after()))
                continue
            thread_name = threading.current_thread().name
            print(f"[scheduler] admitting req #{req.req_id} on thread="
                  f"{thread_name}, prompt {req.ids.shape[-1]} tok, "
                  f"live_slots_before={len(self._engine.slots) if self._engine else 0}",
                  file=sys.__stdout__, flush=True)

            def _make_on_token(rq):
                def _on_token(tok_id):
                    rq.out_tokens.append(tok_id)
                    rq.out_q.put(tok_id)
                return _on_token

            try:
                self._engine.add_request(
                    req.ids, max_new=req.max_new, temperature=req.temperature,
                    top_k=req.top_k, top_p=req.top_p, req_id=req.req_id,
                    on_token=_make_on_token(req))
            except Exception as e:
                # Report to THIS request and keep the loop alive. Uncaught,
                # the exception left _run(), killed the scheduler thread,
                # and every client already blocked on out_q.get() waited
                # forever with the server looking idle. The failed request
                # never entered self._pending, so only its own queue needs
                # the exception; running requests keep streaming.
                print(f"[scheduler] admit failed for req #{req.req_id}: {e!r}",
                      file=sys.__stdout__, flush=True)
                traceback.print_exc(file=sys.__stdout__)
                req.out_q.put(_without_frames(e))
                if self._engine.half_added:      # nothing more is added: _run_loop builds the engine again
                    return
                continue
            req.t_admitted = time.time()
            self._pending[req.req_id] = req
            live = [s.req_id for s in self._engine.slots if s is not None]
            print(f"[scheduler] batch now {len(live)} live: {live} "
                  f"(waiting in queue: {self._q.qsize()})",
                  file=sys.__stdout__, flush=True)

    def _new_engine(self):
        """The model's batch engine: a TP service brings its own (engine/tp_service), a BatchTarget (adapter with its
        own forward) runs on engine/target_engine.TargetBatchEngine, every HF-skeleton model on ContinuousBatchEngine."""
        if hasattr(self.model, "make_engine"):               # a TP service
            return self.model.make_engine(self.tok, self.prefill_chunk)
        if getattr(self.model, "_qv_batch_target", False):
            from qv_band.api import TargetBatchEngine
            return TargetBatchEngine(self.model, self.tok, prefill_chunk=self.prefill_chunk,
                                     drafter_factory=self.drafter_factory)     # an observer (deeponet-record), if any
        from qv_band.api import ContinuousBatchEngine
        return ContinuousBatchEngine(
            self.model, self.tok, drafter_factory=self.drafter_factory,
            k=self.k, kv_tau=self.kv_tau, int8_residual_length=self.kv_residual,
            prefill_chunk=self.prefill_chunk)

    def _run(self) -> None:
        """The step loop, for as long as the server runs. An error outside a step (the engine could not be rebuilt, for
        example) fails the requests that are here, gives the memory back, and the loop starts again. Until it runs,
        new requests fail at once and the state endpoint answers 503, so a router sends them to another server."""
        wait = 1.0
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self._run_loop()
                return                           # asked to stop
            except SystemExit as e:              # a setting this model cannot run with: trying again cannot help
                if not self._opened.is_set():
                    self._cannot_start = e
                    self._opened.set()
                    return
                traceback.print_exc(file=sys.__stdout__)
                self._die(e)
                return
            except BaseException as e:           # noqa: BLE001 -- this thread must not end
                if not self._opened.is_set():
                    if not is_oom(e):
                        self._cannot_start = e
                        self._opened.set()
                        return
                    self._opened.set()
                traceback.print_exc(file=sys.__stdout__)
                self._die(e)
                self._engine = None
                check_devices()
                free_memory(e)
            wait = 1.0 if time.monotonic() - t0 > 60 else min(wait * 2, 30.0)
            print(f"[scheduler] starting again in {wait:.0f} s", file=sys.__stdout__, flush=True)
            self._stop.wait(wait)

    def _open_engine(self):
        with self._model_lock:                   # it may run the model: never beside an image chat
            self._engine = engine = self._new_engine()
        engine.cancel_check = self._cancel_snapshot
        engine.over_ceiling = vram_abort_check
        if self.dead is not None:
            self.dead = None
            print("[scheduler] running again", file=sys.__stdout__, flush=True)
        self._opened.set()
        return engine

    def _after_failed_step(self, e: BaseException) -> None:
        """The step of every live request failed, and with it the engine's cache. Out of memory: one request ends with
        the error -- the one with the most prompt left to read, or the one admitted last -- and the others go back to
        the queue and continue from what they generated. Each time one request less runs, so this ends. Any other
        error cannot be traced to one request: all of them end."""
        pending = list(self._pending.values())
        engine = self._engine
        if is_oom(e) and len(pending) > 1 and engine is not None:
            self._reap_finished()                # what this step had already finished is not affected
            pending = sorted(self._pending.values(), key=lambda q: q.t_admitted)
            left = {s.req_id: int(p.numel()) for bi, p in dict(engine._pending_prompts).items()
                    if bi < len(engine.slots) and (s := engine.slots[bi]) is not None and s.req_id in self._pending}
            if pending:
                victim = self._pending.pop(max(left, key=left.get) if left else pending[-1].req_id)
                print(f"[scheduler] out of memory: req #{victim.req_id} ends, {len(self._pending)} continue",
                      file=sys.__stdout__, flush=True)
                self._requeue_live("out of memory")
                victim.out_q.put(e)
                return
        self._pending.clear()
        for q in pending:
            q.out_q.put(e)

    def _requeue_live(self, why: str) -> None:
        """The engine is built again: its requests go to the head of the queue, the oldest first, and continue."""
        self._reap_finished()                    # what had already finished is not affected
        live = sorted(self._pending.values(), key=lambda q: q.t_admitted)
        self._pending.clear()
        for q in reversed(live):                 # each goes to the head: the oldest must end up first
            self._requeue(q, why)

    def _run_loop(self) -> None:
        from qv_band.api import ContinuousBatchEngine
        print("[scheduler] continuous-batching engine thread started",
              file=sys.__stdout__, flush=True)
        _enter_home(self.model)              # this thread's kernels launch on the model's card, not on cuda:0
        engine = self._open_engine()
        last_active = time.monotonic()
        trimmed = False
        while not self._stop.is_set():
            if engine.has_work():
                last_active = time.monotonic()
            if not engine.has_work():
                # Nothing live: block on the queue instead of busy-polling
                # an idle engine. As soon as one request arrives it is
                # admitted and stepping starts immediately.
                # (wait WITHOUT taking the request out: taking it and putting it back moved it behind requests that
                # arrived meanwhile, which broke the first-in first-out order admission control relies on)
                with self._q.not_empty:
                    if not self._q.queue:
                        self._q.not_empty.wait(0.5)
                    first = bool(self._q.queue)
                if not first:
                    # Idle long enough: hand the allocator's cached-but-unused
                    # blocks back to the driver once (weights stay resident).
                    if (not trimmed and
                            time.monotonic() - last_active >= IDLE_TRIM_S):
                        trimmed = True
                        try:
                            import gc
                            import torch
                            gc.collect()
                            if qdev.is_available():
                                before = qdev.reserved()
                                qdev.empty_cache()
                                print(f"[scheduler] idle {IDLE_TRIM_S:.0f}s: "
                                      f"released "
                                      f"{(before - qdev.reserved()) / 2**30:.1f} GiB "
                                      f"of cached GPU memory",
                                      file=sys.__stdout__, flush=True)
                        except Exception as e:
                            print(f"[scheduler] idle trim failed: {e!r}",
                                  file=sys.__stdout__, flush=True)
                    continue
                trimmed = False              # _drain_new_requests below admits it
                if not engine.connected():   # a remote stage was lost while nothing ran
                    self._engine = engine = None
                    free_memory()
                    engine = self._open_engine()

            while self._excl_waiting and not self._stop.is_set():
                time.sleep(0.002)
            step_err = None
            with self._model_lock:
                try:
                    self._apply_cancels()
                except Exception as e:
                    # Dropping a slot touches the shared cache; a failure may leave it inconsistent, so it
                    # takes the same path as a failed step (fail the batch, rebuild the engine) instead of
                    # killing this thread and leaving every client waiting.
                    step_err = e
                if step_err is None:
                    self._drain_new_requests()
                    if not engine.half_added:
                        if not engine.has_work():
                            continue
                        try:
                            engine.step()
                        except Exception as e:
                            step_err = e
            if step_err is not None or engine.half_added:
                if step_err is not None:
                    print(f"[scheduler] step failed: {step_err!r}", file=sys.__stdout__, flush=True)
                    if not is_oom(step_err):
                        traceback.print_exception(step_err, file=sys.__stdout__)
                    e = _without_frames(step_err)
                    step_err = None
                    self._after_failed_step(e)
                else:                            # a request failed half way into the batch, and has been told so
                    self._requeue_live("another request could not be added")
                # Release the failed engine's KV cache BEFORE building
                # the replacement. Dropping the reference alone leaves
                # the old cache resident until Python happens to collect
                # it, so the two would briefly coexist -- and the most
                # likely reason to be here at all is an OOM, which is
                # exactly when that must not happen.
                self._engine = engine = None
                check_devices()
                free_memory()
                engine = self._open_engine()
                continue

            # A slot that finished this step is already dropped from
            # engine.slots inside step() itself -- detect completion here
            # by req_id (stable across bi shifts, see _pending's own
            # comment) no longer appearing among the engine's live slots.
            self._reap_finished()
            self._retract_over_budget()

    def _reap_finished(self) -> None:
        """Push _StreamDone (carrying the request's final Stats) for any
        request the engine just finished and dropped this step (see
        ContinuousBatchEngine._drop, which stashes (req_id, out_ids,
        stats) into engine.finished right before removing the slot)."""
        engine = self._engine
        for req_id, (_, _out_ids, stats) in list(engine.finished.items()):
            req = self._pending.pop(req_id, None)
            del engine.finished[req_id]
            if (req is not None and getattr(stats, "vram_stop", False) and self._pending
                    and len(req.out_tokens) < req.max_new0):
                self._requeue(req, "VRAM ceiling")       # others keep running; it continues when there is room
                continue
            if req is not None and getattr(stats, "error", None) is not None:      # this request only (a TP service)
                print(f"[scheduler] req #{req_id} failed: {stats.error!r}", file=sys.__stdout__, flush=True)
                req.out_q.put(_without_frames(stats.error))
                continue
            if req is not None:
                req.out_q.put(_StreamDone(stats))
                dt = time.time() - getattr(req, "t_admitted", time.time())
                n = len(_out_ids)
                if n and dt > 0:
                    self._last_tps = n / dt      # for Retry-After estimates
                live = [s.req_id for s in engine.slots if s is not None]
                # Cheap here: a completion is rare compared to a step.
                kv = ""
                try:
                    m = engine.past.memory_report() if engine.past else {}
                    if m.get("total_bytes"):
                        kv = f", kv now {m['total_bytes'] / 2**30:.2f}GiB"
                except Exception:
                    pass
                print(f"[scheduler] req #{req_id} done: {n} tok in {dt:.1f}s "
                      f"({n / max(dt, 1e-9):.1f} tok/s) -- "
                      f"batch now {len(live)} live: {live}{kv}",
                      file=sys.__stdout__, flush=True)



def _enter_home(model) -> None:
    """Make the model's home card (the pipeline's main card) the CURRENT device of the calling thread. Triton and the
    qvb8 extension launch on the current device, which is cuda:0 in every new thread (github issue #1)."""
    try:
        from qv_band.api import home_device
        home = home_device(model)
        if home is not None and home.type == "cuda":
            import torch
            qdev.set_device(home)
    except Exception:                        # noqa: BLE001 - CPU / XPU backends have no current CUDA device
        pass


