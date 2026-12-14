"""A language model served by tensor parallel processes (torchrun, one process per card), for every model with a TPPlan
(ModelAdapter.tp_plan). It sits behind the same server and scheduler as every other model.

  every rank      build(): its share of the model and the decoder of the chosen mode
  the one that    TPService, which the server holds as its model. The scheduler talks to a TPEngine; its requests become
  answers         Jobs, and one thread computes them (Mode.lead).
  the others      Mode.follow, for as long as the process runs: build() never returns there

The launcher fixes the mode (TPOptions):
  slots 1         one request at a time: long contexts, saved prefixes, pictures, a drafter (run/tp_graph)
  slots N         N requests share every step (run/tp_batch; with a drafter run/tp_batch_spec)
  pp              one pipeline stage per machine, TP inside each, N requests in flight (run/tp_pipe)

Each Mode has lead(jobs), follow() and vision (takes pictures). A failed request ends alone where it can (parallel/guard);
when a loop itself fails, the process ends and the launcher starts the service again."""
from __future__ import annotations

import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from types import SimpleNamespace

import torch


from qv_band.parallel import group
from qv_band.backends import device as qdev
from qv_band.common.recover import free_memory
from qv_band.parallel import guard
from qv_band.run.start_plan import bind_parts

MARGIN = 16                      # positions a request leaves free: the last block of drafts is checked past its end


@dataclass(frozen=True)
class TPOptions:
    """What the launcher chose. The same on every rank."""
    slots: int = 1                       # requests computed together
    ctx: int | None = None               # positions per request (None: the model's own limit)
    weights: tuple | None = None         # the share of each rank (None: equal)
    drafter: str | None = None           # the drafter's checkpoint folder (--draft-model)
    drafter_kind: str = "dflash"         # which drafter (qv_band.decode.drafters); it must say TP = True
    draft_k: int | None = None           # tokens it drafts per step (None: its whole block)
    draft_split: bool = False            # split the drafter over the ranks too (else each has all of it)
    kv_window: int | None = None         # KV positions kept on the card; older ones are in host memory
    prefix_grid: int = 8192              # a saved state every N prompt tokens
    prefill_chunk: int = 512             # prompt tokens per prefill step (--prefill-chunk; the same on every rank)
    prefix_max: int = 8                  # saved states per rank, in host memory
    pp: bool = False
    problems: tuple = ()                 # given settings that a model of the common TP loader cannot follow


def answers(pp: bool) -> bool:
    """Whether this process serves HTTP: rank 0, or with pipeline stages the first rank of the last machine."""
    env = lambda name, default: int(os.environ.get(name, default))
    if pp:
        return env("LOCAL_RANK", 0) == 0 and env("GROUP_RANK", 0) == env("GROUP_WORLD_SIZE", 1) - 1
    return env("RANK", 0) == 0


# ---- between the scheduler's thread and the loop that computes ------------------------------------------------------
class Job:
    """One request. The loop calls put() and end(); the scheduler may set cancel at any time."""

    def __init__(self, req_id, ids, max_new, sampling=(0.0, 0, 1.0), on_token=None, picture=None, changed=None):
        from qv_band.engine.stats import Stats
        self.req_id, self.ids, self.max_new = req_id, list(ids), int(max_new)
        self.sampling = sampling                 # (temperature, top_k, top_p); temperature 0: greedy
        self.picture = picture                   # picture(embedding, device) -> (ids, embeddings, positions, rope delta)
        self.on_token, self.changed = on_token, changed or (lambda: None)
        self.out, self.stats, self.error, self.done, self.cancel = [], Stats(), None, False, False

    def put(self, toks) -> None:
        self.out.extend(toks)
        self.stats.emitted += len(toks)
        if self.on_token is not None and not self.cancel:
            for t in toks:
                self.on_token(t)
        self.changed()

    def end(self, error: BaseException | None = None) -> None:
        self.error, self.done = error, True
        self.changed()


class _Slot:
    """A live request as the scheduler sees it."""

    def __init__(self, job, bi):
        self.job, self.bi, self.req_id, self.max_new = job, bi, job.req_id, job.max_new

    out_ids = property(lambda self: self.job.out)
    done = property(lambda self: self.job.done)


class TPEngine:
    """The scheduler's view of a TPService. It computes
    nothing: step() waits for news from the loop and hands over what has ended."""
    half_added = False                   # a request is only put into a queue
    past = None
    _shared = None

    def __init__(self, service):
        self.service = service
        self.slots, self.finished, self._prefix_store = [], {}, []
        self.cancel_check = self.over_ceiling = None
        self._news = threading.Event()

    def connected(self) -> bool:
        return True

    @property
    def _pending_prompts(self) -> dict:
        return {s.bi: torch.empty(len(s.job.ids)) for s in self.slots if not s.job.out}

    def has_work(self) -> bool:
        return bool(self.slots)

    def add_request(self, ids, *, max_new, temperature=0.0, top_k=0, top_p=1.0, req_id=0, on_token=None, **_):
        job = Job(req_id, ids.reshape(-1).tolist(), max_new, (float(temperature), int(top_k), float(top_p)), on_token,
                  changed=self._news.set)
        self.slots.append(_Slot(job, len(self.slots)))
        self.service.jobs.put(job)

    def _drop(self, bi: int) -> None:
        """The client left: the loop ends the job at its next look; its tokens go nowhere."""
        self.slots.pop(bi).job.cancel = True
        self._number()

    def _number(self) -> None:
        for i, s in enumerate(self.slots):
            s.bi = i

    def step(self) -> None:
        self._news.wait(0.05)
        self._news.clear()
        for s in [s for s in self.slots if s.job.done]:
            self.slots.remove(s)
            s.job.stats.error = s.job.error          # the scheduler gives it to this request only
            self.finished[s.req_id] = (None, s.job.out, s.job.stats)
        self._number()


class TPService(torch.nn.Module):
    """What the server holds as its model. The weights are spread over the ranks, and a setting changed here would
    reach one rank only, so it has no sub-modules."""
    _qv_batch_target = True              # its own forward: served by its own engine (make_engine)

    state_layout = "tp-graph-1"           # a saved prefix: run/tp_graph export_prefix (the shared pool's tag carries it)

    def __init__(self, mode, config, options: TPOptions, ctx: int, device, dtype, about: str):
        super().__init__()
        self.mode, self.config, self.options, self.device, self.dtype = mode, config, options, torch.device(device), dtype
        self.ctx_size, self.max_live, self.takes_pictures = ctx - MARGIN, options.slots, mode.vision
        self._qv_kv_desc, self._qv_home = about, self.device
        self.jobs: queue.Queue = queue.Queue()

    def make_engine(self, tok=None, prefill_chunk=None) -> TPEngine:
        return TPEngine(self)

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True, name="tp-loop").start()

    def _run(self) -> None:
        try:
            qdev.set_device(self.device)
            with torch.no_grad():
                self.mode.lead(self.jobs)
        except BaseException as e:                   # noqa: BLE001 -- never end without saying why
            import traceback
            traceback.print_exception(e, file=sys.stdout)
            guard.stop(f"the serving loop ended: {type(e).__name__}: {e}")

    def run(self, max_new, sampling, picture, on_token=None, gone=None, waiting=None) -> Job:
        """Compute a chat with pictures, outside the scheduler, and wait for it. gone(): the client left. waiting(): called
        about once a second. All three run on this thread, and never on the loop's: a slow client would hold every
        card there, and an error in them would fail the request on all of them."""
        news, sent = threading.Event(), 0
        job = Job(-1, [], max_new, sampling, None, picture, news.set)
        self.jobs.put(job)
        try:
            while True:
                ended = job.done                     # read before the tokens, so that none is missed
                for t in job.out[sent:]:
                    sent += 1
                    if on_token is not None:
                        on_token(t)
                if ended:
                    break
                if gone is not None and gone():
                    job.cancel = True
                if not news.wait(1.0) and waiting is not None:
                    waiting()
                news.clear()
        except BaseException:
            job.cancel = True
            raise
        if job.error is not None:
            raise job.error
        return job


# ---- one request at a time ----------------------------------------------------------------------------------------------
class OneByOne:
    """run/tp_graph.generate on every rank: each request is computed to its end before the next one starts."""
    vision = True
    BEAT, TEXT, PICTURE = 0, 1, 2

    def __init__(self, model, tcfg, tp, device, o: TPOptions, ctx: int, eos, turn_token=None):
        from qv_band.run import tp_graph as G
        self.G, self.tp, self.dev, self.eos, self.turn_token, self.ctx = G, tp, device, eos, turn_token, ctx
        self.drafter, block = build_drafter(model, tp, device, o), 8
        if self.drafter is not None:
            block = min(self.drafter.block_size, (o.draft_k or self.drafter.block_size) + 1)
        self.dec = G.StaticDecoder(model, tcfg, device, ctx, t_max=block, kv_window=o.kv_window,
                                   capture_layers=self.drafter.capture_layers if self.drafter else ())
        self.dec.capture(sizes=(1, block))
        self.dec.prefix = G.PrefixCache(o.prefix_grid, o.prefix_max)      # this rank's share of the saved prefixes
        self.dec.prefill_chunk = o.prefill_chunk
        self.dec.tp = tp
        self.embed, self.hidden = model.get_input_embeddings(), tcfg.hidden_size
        self.hdr = torch.zeros(4, dtype=torch.long, device=device)        # kind, prompt tokens, new tokens, turn mark
        self.sph = torch.zeros(3, dtype=torch.float64, device=device)     # temperature, top_k, top_p

    def _generate(self, ids, max_new, sampling, mark, vis, on_tokens=None, stop=None):
        self.dec.prefix.marks = {mark} if mark else set()     # one more saved state: the end of the last turn
        return self.G.generate(self.dec, ids, max_new, self.drafter, self.tp, self.eos, on_tokens=on_tokens, prefill="hf",
                               vis=vis, temperature=sampling[0], top_k=int(sampling[1]), top_p=sampling[2], stop=stop)

    def _forget(self, e) -> None:
        self.G.forget(self.dec, self.drafter)
        free_memory(e)

    def turn_mark(self, ids) -> int:
        """Where the conversation so far ends: the last start-of-turn token, which begins the answer. A state saved there
        serves the next turn, even when the chat template writes an old answer differently (Qwen3.5 leaves out its
        empty <think> block)."""
        if self.turn_token is None or self.turn_token not in ids:
            return 0
        return len(ids) - 1 - ids[::-1].index(self.turn_token)

    def _picture(self, job):
        """On this rank alone, before any command: the prompt with its pictures' features."""
        ids, emb, pos, delta = job.picture(self.embed, self.dev)
        if len(ids) + MARGIN >= self.ctx or len(ids) > self.dec.W:
            raise ValueError(f"the prompt with its pictures has {len(ids)} tokens, this service holds "
                             f"{min(self.ctx - MARGIN, self.dec.W)}")
        job.ids, job.max_new = ids, max(1, min(job.max_new, self.ctx - len(ids) - MARGIN))
        return emb.to(torch.float16).contiguous(), pos.to(self.dev).contiguous(), delta

    def lead(self, jobs) -> None:
        tp = self.tp
        while True:
            try:
                job = jobs.get(timeout=group.BEAT_SECONDS)
            except queue.Empty:
                if tp.world > 1:
                    self.hdr.zero_()                          # BEAT
                    tp.broadcast(self.hdr)
                continue
            vis = None
            if job.cancel:                                    # the client left while it waited
                job.end()
                continue
            if job.picture is not None:
                try:
                    vis = self._picture(job)
                except Exception as e:                        # noqa: BLE001 -- the other ranks know nothing about it
                    free_memory(e)
                    job.end(error=e)
                    continue
            mark = 0 if vis else self.turn_mark(job.ids)
            if tp.world > 1:
                self.hdr.copy_(torch.tensor([self.PICTURE if vis else self.TEXT, len(job.ids), job.max_new, mark]))
                tp.broadcast(self.hdr)
            t0 = time.time()
            try:
                with guard.region():                          # a request that fails, fails on every card
                    if tp.world > 1:
                        tp.broadcast(torch.tensor(job.ids, dtype=torch.long, device=self.dev))
                        self.sph.copy_(torch.tensor(job.sampling, dtype=torch.float64))
                        tp.broadcast(self.sph)
                        for t in (vis[0], vis[1], torch.tensor([vis[2]], dtype=torch.long, device=self.dev)) if vis else ():
                            tp.broadcast(t)
                    out, st = self._generate(job.ids, job.max_new, job.sampling, mark, vis, job.put, lambda: job.cancel)
            except Exception as e:                            # noqa: BLE001 -- this request only; every rank forgets it
                vis = None
                print(f"[tp] request failed ({type(e).__name__}: {e}); serving on", flush=True)
                import traceback
                traceback.print_exc()                         # where it failed (the request's log, not the client's)
                self._forget(e)
                job.end(error=e)
                continue
            s, dt = job.stats, time.time() - t0
            s.steps, s.proposed, s.accepted = st["steps"], st["proposed"], st["accepted"]
            s.t_draft, s.t_verify, s.t_prefill = st["t_draft"], st["t_verify"], st["t_prefill"]
            s.n_prefill = len(job.ids) - st["cached"]
            print(f"[tp] {len(job.ids)} prompt ({st['cached']} saved) + {len(out)} tokens{' (stopped)' if job.cancel else ''} "
                  f"in {dt:.1f}s: prefill {s.t_prefill:.1f}s, {len(out) / max(1e-6, dt - s.t_prefill):.1f} tok/s, saved "
                  f"states {self.dec.prefix.nbytes() / 1e9:.2f} GB"
                  + (f", accepted {s.accepted}/{s.proposed}" if self.drafter else ""), flush=True)
            job.end()

    def follow(self) -> None:
        tp = self.tp
        while True:
            tp.broadcast(self.hdr)
            kind, n, max_new, mark = self.hdr.tolist()
            if kind == self.BEAT:
                continue
            ids = vis = emb = pos = None
            try:
                with guard.region():
                    ids = tp.broadcast(torch.empty(n, dtype=torch.long, device=self.dev))
                    tp.broadcast(self.sph)
                    if kind == self.PICTURE:
                        emb = tp.broadcast(torch.empty(n, self.hidden, dtype=torch.float16, device=self.dev))
                        pos = tp.broadcast(torch.empty(3, n, dtype=torch.long, device=self.dev))
                        vis = emb, pos, int(tp.broadcast(torch.empty(1, dtype=torch.long, device=self.dev)))
                    self._generate(ids.tolist(), max_new, tuple(self.sph.tolist()), mark, vis)
            except Exception as e:                            # noqa: BLE001
                print(f"[tp] card {tp.rank}: request failed ({e!r}); serving on", flush=True)
                ids = vis = emb = pos = None
                self._forget(e)


# ---- pipeline stages over machines ----------------------------------------------------------------------------------------
class Pipeline:
    """run/tp_pipe: every rank of the last stage runs the Driver, the earlier stages only compute and pass on."""
    vision = False

    def __init__(self, pack, device, o: TPOptions, ctx: int, eos):
        from qv_band.run import tp_pipe as PP
        self.PP, self.p = PP, PP.Pipe()
        self.st, model, _ = PP.build_stage(self.p, pack, device, o.drafter, ctx, 8, o.slots, o.kv_window,
                                           verbose=self.p.tp.rank == 0)
        print(f"[tp] stage {self.p.stage} of {self.p.n}: layers {self.st.lo}..{self.st.hi - 1} on {self.p.tp.world} "
              f"card(s), {o.slots} slot(s)", flush=True)
        torch.distributed.barrier()
        self.drv = None
        if self.p.last:
            drafter = build_drafter(model, self.p.tp, device, o, split=False)    # whole on each card of the last stage
            self.drv = PP.Driver(self.st, drafter, self.p.tp if self.p.tp.world > 1 else None, eos)

    def lead(self, jobs) -> None:
        def get_job(block):
            try:
                job = jobs.get(block=block, timeout=group.BEAT_SECONDS)
            except queue.Empty:
                return None
            if job.cancel:                                    # the client left while it waited
                job.end()
                return None

            def done(out, st):
                if out is None:                               # OutOfMemoryError: the server's own rules look for it
                    job.end(error=(torch.OutOfMemoryError if st["oom"] else RuntimeError)(st["error"]))
                    return
                s = job.stats
                s.steps, s.proposed, s.accepted = st["steps"], st["proposed"], st["accepted"]
                s.t_prefill, s.n_prefill = st["t_prefill"], len(job.ids)
                job.end()
            t, k, p = job.sampling
            return {"ids": job.ids, "max_new": job.max_new, "on_tokens": job.put, "done": done, "temperature": t,
                    "top_k": k, "top_p": p, "stop": lambda: job.cancel}
        self.drv.serve(get_job)

    def follow(self) -> None:
        if self.drv is None:
            self.PP.serve(self.st)
        else:
            self.drv.serve(None)


# ---- build ------------------------------------------------------------------------------------------------------------------
def build_drafter(model, tp, device, o: TPOptions, split: bool | None = None):
    """The drafter of the TP decoders, from the drafter table. The TP decoders draft whole blocks from the target's
    layers, so the plug-in must say TP = True; --draft-split also needs its split_tp()."""
    if not o.drafter and o.draft_k is None:            # no drafting (a drafter without a folder reads the pack)
        return None
    from types import SimpleNamespace
    from qv_band.decode import drafters
    from qv_band.run.start_plan import allocated_now, note_grown
    kind = o.drafter_kind
    able = [n for n in drafters.TABLE if getattr(drafters.plugin(n), "TP", False)]
    if kind not in able:
        raise drafters.DrafterBuildError(f"--drafter {kind} does not run in the TP decoders; these do: {', '.join(able)}")
    p = drafters.plugin(kind)
    split = o.draft_split if split is None else split
    if split and not hasattr(p, "split_tp"):
        raise drafters.DrafterBuildError(f"--draft-split: the {kind} drafter cannot be split over the ranks")
    before = allocated_now()
    target = SimpleNamespace(model=model, pack=getattr(model, "_qv_pack_dir", None), tok=None, use_cuda=True,
                             device=device)
    d = drafters.build(kind, target, SimpleNamespace(draft_model=o.drafter, draft_pack="dense", max_ctx=8))
    if hasattr(p, "for_tp"):
        d = p.for_tp(d, target)
    if split:
        p.split_tp(d, tp, o.weights)
    if hasattr(d, "whole_blocks"):              # the TP graphs verify k drafts or none: a shorter block would be dropped
        d.whole_blocks = True
    name = os.path.basename(os.path.normpath(o.drafter)) if o.drafter else kind
    bind_parts(f"{name}, rank {tp.rank}", d)
    note_grown(f"{name}, rank {tp.rank}, drafter", before)
    return d


def _batch(model, tcfg, tp, device, o: TPOptions, ctx: int, eos):
    d = build_drafter(model, tp, device, o)
    if d is None:
        from qv_band.run.tp_batch import BatchDecoder, BatchService
        dec = BatchDecoder(model, tcfg, device, o.slots, ctx)
        dec.prefill_chunk = o.prefill_chunk
        dec.capture()
        return BatchService(dec, eos, tp, device)
    from qv_band.run.tp_batch_spec import SpecBatchDecoder, SpecBatchService
    drafters = [d] + [d.fork() for _ in range(o.slots - 1)]
    for x in drafters:
        x._graph = None                                       # each slot captures its own draft graph
    # One verify stays within one tensor-core pass (16 rows): 2 slots check 8 tokens each, 4 check 4, 8 check 2. The
    # drafter still drafts its whole block, and the first T - 1 tokens of it are checked.
    T = max(2, min(d.block_size, (o.draft_k or d.block_size) + 1, 16 // o.slots))
    dec = SpecBatchDecoder(model, tcfg, device, o.slots, ctx, T, d.capture_layers)
    dec.prefill_chunk = o.prefill_chunk
    dec.capture()
    return SpecBatchService(dec, drafters, eos, tp, device)


def build(pack: str, o: TPOptions, dtype: str | None = None):
    """(TPService, tokenizer) on the rank that answers. On every other rank it works for that one until the process
    ends."""

    from transformers import AutoTokenizer

    from qv_band.parallel.plan import plan_class
    wrong, world = list(o.problems), int(os.environ.get("WORLD_SIZE", "1"))
    if dtype not in (None, "fp16"):
        wrong.append(f"--dtype {dtype}: its decoders compute in fp16")
    if o.slots < 1:
        wrong.append(f"--max-live {o.slots}: at least 1")
    if o.weights is not None and len(o.weights) != world:
        wrong.append(f"--tp-weights: {len(o.weights)} shares for {world} process(es)")
    if o.ctx is not None and o.ctx <= MARGIN:
        wrong.append(f"--ctx-size {o.ctx}: more than {MARGIN}")
    if wrong:
        raise SystemExit("--tp cannot use these settings:\n  " + "\n  ".join(wrong))
    device = f"{qdev.KIND}:{int(os.environ.get('LOCAL_RANK', '0'))}"
    qdev.set_device(device)
    cfg = plan_class(pack).load_config(pack)
    ctx = o.ctx or int(getattr(cfg, "text_config", cfg).max_position_embeddings)
    tok = AutoTokenizer.from_pretrained(pack, local_files_only=True)
    known = lambda text: i if isinstance(i := tok.convert_tokens_to_ids(text), int) and i >= 0 and i != tok.unk_token_id else None
    eos = {x for x in (tok.eos_token_id, known("<|im_end|>"), known("<|endoftext|>")) if x is not None}
    if o.pp:
        mode = Pipeline(pack, device, o, ctx, eos)
        kind = f"{mode.p.n} pipeline stage(s) {mode.p.stages}, {o.slots} request(s) in flight"
    else:
        from qv_band.parallel.build import build as build_model
        from qv_band.parallel.group import init_distributed
        tp = init_distributed(device)                   # one machine or several (QV_TP_XNODE)
        model, tcfg = build_model(pack, tp, device, weights=o.weights, verbose=tp.rank == 0)
        model._qv_pack_dir = pack                       # drafters that read the pack (the MTP head)
        if o.slots > 1:
            mode, kind = _batch(model, tcfg, tp, device, o, ctx, eos), f"{o.slots} requests share every step"
        else:
            mode = OneByOne(model, tcfg, tp, device, o, ctx, eos, known("<|im_start|>"))
            kind = "one request at a time"
        if world > 1:
            torch.distributed.barrier()
    if not answers(o.pp):
        with torch.no_grad():
            mode.follow()
        os._exit(0)
    about = (f"static qvb8 KV in {world} TP process(es), {kind}, {ctx} positions each"
             + (f", {o.kv_window} of them on the cards" if o.kv_window else ""))
    print(f"[tp] {os.path.basename(os.path.normpath(pack))}: {about}; drafter "
          f"{os.path.basename(os.path.normpath(o.drafter)) if o.drafter else (o.drafter_kind if o.draft_k else 'none')}", flush=True)
    service = TPService(mode, SimpleNamespace(model_type=cfg.model_type, max_position_embeddings=ctx - MARGIN), o, ctx,
                        device, torch.float16, about)
    service.start()
    return service, tok
