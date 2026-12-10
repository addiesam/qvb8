"""Drafters for speculative decoding: one interface, one table, one folder per drafter.

A drafter proposes the next tokens; the target verifies every one, so a drafter changes speed, never the output.

THE DRAFTER OBJECT (what the decode loops call):
    reset(tokens)                    the committed tokens of a new request
    append(tok)                      one more committed token
    propose(last_token, k, temperature=0.0, top_k=0, top_p=1.0) -> (ids, probs): probs None for point-mass drafts
    fork()                           a fresh copy for one more request (the batching scheduler; n-gram_with_<name>)
    capture_layers, observe_features(first_pos, feats)   only for drafters that read the target's hidden states
    export_state() / import_state(st)                     only for drafters whose state is saved with a prefix
    whole_blocks = bool              optional: a caller that verifies only whole blocks (the TP graphs) sets it True;
                                     propose() then returns k drafts or none, never a shorter block

THE PLUG-IN (one module per drafter, listed in TABLE):
    NEEDS_CUDA = bool                the drafter has no CPU / XPU path
    NEEDS_DRAFT_MODEL = bool         --draft-model must name its checkpoint
    def build(target, opts) -> drafter
        target: model, pack, tok, use_cuda, device           (the loaded target)
        opts:   draft_model, draft_pack, max_ctx             (the launcher's options)
    optional: def default_k(draft_model) -> int|None  drafts per step when --draft is not given (else 8)
    optional: def build_with_ngram(target, opts)            its own "n-gram_with_<name>" (else the generic one below)
    optional: TP = True, def split_tp(drafter, tp, weights) it runs in the TP decoders (engine/tp_service.py)
    optional: def for_tp(drafter, target)  the object the TP decoders drive, when the drafter's own interface is not
                                     their block protocol (capture_layers, observe_features, pos, _ctx_end, block_size)

"n-gram_with_<name>" works for every drafter: n-gram drafts first (copied spans cost nothing), the drafter fills the
rest of the block. A new drafter = one module + one line in TABLE; no decode loop or server changes.
"""
from __future__ import annotations

import importlib
import os
from types import SimpleNamespace

TABLE = {
    "n-gram": "qv_band.decode.drafters.ngram",
    "dflash": "qv_band.decode.drafters.dflash",
    "mtp": "qv_band.decode.drafters.mtp",
    "dspark": "qv_band.decode.drafters.dspark",
    "deeponet": "qv_band.decode.drafters.deeponet",
}
WITH_NGRAM = "n-gram_with_"


class DrafterBuildError(RuntimeError):
    """A drafter failed to build. There is no fallback to another drafter."""


def names(extra=()) -> tuple:
    """Every name --drafter accepts (extra: plug-ins the caller adds, e.g. tools that are not part of the engine)."""
    return tuple(TABLE) + tuple(extra) + tuple(WITH_NGRAM + n for n in TABLE if n != "n-gram")


def plugin(name: str, extra: dict | None = None):
    table = {**TABLE, **(extra or {})}
    if name not in table:
        raise DrafterBuildError(f"unknown drafter {name!r}; known: {', '.join(names(extra or {}))}")
    return importlib.import_module(table[name])


def default_k(name: str, draft_model, extra: dict | None = None) -> int | None:
    """Drafts per step of `name` (or "n-gram_with_<name>") when --draft is not given: the plug-in's default_k, else None."""
    base = name[len(WITH_NGRAM):] if name.startswith(WITH_NGRAM) else name
    if not base:
        return None
    try:
        f = getattr(plugin(base, extra), "default_k", None)
    except (DrafterBuildError, ImportError):
        return None
    return f(draft_model) if f else None


def build(name: str, target, opts, extra: dict | None = None):
    """The drafter `name` (or "n-gram_with_<name>") for `target`. Raises DrafterBuildError with the reason."""
    combined = name.startswith(WITH_NGRAM)
    base = name[len(WITH_NGRAM):] if combined else name
    p = plugin(base, extra)
    if getattr(p, "NEEDS_CUDA", False) and not target.use_cuda:
        raise DrafterBuildError(f"the {base} drafter needs a CUDA card")
    if getattr(p, "NEEDS_DRAFT_MODEL", False):
        d = getattr(opts, "draft_model", None)
        if d in (None, "", "auto"):
            raise DrafterBuildError(f"--drafter {name} needs --draft-model DIR (its checkpoint)")
        opts = SimpleNamespace(**{**vars(opts), "draft_model": os.path.abspath(os.path.expanduser(str(d)))})
    try:
        if not combined:
            return p.build(target, opts)
        if hasattr(p, "build_with_ngram"):
            return p.build_with_ngram(target, opts)
        from qv_band.decode.dflash_draft import NGramWithDFlashDrafter     # generic: n-gram first, then the drafter
        from qv_band.decode.ngram_draft import make_ngram_drafter
        inner = p.build(target, opts)
        if not callable(getattr(inner, "fork", None)):
            raise DrafterBuildError(f"{name}: the {base} drafter has no fork(), which the n-gram combination needs "
                                    f"(one copy per request); use --drafter {base}")
        mm = getattr(opts, "min_match", None)
        d = NGramWithDFlashDrafter(make_ngram_drafter(opts.max_ctx, mm), inner)
        print(f"{name}: n-gram window {opts.max_ctx}" + (f", min-match {mm}" if mm else "")
              + f" + {base} tail", flush=True)
        return d
    except DrafterBuildError:
        raise
    except Exception as exc:
        raise DrafterBuildError(f"{name} drafter failed to build: {exc!r}") from exc
