"""ModelAdapter protocol + registry: the single seam between the engine (mechanism) and a model (policy).

Invariants the engine relies on (see tech_doc/engine_design.md):
  I1 certificate   |w - restore(w_hat)| <= tau on the executed path; restore dtype is part of the pack type
  I2 losslessness  speculative output == plain greedy, except at near-ties within bf16 kernel noise
  I3 cache         after commit(n) the cache equals a sequential feed of the committed prefix
  I4 untrusted     correctness never depends on the drafter (it only costs speed)
  I5 progress      every verify step commits >= 1 token

Discovery: in-tree adapters register on import of qv_band.models.<name>.adapter; out-of-tree packages
declare an entry point in group "qv_band.models" pointing at a ModelAdapter instance or class.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


# -- runtime protocols ---------------------------------------------------------------------------------
@runtime_checkable
class Target(Protocol):
    """The verified model. Owns its cache; `commit` must satisfy I3."""

    def prefill(self, ids) -> tuple[Any, Any]: ...            # -> (logits, taps)
    def verify(self, tokens) -> tuple[Any, Any]: ...          # one forward over k+1 tokens
    def commit(self, n: int) -> None: ...                     # keep n of the verified tokens


@runtime_checkable
class Drafter(Protocol):
    """Untrusted proposer (I4): any output, however wrong, must leave the result unchanged."""

    def observe_features(self, first_pos: int, feats) -> None: ...
    def propose(self, last_token: int, k: int, temperature: float = 0.0,
                top_k: int = 0, top_p: float = 1.0): ...
    def feedback(self, n_accepted: int, n_proposed: int) -> None: ...


@runtime_checkable
class BatchTarget(Protocol):
    """A model that runs its OWN forward (no HF module stack), batched over requests of different lengths.
    Returned by ModelAdapter.build_target(); served by engine/target_engine.TargetBatchEngine (continuous
    batching + prompt-prefix reuse) behind the same server, router and limits as every other model.

    state       one request's cache (whatever the model needs: K/V, recurrent / convolution states, position)
    forward     rows = [(state, token ids)] -> logits [len(rows), vocab] of each row's LAST token; every state
                advances by its row. Prompt chunks and one-token decodes come in the same call.
    stop_ids    token ids that end a reply
    export_state / import_state   (for --prefix-store shared: the machine's pool and machine-to-machine transfer)
                state -> a tree of dict / list / tuple / tensors / kv.codec.BandedKV / plain numbers, and back onto
                a device. The pool walks that tree (decode/shared_prefix.py); sealed BandedKV segments are kept
                once across checkpoints of the same prompt.
    """

    stop_ids: set

    def new_state(self) -> Any: ...
    def clone_state(self, state) -> Any: ...
    def state_nbytes(self, state) -> int: ...
    def forward(self, rows: list) -> Any: ...
    def export_state(self, state) -> Any: ...
    def import_state(self, tree, device) -> Any: ...


# -- adapter -------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ServeDefaults:
    """Launch defaults a model wants; every one is overridable by an explicit flag."""
    kv_cache: str = "qvb8"
    prefill_chunk: int = 8192
    drafter: str = "dflash"
    draft_k: int = 8
    attn_impl: str | None = None          # None = engine default (flash-attn if available)
    extra: dict = field(default_factory=dict)


class ModelAdapter:
    """Facts about one model family: which framework mechanisms it uses and its defaults. No kernels, no decode
    loop, no cache code -- those live in the framework (layers/, kv/, decode/) and are named by kind.

    The loader, the decode entry points and the server call only these members; they never test for a model.
    Subclass, set `name`, override what differs, and `register()` an instance.
    """

    name: str = ""
    skeleton_attn_impl: str | None = None     # attention impl the shipped class must be BUILT with (None = engine's)
    dense_fp32_modules: tuple = ()            # class names whose packed weight is decoded once to a dense parameter
    vision_adapter: str | None = None         # "module:Class" of the image-input adapter (None = the generic one)

    def matches(self, config) -> bool:
        raise NotImplementedError

    def serve_defaults(self) -> ServeDefaults:
        return ServeDefaults()

    def text_config(self, config):
        """The decoder's config inside the checkpoint's top-level config."""
        return getattr(config, "text_config", config)

    def build_skeleton(self, model_dir: str, config, attn_impl: str):
        """(model, text_config) built under init_empty_weights, or None = AutoModelForCausalLM.from_config."""
        return None

    def execution_layer_types(self, raw_config: dict) -> list | None:
        """Layer type per cache layer when the model runs some layers more than once (one cache layer per
        execution), from the raw config.json; None = one per physical layer (config layer_types)."""
        return None

    def install(self, model, *, model_dir: str, config, tok) -> None:
        """Called once after the weights are in place: choose the layer / cache kinds for this model."""

    def layer_ops(self, model) -> list:
        """The ops of the loaded model that read no packed weight and that a kernel computes (layers/bind.ModuleOp).
        The loader plans and binds them once, after install()."""
        return []

    def generate_fn(self):
        """The decode loop for one request, or None = the engine's own."""
        return None

    def build_target(self, model_dir: str, *, device: str = "cuda", dtype: str | None = None, kv_cache: str = "bf16",
                     kv_tau: float = 0.1):
        """(BatchTarget, tokenizer) for a model that runs its own forward -- the loader then builds NO HF skeleton
        and the server batches it with engine/target_engine. None (default) = the HF-skeleton path."""
        return None

    def vision_classes(self, config):
        """(vision tower class, the class that owns its rope index) of a model that takes pictures."""
        raise RuntimeError(f"{self.name}: this model takes no pictures (its adapter has no vision_classes)")

    def tp_plan(self):
        """The model's parallel/plan.TPPlan class (how its tensors are cut), or None = no tensor parallel through
        parallel/build (a model with its own BatchTarget splits itself: engine/proc_tp)."""
        return None

    def tp_longctx(self, model, device):
        """The run/tp_longctx.FamilyAdapter of this family (layer-major TP prefill with KV in host RAM), or None =
        the generic chunk-by-chunk prefill."""
        return None

    def build_drafter(self, model, draft_dir: str, *, device: str = "cuda", pack_dir: str | None = None):
        from qv_band.decode.dflash_draft import build_dflash_drafter   # picks the drafter kind from its config
        return build_dflash_drafter(model, draft_dir, device=device, pack_dir=pack_dir)

    def default_draft_dir(self, pack_dir: str) -> str | None:
        return None

    def default_draft_pack(self, pack_dir: str) -> str | None:
        return None


# -- unrolled loops ------------------------------------------------------------------------------------
def physical_layer_count(model) -> int:
    """Decoder layers of the checkpoint. A model adapter that unrolls a loop (several execution slots per layer)
    keeps it in config._qv_physical_layers; num_hidden_layers is then the slot count."""
    cfg = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    return int(getattr(cfg, "_qv_physical_layers", None) or cfg.num_hidden_layers)


def slots_of_layers(model, layers) -> list:
    """The execution slot of each checkpoint layer index: its FIRST visit (the one that equals the plain model's layer
    when the loop starts with a plain pass), or the index itself for a model without a loop. For drafters trained on
    the plain model's hidden states (capture layers in checkpoint numbering)."""
    plan = getattr(model, "_qv_execution_plan", None)
    return [plan.index(i) for i in layers] if plan else list(layers)


# -- registry ------------------------------------------------------------------------------------------
_REGISTRY: list[ModelAdapter] = []
_ENTRY_POINTS_LOADED = False


def register(adapter: ModelAdapter) -> ModelAdapter:
    if any(a.name == adapter.name for a in _REGISTRY):
        raise ValueError(f"adapter {adapter.name!r} already registered")
    _REGISTRY.append(adapter)
    return adapter


def registered() -> list[str]:
    _discover()
    return [a.name for a in _REGISTRY]


def _discover() -> None:
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    import importlib
    import os as _os
    # One model type = one folder: every qv_band/models/<name>/adapter.py present is loaded (a deployment that
    # leaves a folder out simply does not have that model). Order does not matter: two adapters that both match one
    # config stop find_adapter.
    _root = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "models")
    _found = sorted(d for d in (_os.listdir(_root) if _os.path.isdir(_root) else ())
                    if _os.path.isfile(_os.path.join(_root, d, "adapter.py")))
    for name in _found:
        try:
            importlib.import_module(f"qv_band.models.{name}.adapter")
        except ModuleNotFoundError:        # a release without that model part
            pass
    from importlib.metadata import entry_points
    for ep in entry_points(group="qv_band.models"):
        obj = ep.load()
        a = obj() if isinstance(obj, type) else obj
        if all(r.name != a.name for r in _REGISTRY):
            register(a)


def find_adapter(config) -> ModelAdapter | None:
    """The first registered adapter whose matches(config) is true; None = generic engine path.
    `config` is the checkpoint's top-level config (the loader) -- adapters match on that."""
    _discover()
    hits = [a for a in _REGISTRY if a.matches(config)]
    if len(hits) > 1:
        raise RuntimeError(f"ambiguous adapters for this config: {[a.name for a in hits]}")
    return hits[0] if hits else None
