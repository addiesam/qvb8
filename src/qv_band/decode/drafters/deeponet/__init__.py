"""DeepONet block drafter: one forward drafts K tokens from the target's hidden states.

Runtime only (model.py: the operator network, general.py: the general drafter, drafter.py: the engine drafter, for an
HF target or any target whose adapter gives a draft view).
Training and export are not part of the release; use a published drafter folder.
--draft-model: a draft dir (config.json + model.safetensors [+ vocab.safetensors]), a family dir (format
deeponet-drafter/family-1: one folder for several targets, the adapter chosen by the target's hidden size, layers and
vocabulary; an unknown target is refused with the list it serves), or a training checkpoint.
"""
import os

NEEDS_CUDA = True
NEEDS_DRAFT_MODEL = True
TP = True                   # runs in the TP decoders, whole on every rank (no split_tp)


def default_k(draft_model):
    """The drafter's block K from its config.json (family and single exports); 7 when unreadable."""
    import json
    try:
        with open(os.path.join(str(draft_model), "config.json")) as f:
            c = json.load(f)
        return int(c.get("K") or c.get("general", {}).get("K") or 7)
    except Exception:                                  # noqa: BLE001
        return 7


def build(target, opts):
    from qv_band.decode.drafters import DrafterBuildError
    if not os.path.exists(opts.draft_model):
        raise DrafterBuildError(f"--drafter deeponet: no draft dir at {opts.draft_model!r}")
    from .drafter import build_deeponet_drafter
    return build_deeponet_drafter(target.model, opts.draft_model, device=target.device)
