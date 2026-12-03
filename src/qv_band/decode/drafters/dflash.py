"""DFlash / DFlash2 drafter: a small block model on the target's hidden states (official checkpoints)."""
import os

NEEDS_CUDA = True
NEEDS_DRAFT_MODEL = True
TP = True                   # runs in the TP decoders (block drafts from the target's layers)


def default_k(draft_model):
    """The whole block: block_size - 1 from config.json (Qwen DFlash2 8 -> 7, 16-blocks -> 15); 7 when unreadable."""
    import json
    try:
        with open(os.path.join(str(draft_model), "config.json")) as f:
            blk = int(json.load(f).get("dflash_config", {}).get("block_size") or 0)
    except Exception:                                  # noqa: BLE001
        blk = 0
    return blk - 1 if blk > 1 else 7


def build(target, opts):
    from qv_band.decode.dflash_draft import build_dflash_drafter, find_dflash_pack_for, suggest_dflash_draft
    from qv_band.decode.drafters import DrafterBuildError
    d = opts.draft_model
    if not os.path.isdir(d):
        alt = suggest_dflash_draft(d)              # the usual cause: "...-DFlash" for the published "...-DFlash2"
        raise DrafterBuildError(f"--draft-model {d!r} is not a directory"
                                + (f"; did you mean {alt!r}?" if alt else ""))
    # The packed drafter runs its GEMMs at 8-16 rows, where the packed path is slower than dense: opt-in (--draft-pack).
    pack = find_dflash_pack_for(d) if opts.draft_pack in ("pack", "auto") else None
    return build_dflash_drafter(target.model, d, device=target.device or "cpu", pack_dir=pack)


def split_tp(drafter, tp, weights):
    """--draft-split: the drafter's linears cut over the TP ranks like the target's."""
    from qv_band.run.tp_dflash import split_drafter
    split_drafter(drafter, tp, weights)
