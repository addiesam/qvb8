"""DSpark drafter: only the model's own bundled head (Inkling-2-Mini), which the target runs itself."""


def build(target, opts):
    from qv_band.decode.drafters import DrafterBuildError
    raise DrafterBuildError("--drafter dspark: this model has no drafter of its own "
                            "(use --drafter dflash or deeponet with a drafter folder)")
