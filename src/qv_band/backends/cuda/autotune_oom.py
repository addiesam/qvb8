"""A Triton autotune config whose launch runs out of memory is scored as unusable, not an error of the request."""


def tolerate_autotune_launch_oom() -> None:
    """Let Triton's autotuner skip a config whose LAUNCH runs out of memory.

    Triton already skips configs that fail with OutOfResources, but a config
    whose spilled registers need more local memory than the card has left
    fails at launch with a plain RuntimeError ("Triton Error [CUDA]: out of
    memory") -- and that took the whole request down. On a 16 GB V100 with a
    27B loaded this is exactly what fla's fp16 Gated-DeltaNet kernels hit on
    their first autotune. A launch OOM is not sticky, so the config is simply
    scored as unusable, like OutOfResources.
    """
    try:
        from triton.runtime.autotuner import Autotuner
    except Exception:
        return
    if getattr(Autotuner._bench, "_qv_oom_tolerant", False):
        return
    orig = Autotuner._bench

    def _bench(self, *args, config, **meta):
        try:
            return orig(self, *args, config=config, **meta)
        except RuntimeError as e:
            if "out of memory" not in str(e):
                raise
            return [float("inf"), float("inf"), float("inf")]

    _bench._qv_oom_tolerant = True
    Autotuner._bench = _bench
