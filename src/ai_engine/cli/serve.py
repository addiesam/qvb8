"""The one way to start a server:

    python -m ai_engine.cli.serve KIND [that server's options]        (KIND --help lists them)
    torchrun --nproc-per-node 2 -m ai_engine.cli.serve llm PACK --tp ...

The launcher (.sh) gives the kind, the pack and the layout over cards and machines. Only the chosen server is imported,
so each one can have its own Python environment."""
from __future__ import annotations

import importlib
import sys

KINDS = {
    "llm": ("ai_engine.cli.llm", "a language model: one card, several (--pipeline), or several processes (torchrun, --tp)"),
    "llm-stage": ("ai_engine.cli.stage_worker", "layers of a language model for a main server on another machine"),
    "router": ("ai_engine.servers.router", "one address for several servers"),
}


def _model_kinds() -> dict:
    """kind -> (task module, help) of every model package with a task.py declaring SERVE_KIND / SERVE_HELP (read from the
    source: listing the kinds imports no model)."""
    import ast
    import os
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipelines", "models")
    out = {}
    for d in sorted(os.listdir(root)) if os.path.isdir(root) else ():
        f = os.path.join(root, d, "task.py")
        if not os.path.isfile(f):
            continue
        for n in ast.parse(open(f).read()).body:
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Tuple) and \
                    [t.id for t in n.targets[0].elts] == ["SERVE_KIND", "SERVE_HELP"]:
                kind, text = (c.value for c in n.value.elts)
                out[kind] = (f"ai_engine.pipelines.models.{d}.task", text)
    return out


KINDS.update(_model_kinds())             # the model kinds, from their own task.py (complete at import)


def main() -> None:
    kind = sys.argv[1] if len(sys.argv) > 1 else ""
    if kind not in KINDS:
        rows = "\n".join(f"  {k:12s} {text}" for k, (_, text) in KINDS.items())
        unknown = f"unknown kind {kind!r}\n" if kind and not kind.startswith("-") else ""
        print(f"{unknown}usage: python -m ai_engine.cli.serve KIND [options]\n\nKIND:\n{rows}",
              file=sys.stderr if unknown else sys.stdout)
        raise SystemExit(0 if kind in ("-h", "--help") else 2)
    del sys.argv[1]                        # before the import: some servers read their options while they are imported
    mod = importlib.import_module(KINDS[kind][0])
    mod.main()


if __name__ == "__main__":
    main()
