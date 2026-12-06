"""Where a pack file sits in its pack: a pack may keep its tensor files in sub-folders (a Hugging Face repo takes at most
10,000 files per folder), so the pack is the nearest folder up that holds manifest.json, and a file's name in the
manifest ("pack") and in escape_tables.json is its path relative to that folder."""
from __future__ import annotations

import os


def pack_root(path: str, depth: int = 3) -> tuple[str, str]:
    """(pack folder, the file's path in it) of pack file `path`; a file beside no manifest: (its folder, its name)."""
    d = os.path.abspath(os.path.dirname(path))
    for _ in range(depth + 1):
        if os.path.isfile(os.path.join(d, "manifest.json")):
            return d, os.path.relpath(os.path.abspath(path), d)
        up = os.path.dirname(d)
        if up == d:
            break
        d = up
    return os.path.abspath(os.path.dirname(path)), os.path.basename(path)
