"""Plain-torch implementations: correct on every device, weights kept packed. Every faster backend falls back here."""
from qv_band.backends.generic import qvb8  # noqa: F401
