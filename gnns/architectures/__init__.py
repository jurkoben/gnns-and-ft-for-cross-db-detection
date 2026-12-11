"""Registry of GNN architectures.

Each architecture lives in its own module (one script per unique
architecture; the number of layers is a ``depth`` parameter, not a separate
architecture). To add a new one: create ``<name>.py`` exposing ``NAME`` and
``build_model(input_dim, depth, dropout, hidden)`` returning an ``nn.Module``
with ``forward(x, edge_index)``, then add it to ``_MODULES`` below.
"""

from __future__ import annotations

from . import gcn, gat, sage, mlp, gatedres

_MODULES = (gcn, gat, sage, mlp, gatedres)
ARCHITECTURES = {m.NAME.lower(): m for m in _MODULES}


def build(arch: str, input_dim: int, depth: int = 3, dropout: float = 0.5, hidden: list[int] | None = None):
    """Instantiate an architecture by (case-insensitive) name."""
    key = arch.lower()
    if key not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {arch!r}; choices: {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[key].build_model(input_dim, depth=depth, dropout=dropout, hidden=hidden)


def arch_name(arch: str) -> str:
    """Canonical display name for logging, e.g. ``GCN``."""
    key = arch.lower()
    if key not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {arch!r}; choices: {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[key].NAME


def all_archs() -> list[str]:
    """All registered architecture names (canonical display form)."""
    return [m.NAME for m in _MODULES]
