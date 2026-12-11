"""GAT (GATv2) architecture: ``depth`` x GATv2Conv with BatchNorm.

Single-head (heads=1) so the output channel count equals the requested dim,
matching the ConvStack dim bookkeeping.
"""

from __future__ import annotations

from torch_geometric.nn import GATv2Conv

from .base import ConvStack

NAME = "GATv2"


def _conv(in_dim: int, out_dim: int):
    return GATv2Conv(in_dim, out_dim, heads=1, concat=True)


def build_model(input_dim: int, depth: int = 3, dropout: float = 0.5, hidden: list[int] | None = None):
    return ConvStack(_conv, input_dim, depth, dropout=dropout, hidden=hidden)
