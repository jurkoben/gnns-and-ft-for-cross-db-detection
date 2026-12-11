"""GCN architecture: ``depth`` x GCNConv with BatchNorm.

One script per unique architecture (README Task 3); the layer count is a
``depth`` parameter, not a separate architecture.
"""

from __future__ import annotations

from torch_geometric.nn import GCNConv

from .base import ConvStack

NAME = "GCN"


def _conv(in_dim: int, out_dim: int):
    return GCNConv(in_dim, out_dim)


def build_model(input_dim: int, depth: int = 3, dropout: float = 0.5, hidden: list[int] | None = None):
    return ConvStack(_conv, input_dim, depth, dropout=dropout, hidden=hidden)
