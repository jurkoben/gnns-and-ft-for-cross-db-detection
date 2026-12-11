"""GraphSAGE architecture: ``depth`` x SAGEConv with BatchNorm."""

from __future__ import annotations

from torch_geometric.nn import SAGEConv

from .base import ConvStack

NAME = "SAGE"


def _conv(in_dim: int, out_dim: int):
    return SAGEConv(in_dim, out_dim)


def build_model(input_dim: int, depth: int = 3, dropout: float = 0.5, hidden: list[int] | None = None):
    return ConvStack(_conv, input_dim, depth, dropout=dropout, hidden=hidden)
