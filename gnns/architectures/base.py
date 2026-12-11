"""Shared building blocks for the GNN architectures.

Every architecture is a stack of ``depth`` graph-convolution layers. Each
layer is followed by BatchNorm + ReLU + Dropout except the final one, which
applies only Dropout before producing the 2-class logits. This keeps all
architectures on a level playing field and matches the layer pattern of the
prior notebook (BN after convs, none on the final layer).
"""

from __future__ import annotations

import torch
import torch.nn as nn


def default_hidden_chain(depth: int) -> list[int]:
    """Intermediate hidden dims for a stack of ``depth`` conv layers.

    Mirrors the prior notebook: 2 layers -> [256]; 3 layers -> [256, 64];
    4+ layers -> [512, 256, 128, 64] truncated to ``depth - 1`` entries. The
    final layer always outputs the 2 class logits (added by the caller).
    """
    if depth < 2:
        raise ValueError(f"depth must be >= 2, got {depth}")
    if depth == 2:
        return [256]
    if depth == 3:
        return [256, 64]
    return [512, 256, 128, 64][: depth - 1]


class ConvStack(nn.Module):
    """A stack of graph conv layers with per-layer norm/activation/dropout.

    ``conv_factory`` is a zero-arg-per-call ``fn(in_dim, out_dim) -> nn.Module``
    that returns a conv layer callable as ``conv(x, edge_index)``.
    """

    def __init__(self, conv_factory, input_dim: int, depth: int, dropout: float = 0.5, hidden: list[int] | None = None):
        super().__init__()
        if hidden is None:
            hidden = default_hidden_chain(depth)
        dims = [input_dim] + hidden + [2]
        self.convs = nn.ModuleList(conv_factory(dims[i], dims[i + 1]) for i in range(depth))
        self.bns = nn.ModuleList(
            nn.BatchNorm1d(dims[i + 1]) for i in range(depth - 1)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = torch.relu(self.bns[i](x))
                x = self.dropout(x)
            else:
                x = self.dropout(x)
        return x
