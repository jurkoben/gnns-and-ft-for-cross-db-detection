"""KNN graph construction over utterance-level speech embeddings.

Port of the prior AEEE notebook's ``calculate_edge_indicies``
(``addendum/jpy_ntb/basic_experimetn.ipynb``, CELL 24) so the graph structure
stays comparable with the earlier runs. Each utterance is one node; for more
than 15 nodes every node links to its ``k`` most similar neighbours (row-wise
top-k over the similarity matrix), otherwise edges are kept where the pairwise
similarity exceeds ``threshold``. Edges are made symmetric, optional self-loops
are added, and duplicates are coalesced.
"""

from __future__ import annotations

import numpy as np
import torch
import torch_geometric.utils
from sklearn.metrics.pairwise import (
    cosine_similarity,
    euclidean_distances,
    manhattan_distances,
)


def similarity_matrix(embeddings: np.ndarray, similarity: str) -> np.ndarray:
    """Pairwise similarity (or distance) matrix for a set of embeddings."""
    if similarity == "cosine":
        return cosine_similarity(embeddings)
    if similarity == "euclidean":
        return euclidean_distances(embeddings)
    if similarity == "manhattan":
        return manhattan_distances(embeddings)
    raise ValueError(f"unsupported similarity: {similarity!r}")


def knn_edge_index(
    embeddings: np.ndarray,
    k: int = 5,
    similarity: str = "cosine",
    threshold: float = 0.5,
    add_self_loops: bool = True,
    symmetric: bool = True,
) -> torch.Tensor:
    """Build a ``(2, E)`` PyG ``edge_index`` tensor from node embeddings.

    Mirrors the prior notebook: row-wise top-``k`` neighbours (with self
    excluded) when there are more than 15 nodes, pairwise thresholding
    otherwise. Result is symmetric, optionally self-looped, and coalesced.
    """
    sim = similarity_matrix(embeddings, similarity)
    n = sim.shape[0]
    edges: list[list[int]] = []

    if n <= 15:
        for i in range(n):
            for j in range(n):
                if i != j and sim[i, j] > threshold:
                    edges.append([i, j])
                    if symmetric:
                        edges.append([j, i])
    else:
        for i in range(n):
            # Top (k+1) by similarity, drop the node itself, keep k neighbours.
            top = np.argpartition(sim[i], -(k + 1))[-(k + 1):]
            top = top[top != i][:k]
            for j in top:
                edges.append([i, j])
                if symmetric:
                    edges.append([j, i])

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    if add_self_loops:
        self_loops = torch.arange(n, dtype=torch.long).repeat(2, 1)
        edge_index = torch.cat([edge_index, self_loops], dim=1)

    return torch_geometric.utils.coalesce(edge_index)
