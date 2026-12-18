"""Graphs with fixed edges, so tests don't depend on how nglpy builds graphs."""

import numpy as np
import numpy.typing as npt
from sklearn.neighbors import NearestNeighbors


class FixedGraph:
    """A graph whose undirected edges are given up front.

    It has the methods topopy calls on a graph; ``build`` ignores the data.
    """

    def __init__(self, edges: npt.ArrayLike) -> None:
        self._edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)

    def build(self, X: npt.ArrayLike) -> None:
        pass

    def edges(self) -> npt.NDArray[np.int64]:
        return self._edges

    def neighbors(self, idx: int) -> list[int]:
        edges = self._edges
        return sorted(
            set(edges[edges[:, 0] == idx, 1]) | set(edges[edges[:, 1] == idx, 0])
        )


def path_edges(count: int) -> list[tuple[int, int]]:
    """The edges of a path through points 0, 1, ..., count - 1."""
    return [(i, i + 1) for i in range(count - 1)]


def knn_edges(X: npt.ArrayLike, k: int) -> npt.NDArray[np.int64]:
    """The undirected edges joining each point to its k nearest neighbors."""
    _, neighbors = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    sources = np.repeat(np.arange(len(neighbors)), k)
    targets = neighbors[:, 1:].ravel()
    edges = np.column_stack(
        (np.minimum(sources, targets), np.maximum(sources, targets))
    )
    return np.unique(edges, axis=0)
