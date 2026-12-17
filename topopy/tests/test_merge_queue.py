"""Checks that every candidate merge is kept when persistence simplification
orders the merges, including merges that share a persistence and saddle."""

import heapq

import numpy as np
import pytest

import topopy

from .graphs import FixedGraph, knn_edges


def test_pairs_sharing_a_saddle_are_both_merged():
    """Point 1 is the saddle between maximum 0 and both 4 and 5, at the same
    persistence, so the pairs (0, 4) and (0, 5) used to collide."""
    X = np.array([[0, 0], [1, 0], [2, 1], [2, -1], [3, 1], [3, -1]], dtype=float)
    Y = np.array([5, 1, 2, 2, 10, 11], dtype=float)
    graph = FixedGraph([(0, 1), (1, 2), (1, 3), (2, 4), (3, 5)])

    mc = topopy.MorseComplex(graph=graph)
    mc.build(X, Y)

    assert mc.get_merge_sequence() == {0: (4, 4, 1), 4: (9, 5, 1), 5: (10, 5, 5)}
    assert list(mc.get_partitions(100)) == [5]


def reference_hierarchy(Y, partitions, edges):
    """The "difference" merge hierarchy, built the way the C++ builds it but
    with a queue that cannot drop candidates.

    Returns a dict mapping each dying maximum to (persistence, parent, saddle).
    """
    # The C++ computes in single precision
    y = np.asarray(Y, dtype=np.float32)
    flow = np.empty(len(y), dtype=np.int64)
    for maximum, items in partitions.items():
        flow[items] = maximum

    # The lowest saddle between each pair of neighboring maxima
    candidates = {}
    for i, j in edges:
        for a, b in ((i, j), (j, i)):
            e1, e2 = flow[a], flow[b]
            if e1 == e2:
                continue
            if y[e1] > y[e2] or (y[e1] == y[e2] and e1 > e2):
                e1, e2 = e2, e1
            saddle = a if y[a] < y[b] else b
            persistence = y[e1] - y[saddle]
            best = candidates.get((e1, e2))
            if (
                best is None
                or persistence < best[0]
                or (persistence == best[0] and best[1] < saddle)
            ):
                candidates[(e1, e2)] = (persistence, saddle)

    queue = [(p, s, pair) for pair, (p, s) in candidates.items()]
    heapq.heapify(queue)
    merged_into = {m: m for m in partitions}

    def root(i):
        while merged_into[i] != i:
            i = merged_into[i]
        return i

    hierarchy = {}
    while queue:
        persistence, saddle, old = heapq.heappop(queue)
        low, high = root(old[0]), root(old[1])
        if y[low] > y[high]:
            low, high = high, low
        if low == high:
            continue
        diff = y[low] - y[old[0]]
        if diff > 0 or (diff == 0 and low > old[0]):
            heapq.heappush(queue, (np.float32(persistence + diff), saddle, (low, high)))
        else:
            merged_into[low] = high
            hierarchy[low] = (float(persistence), high, saddle)
    return hierarchy


# Seeds where the old queue dropped a pair that changed the hierarchy
@pytest.mark.parametrize("seed", [0, 4, 5, 7, 9])
def test_hierarchy_matches_reference_on_noisy_data(seed):
    """Noisy data has many maxima close together, where pairs often share a
    saddle and persistence."""
    rng = np.random.default_rng(seed)
    X = rng.random((1000, 2))
    Y = np.sin(6 * X[:, 0]) * np.cos(6 * X[:, 1]) + 0.2 * rng.random(len(X))
    edges = knn_edges(X, 6)

    mc = topopy.MorseComplex(graph=FixedGraph(edges))
    mc.build(X, Y)

    expected = reference_hierarchy(Y, mc.base_partitions, edges)
    merges = {
        dying: merge
        for dying, merge in mc.get_merge_sequence().items()
        if merge[1] != dying
    }
    assert merges.keys() == expected.keys()
    for dying, (persistence, parent, saddle) in merges.items():
        assert (parent, saddle) == expected[dying][1:]
        # to_json() writes persistence with 6 significant digits
        assert persistence == pytest.approx(expected[dying][0], rel=1e-5)
