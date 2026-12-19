"""Checks the merge hierarchy against the merge queue it used to be built with,
including merges that share a persistence and saddle."""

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
    """The "difference" merge hierarchy, built the way the C++ used to build it
    but with a queue that cannot drop candidates.

    Returns a dict mapping each dying maximum to (persistence, parent, saddle).
    """
    y = np.asarray(Y, dtype=float)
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
            heapq.heappush(queue, (y[low] - y[saddle], saddle, (low, high)))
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
        assert persistence == expected[dying][0]


def test_maxima_meeting_at_one_saddle_merge_in_persistence_order():
    """Maxima 1, 2 and 3 all meet at point 0, which flows to 3. In persistence
    order 3 merges first, into the smaller-indexed region next to the saddle,
    1, rather than into 2, the highest; then 1 merges into 2."""
    X = np.array([[0, 0], [0, 10], [10, 0], [0.1, 0]])
    Y = np.array([0.0, 2.0, 3.0, 1.0])
    graph = FixedGraph([(0, 1), (0, 2), (0, 3)])

    mc = topopy.MorseComplex(graph=graph)
    mc.build(X, Y)

    assert mc.get_merge_sequence() == {3: (1, 1, 0), 1: (2, 2, 0), 2: (3, 2, 2)}


def elder_rule_pairs(Y, edges):
    """Each dying maximum's (persistence, saddle), from a sweep down through
    the points in (value, index) order where the lower maximum dies wherever
    two components meet."""
    neighbors = [[] for _ in Y]
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    component = list(range(len(Y)))

    def root(i):
        while component[i] != i:
            i = component[i]
        return i

    swept = set()
    pairs = {}
    for point in sorted(range(len(Y)), key=lambda i: (Y[i], i), reverse=True):
        swept.add(point)
        roots = {root(j) for j in neighbors[point] if j in swept}
        if roots:
            oldest = max(roots, key=lambda i: (Y[i], i))
            for dying in roots - {oldest}:
                pairs[dying] = (Y[dying] - Y[point], point)
                component[dying] = oldest
            component[point] = oldest
    return pairs


@pytest.mark.parametrize("seed", range(5))
def test_tied_values_follow_value_then_index(seed):
    """With many tied values, ties are broken by index everywhere, and each
    maximum dies where the elder rule says it does"""
    rng = np.random.default_rng(seed)
    X = rng.random((500, 2))
    Y = rng.integers(0, 4, len(X)).astype(float)
    edges = knn_edges(X, 4)

    mc = topopy.MorseComplex(graph=FixedGraph(edges))
    mc.build(X, Y)

    merges = {
        dying: (persistence, saddle)
        for dying, (persistence, parent, saddle) in mc.get_merge_sequence().items()
        if parent != dying
    }
    assert merges == elder_rule_pairs(Y, edges)
