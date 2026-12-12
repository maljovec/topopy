"""Checks that MorseSmaleComplex base partitions group points by (min, max)."""

import json

import nglpy as ngl
import numpy as np
import pytest

import topopy


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_base_partitions_group_points_by_min_max(seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(500, 2))
    Y = np.sin(6 * X[:, 0]) * np.cos(5 * X[:, 1])
    msc = topopy.MorseSmaleComplex(graph=ngl.EmptyRegionGraph(max_neighbors=8))
    msc.build(X, Y)

    labels = [tuple(label) for label in json.loads(msc.to_json())["Partitions"]]
    expected = {}
    for index, label in enumerate(labels):
        expected.setdefault(label, []).append(index)

    assert len(msc.base_partitions) == len(expected)
    for key, items in msc.base_partitions.items():
        assert isinstance(items, np.ndarray)
        assert items.tolist() == expected[key]
        assert key[0] in msc.min_indices
        assert key[1] in msc.max_indices
