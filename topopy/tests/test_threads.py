"""
This module checks that topopy objects built concurrently from Python threads,
which run their C++ code without the GIL, match objects built one at a time
"""

from concurrent.futures import ThreadPoolExecutor

import nglpy as ngl
import numpy as np
import pytest

import topopy

COUNT = 8


def make_data(seed):
    rng = np.random.default_rng(seed)
    X = rng.random((500, 2))
    Y = np.sin(6 * X[:, 0]) * np.cos(6 * X[:, 1]) + 0.1 * rng.random(500)
    return X, Y


def build_morse_complex(seed):
    X, Y = make_data(seed)
    graph = ngl.EmptyRegionGraph(max_neighbors=10)
    mc = topopy.MorseComplex(graph=graph)
    mc.build(X, Y)
    return mc.to_json()


def build_morse_smale_complex(seed):
    X, Y = make_data(seed)
    graph = ngl.EmptyRegionGraph(max_neighbors=10)
    msc = topopy.MorseSmaleComplex(graph=graph)
    msc.build(X, Y)
    return msc.to_json()


def build_merge_tree(seed):
    X, Y = make_data(seed)
    graph = ngl.EmptyRegionGraph(max_neighbors=10)
    mt = topopy.MergeTree(graph=graph)
    mt.build(X, Y)
    return mt.nodes, mt.edges, mt.augmentedEdges, mt.root


@pytest.mark.parametrize(
    "build", [build_morse_complex, build_morse_smale_complex, build_merge_tree]
)
def test_concurrent_builds_match_serial_builds(build):
    seeds = list(range(COUNT))
    serial = [build(seed) for seed in seeds]
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent = list(pool.map(build, seeds))
    assert concurrent == serial
