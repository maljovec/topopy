"""
This module will test the basic functionalities of
topopy.MorseComplex
"""

import json
from pathlib import Path

import nglpy as ngl
import numpy as np
import pytest

import topopy

from .graphs import FixedGraph, path_edges
from .test_functions import generate_test_grid_2d, gerber

GOLD = json.loads((Path(__file__).parent / "mc_gold.json").read_text())


@pytest.fixture
def X():
    return generate_test_grid_2d(40)


@pytest.fixture
def Y(X):
    return gerber(X)


@pytest.fixture
def graph():
    return ngl.EmptyRegionGraph(max_neighbors=10)


@pytest.fixture
def mc(X, Y, graph):
    mc = topopy.MorseComplex(debug=False, graph=graph)
    mc.build(X, Y)
    return mc


def test_debug(X, Y, graph, capsys):
    mc = topopy.MorseComplex(debug=True, graph=graph)
    mc.build(X, Y)

    output = capsys.readouterr().out
    assert "Graph Preparation:" in output
    assert "Decomposition:" in output


def test_default(mc):
    # The 2D Gerber test function has 4 stable manifolds at the base level
    assert len(mc.base_partitions) == 4


@pytest.mark.parametrize(
    ("idx", "expected"), [(429, "maximum"), (22, "regular")], ids=["max", "regular"]
)
def test_get_classification(mc, idx, expected):
    assert mc.get_classification(idx) == expected


def test_get_current_labels(mc):
    assert set(mc.get_current_labels()) == {1189, 1170, 410, 429}

    mc.set_persistence(mc.persistences[-1])
    assert set(mc.get_current_labels()) == {410}


def test_get_label(mc, Y):
    assert mc.get_label(0) == 410
    # Without indices, every point's label
    assert len(np.asarray(mc.get_label())) == len(Y)
    np.testing.assert_array_equal(np.ravel(mc.get_label([0, 1])), [410, 410])
    assert mc.get_label([]) == []


def test_get_merge_sequence(mc):
    assert mc.get_merge_sequence() == {
        1189: (0.117402, 429, 989),
        429: (0.256168, 410, 424),
        1170: (0.117402, 410, 970),
        410: (1.99362, 410, 410),
    }


def test_get_weights(mc, Y):
    equal_weights = np.ones(len(Y)) / len(Y)

    np.testing.assert_array_equal(mc.get_weights(), equal_weights)
    np.testing.assert_array_equal(mc.get_weights(list(range(len(Y)))), equal_weights)
    np.testing.assert_array_equal(mc.get_weights([]), [])


def test_load_data_and_build(mc, X, Y, tmp_path):
    path = tmp_path / "test_file.csv"
    np.savetxt(
        path, np.hstack((X, np.atleast_2d(Y).T)), delimiter=",", header="x0,x1,y"
    )

    loaded = topopy.MorseComplex()
    loaded.load_data_and_build(str(path), delimiter=",")

    assert loaded.merge_sequence == mc.merge_sequence
    assert dict(loaded.base_partitions) == dict(mc.base_partitions)


def test_persistence(mc):
    mc.set_persistence(mc.persistences[1])
    assert mc.get_persistence() == mc.persistences[1]


def test_to_json(mc):
    assert json.loads(mc.to_json()) == GOLD


def test_reset(mc):
    mc.reset()

    assert mc.persistences == []
    assert mc.base_partitions == {}
    assert mc.persistence == 0
    assert mc.merge_sequence == {}
    assert mc.max_indices == []
    assert mc.X == []
    assert mc.Y == []
    assert mc.w == []
    assert mc.Xnorm == []


def test_save(mc, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    mc.save("test.json")
    assert json.loads(Path("test.json").read_text()) == GOLD

    # Without a filename, save writes morse_complex.json
    mc.save()
    assert json.loads(Path("morse_complex.json").read_text()) == GOLD


def test_shape_functions(mc, X):
    assert mc.get_dimensionality() == X.shape[1]
    assert mc.get_sample_size() == X.shape[0]
    # The number of rows in one partition
    assert mc.get_sample_size(1189) == 240


def expected_partitions(persistence):
    """The partitions at a persistence level, built from the gold file"""
    # Each maximum points to the one it has merged into at this level
    merge_pattern = {merge["Dying"]: merge["Dying"] for merge in GOLD["Hierarchy"]}
    for merge in GOLD["Hierarchy"]:
        if merge["Persistence"] < persistence:
            merge_pattern.setdefault(merge["Surviving"], merge["Surviving"])
            merge_pattern[merge["Dying"]] = merge_pattern[merge["Surviving"]]

    partitions = {}
    for i, max_label in enumerate(GOLD["Partitions"]):
        partitions.setdefault(merge_pattern[max_label], []).append(i)
    return partitions


def test_get_partitions(mc):
    # Without a persistence, the base partitions
    partitions = mc.get_partitions()
    assert len(partitions) == 4
    assert partitions == expected_partitions(0)

    partitions = mc.get_partitions(0.5)
    assert len(partitions) == 1
    assert partitions == expected_partitions(0.5)


def test_get_partitions_before_build():
    assert topopy.MorseComplex().get_partitions() == {}


def test_flat_edges_ascend_to_the_larger_index():
    """Points 1 and 2 have the same value, so 1 flows to 2 and only 2 is a
    maximum"""
    X = np.arange(4.0).reshape(-1, 1)
    Y = np.array([0.0, 1.0, 1.0, 0.0])
    mc = topopy.MorseComplex(graph=FixedGraph(path_edges(4)))
    mc.build(X, Y)

    assert dict(mc.base_partitions) == {2: [0, 1, 2, 3]}
