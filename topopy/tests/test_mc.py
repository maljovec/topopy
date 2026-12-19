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
    mc = topopy.MorseComplex(graph=graph)
    mc.build(X, Y)
    return mc


def test_default(mc):
    # The 2D Gerber test function has 4 stable manifolds at the base level
    assert len(mc.base_partitions) == 4


@pytest.mark.parametrize(
    ("idx", "expected"), [(429, "maximum"), (22, "regular")], ids=["max", "regular"]
)
def test_get_classification(mc, idx, expected):
    assert mc.get_classification(idx) == expected


def test_get_current_labels(mc):
    labels = mc.get_current_labels()
    assert type(labels) is list
    assert all(type(label) is int for label in labels)
    assert set(labels) == {1189, 1170, 410, 429}

    mc.set_persistence(mc.persistences[-1])
    assert mc.get_current_labels() == [410]


def test_get_label(mc, Y):
    # A list of ints for one index, several, everything, and nothing
    assert mc.get_label(0) == [410]
    assert mc.get_label([1, 0]) == [410, 410]
    assert mc.get_label([]) == []
    labels = mc.get_label()
    assert type(labels) is list
    assert all(type(label) is int for label in labels)
    assert len(labels) == len(Y)
    for label, indices in mc.get_partitions().items():
        assert {labels[i] for i in indices} == {label}


def test_get_merge_sequence(mc):
    assert mc.get_merge_sequence() == {
        1189: (0.11740198663674262, 429, 989),
        429: (0.2561675527624383, 410, 424),
        1170: (0.1174019866367424, 410, 970),
        410: (1.9936174464557814, 410, 410),
    }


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


def test_large_offset_keeps_small_differences():
    """In single precision 1e8 + 3 and 1e8 + 5 both round to 1e8, so the
    maximum at 3 was lost"""
    X = np.arange(5.0).reshape(-1, 1)
    Y = 1e8 + np.array([0.0, 5.0, 0.0, 3.0, 0.0])
    mc = topopy.MorseComplex(graph=FixedGraph(path_edges(5)))
    mc.build(X, Y)

    assert mc.get_merge_sequence() == {1: (5.0, 1, 1), 3: (3.0, 1, 2)}


def test_persistence_keeps_every_digit():
    """Persistence used to reach Python rounded to 6 significant digits"""
    X = np.arange(5.0).reshape(-1, 1)
    Y = np.array([0.0, 1234567.0, 1000000.0, 1234000.0, 0.0])
    mc = topopy.MorseComplex(graph=FixedGraph(path_edges(5)))
    mc.build(X, Y)

    assert mc.get_merge_sequence()[1] == (1234567.0, 1, 1)
