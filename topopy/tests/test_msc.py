"""
This module will test the basic functionalities of
topopy.MorseSmaleComplex and by proxy the topopy.MorseComplex
"""

import json
from collections import Counter
from pathlib import Path

import nglpy as ngl
import numpy as np
import pytest

import topopy

from .test_functions import generate_test_grid_2d, gerber

GOLD = json.loads((Path(__file__).parent / "msc_gold.json").read_text())


def same_items(a, b):
    """Whether two lists of dicts hold the same items in any order"""
    return Counter(json.dumps(x, sort_keys=True) for x in a) == Counter(
        json.dumps(x, sort_keys=True) for x in b
    )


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
def msc(X, Y, graph):
    msc = topopy.MorseSmaleComplex(debug=False, graph=graph)
    msc.build(X, Y)
    return msc


def test_debug(X, Y, graph, capsys):
    msc = topopy.MorseSmaleComplex(debug=True, graph=graph)
    msc.build(X, Y)

    output = capsys.readouterr().out
    for line in [
        "Graph Preparation:",
        "Decomposition:",
        "Stable Decomposition:",
        "Unstable Decomposition:",
    ]:
        assert line in output


def test_default(msc):
    # The 2D Gerber test function has 16 partitions at the base level
    assert len(msc.base_partitions) == 16


@pytest.mark.parametrize(
    ("idx", "expected"),
    [(0, "minimum"), (429, "maximum"), (22, "regular")],
    ids=["min", "max", "regular"],
)
def test_get_classification(msc, idx, expected):
    assert msc.get_classification(idx) == expected


def test_get_current_labels(msc):
    assert set(msc.get_current_labels()) == {
        (1599, 1189),
        (1584, 1170),
        (984, 410),
        (999, 429),
        (999, 1189),
        (1584, 1189),
        (0, 410),
        (960, 410),
        (24, 410),
        (960, 1170),
        (24, 429),
        (984, 1170),
        (984, 429),
        (1560, 1170),
        (984, 1189),
        (39, 429),
    }

    msc.set_persistence(msc.persistences[-1])
    assert set(msc.get_current_labels()) == {(1599, 410)}


def test_get_label(msc, Y):
    assert msc.get_label(0) == (0, 410)
    # Without indices, every point's label
    assert len(np.asarray(msc.get_label())) == len(Y)
    assert list(msc.get_label([0, 1])) == [(0, 410), (0, 410)]
    assert msc.get_label([]) == []


def test_get_merge_sequence(msc):
    assert msc.get_merge_sequence() == {
        item["Dying"]: (item["Persistence"], item["Surviving"], item["Saddle"])
        for item in GOLD["Hierarchy"]
    }


def test_get_weights(msc, Y):
    equal_weights = np.ones(len(Y)) / len(Y)

    np.testing.assert_array_equal(msc.get_weights(), equal_weights)
    np.testing.assert_array_equal(msc.get_weights(list(range(len(Y)))), equal_weights)
    np.testing.assert_array_equal(msc.get_weights([]), [])


def test_load_data_and_build(msc, X, Y, tmp_path):
    path = tmp_path / "test_file.csv"
    np.savetxt(
        path, np.hstack((X, np.atleast_2d(Y).T)), delimiter=",", header="x0,x1,y"
    )

    loaded = topopy.MorseSmaleComplex()
    loaded.load_data_and_build(str(path), delimiter=",")

    assert loaded.merge_sequence == msc.merge_sequence
    assert loaded.base_partitions.keys() == msc.base_partitions.keys()
    for key, partition in msc.base_partitions.items():
        assert loaded.base_partitions[key].tolist() == partition.tolist()


def test_persistence(msc):
    msc.set_persistence(msc.persistences[1])
    assert msc.get_persistence() == msc.persistences[1]


def test_to_json(msc):
    result = json.loads(msc.to_json())

    assert same_items(result["Hierarchy"], GOLD["Hierarchy"])
    assert result["Partitions"] == GOLD["Partitions"]


def test_reset(msc):
    msc.reset()

    assert msc.persistences == []
    assert msc.base_partitions == {}
    assert msc.persistence == 0
    assert msc.merge_sequence == {}
    assert msc.min_indices == []
    assert msc.max_indices == []
    assert msc.X == []
    assert msc.Y == []
    assert msc.w == []
    assert msc.Xnorm == []


def test_save(msc, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    msc.save("test.json")
    # Without a filename, save writes morse_smale_complex.json
    msc.save()

    for filename in ["test.json", "morse_smale_complex.json"]:
        result = json.loads(Path(filename).read_text())
        assert same_items(result["Hierarchy"], GOLD["Hierarchy"])
        assert result["Partitions"] == GOLD["Partitions"]


def test_shape_functions(msc, X):
    assert msc.get_dimensionality() == X.shape[1]
    assert msc.get_sample_size() == X.shape[0]
    # The number of rows in one partition
    assert msc.get_sample_size((1599, 1189)) == 121


def expected_partitions(persistence):
    """The Morse-Smale, stable and unstable partitions at a persistence
    level, built from the gold file"""
    # Each extremum points to the one it has merged into at this level
    merge_pattern = {merge["Dying"]: merge["Dying"] for merge in GOLD["Hierarchy"]}
    for merge in GOLD["Hierarchy"]:
        if merge["Persistence"] < persistence:
            merge_pattern.setdefault(merge["Surviving"], merge["Surviving"])
            merge_pattern[merge["Dying"]] = merge_pattern[merge["Surviving"]]

    msc_partitions = {}
    stable = {}
    unstable = {}
    for i, (min_label, max_label) in enumerate(GOLD["Partitions"]):
        min_label = merge_pattern[min_label]
        max_label = merge_pattern[max_label]
        msc_partitions.setdefault((min_label, max_label), []).append(i)
        stable.setdefault(max_label, []).append(i)
        unstable.setdefault(min_label, []).append(i)
    return msc_partitions, stable, unstable


@pytest.mark.parametrize(
    ("persistence", "counts"),
    [(None, (16, 4, 9)), (0.5, (4, 1, 4))],
    ids=["base", "0.5"],
)
def test_get_partitions(msc, persistence, counts):
    if persistence is None:
        # Without a persistence, the base partitions
        results = (
            msc.get_partitions(),
            msc.get_stable_manifolds(),
            msc.get_unstable_manifolds(),
        )
        expected = expected_partitions(0)
    else:
        results = (
            msc.get_partitions(persistence),
            msc.get_stable_manifolds(persistence),
            msc.get_unstable_manifolds(persistence),
        )
        expected = expected_partitions(persistence)

    assert tuple(len(result) for result in results) == counts
    assert results == expected


def test_get_partitions_before_build():
    assert topopy.MorseSmaleComplex().get_partitions() == {}


def test_unstructured():
    """Tests functionality on something other than a regular grid"""
    X = np.array(
        [
            [0, 0],
            [1, 1],
            [1, 0],
            [0, 1],
            [0.25, 0.25],
            [0.25, 0.75],
            [0.75, 0.75],
            [0.75, 0.25],
            [0.0, 0.6],
            [0.0, 0.25],
            [0.0, 0.75],
            [0.25, 0.0],
            [0.6, 0.0],
            [0.6, 0.25],
            [0.625, 0.55],
            [0.6, 0.75],
            [0.75, 0.0],
            [0.25, 0.55],
            [1, 0.25],
            [0.65, 1],
            [1, 0.55],
            [1, 0.75],
            [0.75, 1],
            [0.25, 1],
            [0.75, 0.6],
        ]
    )
    msc = topopy.MorseSmaleComplex(
        gradient="steepest",
        normalization=None,
        simplification="difference",
        aggregator=None,
        debug=False,
    )
    msc.build(X, gerber(X))

    assert len(msc.get_merge_sequence()) == 13
