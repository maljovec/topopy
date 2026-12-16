"""Checks that every topological object can build with aggregator= on data that
has duplicate points, including the weights of the duplicates."""

import warnings

import nglpy as ngl
import numpy as np
import pytest

import topopy

from .test_functions import generate_test_grid_2d, gerber

CLASSES = [
    topopy.TopologicalObject,
    topopy.MergeTree,
    topopy.ContourTree,
    topopy.MorseComplex,
    topopy.MorseSmaleComplex,
]


def structure(obj):
    """Returns what each class computed, to compare two builds."""
    if isinstance(obj, (topopy.MorseComplex, topopy.MorseSmaleComplex)):
        return {key: list(items) for key, items in obj.get_partitions().items()}
    if isinstance(obj, (topopy.MergeTree, topopy.ContourTree)):
        return sorted(obj.edges)
    return None


@pytest.fixture
def data():
    """A grid with three of its points repeated, one of them twice."""
    X = generate_test_grid_2d(10)
    Y = gerber(X)
    repeats = [3, 42, 42, 87]
    X_dup = np.vstack([X, X[repeats]])
    # Give the copies different values so the aggregator matters
    Y_dup = np.concatenate([Y, Y[repeats] + 0.5])
    return X, X_dup, Y_dup


def build(cls, X, Y, w=None):
    obj = cls(graph=ngl.EmptyRegionGraph(max_neighbors=8), aggregator="max")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj.build(X, Y, w)
    return obj


@pytest.mark.parametrize("cls", CLASSES)
def test_default_weights_cover_the_unique_points(cls, data):
    X, X_dup, Y_dup = data

    obj = build(cls, X_dup, Y_dup)

    assert obj.get_sample_size() == len(X)
    assert len(obj.X) == len(obj.w) == len(X)
    np.testing.assert_array_equal(obj.get_weights(), np.full(len(X), 1 / len(X)))


@pytest.mark.parametrize("cls", CLASSES)
def test_explicit_weights_of_duplicates_are_summed(cls, data):
    X, X_dup, Y_dup = data
    w = np.arange(1, len(X_dup) + 1, dtype=float)

    obj = build(cls, X_dup, Y_dup, w)

    # Sum each unique point's weights by hand to compare
    expected = {}
    for x, weight in zip(map(tuple, X_dup), w):
        expected[x] = expected.get(x, 0) + weight
    assert len(obj.w) == len(X)
    assert [expected[tuple(x)] for x in obj.X] == obj.get_weights().tolist()
    assert obj.get_weights().sum() == w.sum()


@pytest.mark.parametrize("weighted", [False, True], ids=["default_w", "explicit_w"])
@pytest.mark.parametrize("cls", CLASSES)
def test_matches_building_on_aggregated_data(cls, weighted, data):
    _, X_dup, Y_dup = data
    w = np.linspace(1, 2, len(X_dup)) if weighted else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X_agg, Y_agg = topopy.TopologicalObject.aggregate_duplicates(
            X_dup, Y_dup, "max"
        )

    obj = build(cls, X_dup, Y_dup, w)
    reference = build(cls, X_agg, Y_agg)

    np.testing.assert_array_equal(obj.X, X_agg)
    np.testing.assert_array_equal(obj.Y, Y_agg)
    assert structure(obj) == structure(reference)


@pytest.mark.parametrize("cls", CLASSES)
def test_weights_must_match_the_rows_of_x(cls, data):
    _, X_dup, Y_dup = data

    with pytest.raises(ValueError, match="w must have one entry per row of X"):
        build(cls, X_dup, Y_dup, np.ones(len(X_dup) - 1))


def test_weights_are_kept_without_duplicates(data):
    X, _, _ = data
    Y = gerber(X)
    w = np.arange(len(X), dtype=float)

    obj = build(topopy.MorseSmaleComplex, X, Y, w)

    np.testing.assert_array_equal(obj.get_weights(), w)
