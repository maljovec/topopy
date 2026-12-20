"""Checks that every topological object can build with aggregator= on data that
has duplicate points."""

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


def build(cls, X, Y):
    obj = cls(graph=ngl.EmptyRegionGraph(max_neighbors=8), aggregator="max")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obj.build(X, Y)
    return obj


@pytest.mark.parametrize("cls", CLASSES)
def test_duplicates_collapse_to_the_unique_points(cls, data):
    X, X_dup, Y_dup = data

    obj = build(cls, X_dup, Y_dup)

    assert obj.get_sample_size() == len(obj.X) == len(X)


@pytest.mark.parametrize("cls", CLASSES)
def test_matches_building_on_aggregated_data(cls, data):
    _, X_dup, Y_dup = data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X_agg, Y_agg = topopy.TopologicalObject.aggregate_duplicates(
            X_dup, Y_dup, "max"
        )

    obj = build(cls, X_dup, Y_dup)
    reference = build(cls, X_agg, Y_agg)

    np.testing.assert_array_equal(obj.X, X_agg)
    np.testing.assert_array_equal(obj.Y, Y_agg)
    assert structure(obj) == structure(reference)


@pytest.mark.parametrize("cls", CLASSES)
def test_unique_index_maps_each_input_row(cls, data):
    X, X_dup, Y_dup = data

    obj = build(cls, X_dup, Y_dup)

    # The unique points keep their input order, so the original grid comes first
    np.testing.assert_array_equal(obj.X, X)
    np.testing.assert_array_equal(obj.X[obj.unique_index], X_dup)
