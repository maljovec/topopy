"""Checks that a Morse-Smale complex keeps each weight on its own point when
weights steer the simplification."""

import nglpy as ngl
import numpy as np
import pytest

import topopy


@pytest.fixture
def data():
    """Random points, so no two values tie and no tie-break depends on order,
    with uneven weights."""
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(200, 2))
    Y = np.sin(3 * X[:, 0]) * np.cos(3 * X[:, 1])
    w = rng.uniform(0.1, 10, size=len(X))
    return X, Y, w


def build(cls, X, Y, w):
    obj = cls(
        graph=ngl.EmptyRegionGraph(max_neighbors=8),
        simplification="probability",
    )
    obj.build(X, Y, w)
    return obj


def test_stable_manifolds_match_a_morse_complex(data):
    X, Y, w = data

    msc = build(topopy.MorseSmaleComplex, X, Y, w)
    reference = build(topopy.MorseComplex, X, Y, w)

    merges = {key: msc.merge_sequence[key] for key in reference.merge_sequence}
    assert merges == reference.merge_sequence


def test_unstable_manifolds_match_a_morse_complex_of_negated_values(data):
    X, Y, w = data
    N = len(Y) - 1

    msc = build(topopy.MorseSmaleComplex, X, Y, w)
    # The unstable manifolds are built on the points in reverse order with Y
    # negated. Under "probability" every saddle of a merge ties and the tie is
    # broken by index, so the reference uses that same order, with each weight
    # moved along with its point, and maps its indices back
    reference = build(topopy.MorseComplex, X[::-1], -Y[::-1], w[::-1])
    expected = {
        N - dying: (persistence, N - surviving, N - saddle)
        for dying, (persistence, surviving, saddle) in (
            reference.merge_sequence.items()
        )
    }

    merges = {key: msc.merge_sequence[key] for key in expected}
    assert merges == expected
