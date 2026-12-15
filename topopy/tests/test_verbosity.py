"""
This module checks that debug=True prints the C++ progress output, that
debug=False prints none, and that concurrent builds with different settings
do not change each other's output
"""

import threading

import nglpy as ngl
import numpy as np
import pytest

import topopy

# The last line the C++ prints for each kind of build. The C++ writes to the
# stderr file descriptor and the Python layer writes its debug output to
# stdout, so counting these in stderr counts the verbose C++ builds.
MORSE_COMPLEX_DONE = "My work is complete"
MERGE_TREE_DONE = "Walking data..."


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((500, 2))
    Y = np.sin(6 * X[:, 0]) * np.cos(6 * X[:, 1]) + 0.1 * rng.random(500)
    return X, Y


def build_morse_complex(debug):
    X, Y = make_data()
    mc = topopy.MorseComplex(graph=ngl.EmptyRegionGraph(max_neighbors=10), debug=debug)
    mc.build(X, Y)


def build_morse_smale_complex(debug):
    X, Y = make_data()
    msc = topopy.MorseSmaleComplex(
        graph=ngl.EmptyRegionGraph(max_neighbors=10), debug=debug
    )
    msc.build(X, Y)


def build_merge_tree(debug):
    X, Y = make_data()
    mt = topopy.MergeTree(graph=ngl.EmptyRegionGraph(max_neighbors=10), debug=debug)
    mt.build(X, Y)


# Each build with how many verbose C++ builds it runs and the line that ends
# each of them
BUILDS = [
    pytest.param(build_morse_complex, 1, MORSE_COMPLEX_DONE, id="mc"),
    pytest.param(build_morse_smale_complex, 2, MORSE_COMPLEX_DONE, id="msc"),
    pytest.param(build_merge_tree, 1, MERGE_TREE_DONE, id="mt"),
]


@pytest.mark.parametrize("build, runs, marker", BUILDS)
def test_debug_prints_cpp_progress(capfd, build, runs, marker):
    build(True)
    err = capfd.readouterr().err
    assert "Initializing..." in err
    assert "Done!" in err
    assert err.count(marker) == runs


@pytest.mark.parametrize("build, runs, marker", BUILDS)
def test_no_debug_prints_nothing(capfd, build, runs, marker):
    build(False)
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize("build, runs, marker", BUILDS)
def test_quiet_build_after_verbose_build_on_same_thread(capfd, build, runs, marker):
    build(True)
    capfd.readouterr()
    build(False)
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize("build, runs, marker", BUILDS)
def test_concurrent_builds_keep_their_own_verbosity(capfd, build, runs, marker):
    # stderr is shared, so output cannot be traced to a thread. Instead, start
    # verbose and quiet builds together and check that exactly the verbose
    # ones printed: a shared setting would let a quiet build silence a verbose
    # one or a verbose build make a quiet one print.
    settings = [True, False, False, True, False, False]
    barrier = threading.Barrier(len(settings))
    errors = []

    def run(debug):
        try:
            barrier.wait()
            build(debug)
        except BaseException as error:  # Re-raised on the main thread below
            errors.append(error)

    for _ in range(3):
        threads = [threading.Thread(target=run, args=(s,)) for s in settings]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert not errors
        err = capfd.readouterr().err
        assert err.count(marker) == runs * sum(settings)
        assert err.count("Initializing...") == runs * sum(settings)
