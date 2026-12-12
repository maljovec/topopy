"""Tests that topopy reports the version of its installed distribution."""

from importlib.metadata import version

import topopy


def test_version_matches_installed_metadata():
    assert topopy.__version__ == version("topopy")
