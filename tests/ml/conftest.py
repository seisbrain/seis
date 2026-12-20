"""Fixtures of the deep-learning picker tests: random weights served as
SeisBench serves its weights, downloaded into a fresh cache."""

from __future__ import annotations

import pytest
from ml_helpers import synthetic_entry

from seis.pick import _registry
from seis.pick import weights as W


@pytest.fixture(scope="module")
def mirror(tmp_path_factory):
    """Random weights of PhaseNet and EQTransformer, served as SeisBench
    serves its weights."""
    root = tmp_path_factory.mktemp("mirror")
    entries = {
        ("phasenet", "synthetic"): synthetic_entry("phasenet", "phasenet", root),
        ("eqtransformer", "synthetic"): synthetic_entry(
            "eqtransformer", "eqtransformer", root, seed=1
        ),
    }
    return root, entries


@pytest.fixture
def synthetic(mirror, monkeypatch, tmp_path):
    """The random weights in the registry, downloaded from a local mirror
    into a fresh cache."""
    root, entries = mirror
    for key, entry in entries.items():
        monkeypatch.setitem(_registry.WEIGHTS, key, entry)
    monkeypatch.setattr(
        _registry, "URLS", ((tmp_path / "offline").as_uri() + "/", root.as_uri() + "/")
    )
    monkeypatch.setenv("SEIS_CACHE", str(tmp_path / "cache"))
    network = W._network  # (a test may put another in its place)
    network.cache_clear()
    yield entries
    network.cache_clear()
