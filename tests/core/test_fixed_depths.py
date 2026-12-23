"""Depths that no location found (`seis.core._fixed_depths`)."""

from __future__ import annotations

import numpy as np

from seis.core._fixed_depths import fixed_depths, repeated_depths


def test_repeated_depths():
    depth = np.random.default_rng(0).uniform(2000.0, 15000.0, 100)
    assert not repeated_depths(depth).any()
    assert not repeated_depths(depth.round(-3)).any()  # rounded, as many beside it
    some = np.where(np.arange(100) % 5 == 0, 10_000.0, depth)
    np.testing.assert_array_equal(repeated_depths(some), some == 10_000.0)
    assert not repeated_depths(np.full(9, 5000.0)).any()  # too few to tell
    assert not repeated_depths(np.empty(0)).any()


def test_fixed_depths():
    """The type counts for one event too."""
    kind = ["from location", "operator assigned", ""]
    fixed = fixed_depths(np.array([1.0, 2.0, 3.0]), kind)
    np.testing.assert_array_equal(fixed, [False, True, False])
