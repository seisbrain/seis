"""
Differential tests against FilterPicker 1.1.0 (PyPI ``filterpicker``, see
:mod:`aseis.reference.pick`); the ObsPy pickers are compared in
``tests/pick/test_pick_reference.py``. Legacy mode
(``legacy_filterpicker110=True``) reproduces the original's picks and
characteristic function to 1e-12 relative.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
from pick_helpers import RATE, wavelet
from shared import requires_reference

import aseis.pick as ap
import aseis.reference.pick as ref

pytestmark = requires_reference("filterpicker")

#: The ``tests`` directory of a copy of the original repository, whose data
#: are not committed here: set ``ASEIS_FILTERPICKER_TESTS`` to use them.
FILTERPICKER_TESTS = Path(os.environ.get("ASEIS_FILTERPICKER_TESTS", "/nonexistent"))


def _fp_case(seed: int):
    rng = np.random.default_rng(seed)
    n = 5000
    x = rng.normal(size=n)
    for at in (1500 + 700 * seed, 3800):
        x += wavelet(n, at, rng.uniform(5, 50), rng.uniform(2, 15))
    return x


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    "config",
    [
        dict(),
        dict(filter_window=1.0, long_window=2.0, up_window=0.1),
        dict(trigger_threshold=6.0, pick_threshold=4.0),
        dict(period_ratio=3),
    ],
)
def test_filterpicker_legacy_matches_filterpicker110(seed, config):
    x = _fp_case(seed)
    theirs, cf = ref.filterpicker110(x, RATE, **config)
    ours = ap.filterpicker_arrays(x, RATE, legacy_filterpicker110=True, **config)
    from aseis._aseis import pick as _pick

    mine = _pick.filterpicker(
        [x],
        np.array([RATE]),
        legacy_filterpicker110=True,
        characteristic=True,
        **config,
    )["characteristic"][0]
    np.testing.assert_allclose(mine, cf, rtol=1e-12, atol=1e-12)
    assert len(theirs["index"]) > 0
    np.testing.assert_array_equal(ours["index"], theirs["index"])
    np.testing.assert_allclose(ours["uncertainty"], theirs["uncertainty"], rtol=1e-12)
    np.testing.assert_array_equal(ours["band"], theirs["band"])


@pytest.mark.parametrize("legacy", [False, True])
def test_filterpicker_warm_up_ignores_onsets_as_filterpicker110(legacy):
    """Triggers in the first long_window are ignored, as in the original:
    an onset at 3 s is not picked, one at 30 s is (the picking guide's
    note on tapers rests on this)."""
    rng = np.random.default_rng(5)
    n = 4000
    x = rng.normal(size=n) + wavelet(n, 300, 40, 8) + wavelet(n, 3000, 40, 8)
    theirs, _ = ref.filterpicker110(x, RATE)
    ours = ap.filterpicker_arrays(x, RATE, legacy_filterpicker110=legacy)
    assert list(theirs["index"]) == ours["index"].tolist() == [3000]
    # With a 2 s warm-up, both pick the onset at 3 s too.
    theirs, _ = ref.filterpicker110(x, RATE, long_window=2.0)
    ours = ap.filterpicker_arrays(
        x, RATE, legacy_filterpicker110=legacy, long_window=2.0
    )
    assert np.isclose(np.asarray(theirs["index"]), 300, atol=3).any()
    assert np.isclose(ours["index"], 300, atol=3).any()


@pytest.mark.skipif(
    not FILTERPICKER_TESTS.is_dir(), reason="no copy of the original's test data"
)
@pytest.mark.parametrize(
    ("name", "dt", "thresholds", "times", "bands"),
    [
        ("fg_sac.npa", 0.008, (20, 10), [24.304], [2]),
        ("fg_op.npa", 0.01, (10, 10), [4.7, 4.93], [5, 2]),
    ],
)
def test_filterpicker_original_test_data(name, dt, thresholds, times, bands):
    """The original's own tests (local only: their data are not committed)."""
    y = np.loadtxt(FILTERPICKER_TESTS / name)
    config = dict(
        filter_window=1.6,
        long_window=3.2,
        up_window=0.16,
        trigger_threshold=thresholds[0],
        pick_threshold=thresholds[1],
    )
    ours = ap.filterpicker_arrays(y, 1 / dt, legacy_filterpicker110=True, **config)
    np.testing.assert_allclose(ours["index"] * dt, times, atol=1e-9)
    assert (ours["band"] + 1).tolist() == bands
    theirs, _ = ref.filterpicker110(y, 1 / dt, **config)
    np.testing.assert_array_equal(ours["index"], theirs["index"])


def test_reference_characteristic_filterpicker():
    x = _fp_case(0)
    ours = ap.characteristic(
        x, "filterpicker", sampling_rate=RATE, legacy_filterpicker110=True
    )
    np.testing.assert_allclose(
        ours, ref.characteristic(x, RATE, "filterpicker"), rtol=1e-12, atol=1e-12
    )
