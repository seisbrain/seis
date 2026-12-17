"""greens.hspec96 against the original hprep96, hspec96 and hpulse96
(``seis.test.reference.hspec96``).

The original computes in single precision (its kernels and spectra are
``complex``, its Bessel functions Abramowitz and Stegun's approximations to
1e-8) and prints 4 digits of ``xleng``; the rewrite runs with
``legacy_hspec96=True`` at the original's ``xleng`` (a relative change of
1e-4 in it moves the traces by up to 3e-3 of their peak). Each trace must
agree to 5e-4 of its peak (or of 1e-3 of the largest trace of its source
kind at its distance, for nodal traces); observed up to 1.4e-4.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from shared import requires_reference

from seis.greens import hspec96
from seis.test.reference import hspec96 as reference

pytestmark = requires_reference("hprep96", "hspec96", "hpulse96")

TOLERANCE = 5e-4

CRUST = pd.DataFrame(
    {
        "top": [0.0, 2000.0, 20000.0],
        "vp": [4500.0, 6000.0, 7800.0],
        "vs": [2600.0, 3460.0, 4400.0],
        "density": [2400.0, 2700.0, 3300.0],
        "qp": [200.0, 600.0, 1000.0],
        "qs": [100.0, 300.0, 500.0],
    }
)

# Hadley and Kanamori's southern California model, no attenuation.
SOCAL = pd.DataFrame(
    {
        "top": [0.0, 5500.0, 16000.0, 32000.0],
        "vp": [5500.0, 6300.0, 6700.0, 7800.0],
        "vs": [3180.0, 3640.0, 3870.0, 4500.0],
        "density": [2400.0, 2670.0, 2800.0, 3300.0],
        "qp": [np.inf] * 4,
        "qs": [np.inf] * 4,
    }
)


# Shallow sources under the free surface (the default receiver): the
# low-frequency wavenumber sums lose precision there (PORTING.md item 9), in
# single precision more, so the original agrees to 3e-3 at 100 m and 300 m
# (observed 1.1e-3); at 1 m its traces are noise at the 1e-2 to 3e-2 level
# and only the rewrite's smoothness in depth is tested
# (tests/greens/test_greens_hspec96.py).
SHALLOW_TOLERANCE = 3e-3


@pytest.mark.parametrize(
    (
        "model",
        "source_depths",
        "receiver_depths",
        "distances",
        "rate",
        "duration",
        "tolerance",
    ),
    [
        (
            CRUST,
            [8000.0, 1000.0],
            [0.0],
            [5000.0, 20000.0, 50000.0],
            10.0,
            25.5,
            TOLERANCE,
        ),
        (SOCAL, [3000.0], [12000.0], [0.0, 10000.0, 30000.0], 20.0, 25.55, TOLERANCE),
        (
            CRUST,
            [100.0, 300.0],
            [0.0],
            [10000.0, 100000.0],
            5.0,
            51.0,
            SHALLOW_TOLERANCE,
        ),
    ],
    ids=["crust", "socal", "shallow"],
)
def test_matches_the_original(
    model, source_depths, receiver_depths, distances, rate, duration, tolerance
):
    kw = dict(
        source_depths=source_depths,
        receiver_depths=receiver_depths,
        distances=distances,
        sampling_rate=rate,
        duration=duration,
    )
    want = reference.compute_arrays(model, time_shift=-1.0, **kw)
    for i in range(len(source_depths)):
        got = hspec96.compute_arrays(
            model,
            **{**kw, "source_depths": [source_depths[i]]},
            legacy_hspec96=True,
            xleng=float(want["xleng"][i, 0]),
            reduction_velocity=np.inf,
            lead=1.0,
        )
        assert got["components"] == want["components"]
        np.testing.assert_allclose(got["t0"][0], want["t0"][i], atol=1e-4)
        ours, theirs = got["data"][0], want["data"][i]
        assert np.isfinite(ours).all() and np.isfinite(theirs).all()
        force = np.array([name.endswith("F") for name in want["components"]])
        for d in range(len(distances)):
            for c, name in enumerate(want["components"]):
                # forces and moment tensors have different units: the floor
                # is the largest trace of the same kind
                floor = 1e-3 * np.abs(theirs[:, d, force == force[c]]).max()
                peak = max(np.abs(theirs[0, d, c]).max(), floor)
                err = np.abs(ours[0, d, c] - theirs[0, d, c]).max() / peak
                assert err < tolerance, (i, distances[d], name, err)
