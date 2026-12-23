"""`seis.locate.invert_velocity_model()` against VELEST, on made-up picks.

Both start from the same model and hypocentres. VELEST damps each step
instead of weighing the start model, so that the two answers are not the
same: they have to agree within the uncertainties of each data set, and the
errors of seis may be no larger than those of VELEST over all of them. VELEST
holds the P delay of one station at 0, seis the mean of each phase, so that
the delays are compared less their means.
"""

from __future__ import annotations

import numpy as np
import pytest
from shared import requires_reference
from velocity_helpers import EARTH, make, velest

from seis import locate
from seis.core.stations import channel_table, first_channels

pytestmark = requires_reference("velest")
DELAYS = ["p_delay", "s_delay"]


def rms(x) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


@pytest.fixture(scope="module")
def runs():
    """What both make of four data sets: the velocities, delays (s) and depths
    (m), each as (seis, VELEST, truth), and the uncertainties of the first."""
    out = []
    for seed in range(4):
        data = make(seed, n_events=80)
        assert np.abs(data.start["vp"] / EARTH["vp"] - 1.0).max() > 0.03
        model, delays, located, _ = locate.invert_velocity_model(
            data.tables, data.inventory, data.start
        )
        places = first_channels(channel_table(data.inventory))
        other = velest(data.tables, places, data.start)
        # (VELEST prints 0.01 km/s)
        doubt = np.hypot([model["vp_uncertainty"], model["vs_uncertainty"]], 5.0)
        velocities = [np.array([m["vp"], m["vs"]]) for m in (model, vars(other), EARTH)]
        delays = delays.set_index("station")[DELAYS]
        late = [d - d.mean() for d in (delays, other.delays.loc[delays.index])]
        late.append(data.delays.loc[delays.index])
        origins = located.origins[located.origins["preferred"]].set_index("event_id")
        truth = data.truth.set_index("event_id")["depth"]
        depths = [origins["depth"].loc[truth.index], other.depth, truth]
        depths = [np.asarray(d) for d in depths]
        out.append((velocities, doubt, [d.to_numpy() for d in late], depths))
    return out


def test_the_answers_agree(runs):
    for velocities, doubt, delays, depths in runs:
        np.testing.assert_array_less(np.abs(velocities[0] - velocities[1]), 3.0 * doubt)
        assert rms(delays[0] - delays[1]) < 0.02
        assert np.median(np.abs(depths[0] - depths[1])) < 200.0


def test_seis_is_as_near_the_truth(runs):
    """The errors of one data set are chance: those of all count, of the
    velocities in units of their uncertainties."""
    for of, scale in ((0, [r[1] for r in runs]), (2, [1.0] * 4), (3, [1.0] * 4)):
        seis, other = (
            rms([(r[of][k] - r[of][2]) / u for r, u in zip(runs, scale, strict=True)])
            for k in (0, 1)
        )
        assert seis < other
