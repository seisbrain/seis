"""
Differential tests against TauP Java (`tests/taup/taup_helpers.py`); they run
with ``pytest --oracle`` and need ``SEIS_TAUP_JAR``.

The jar is TauP 2.1.1 (2012), an older TauP than the one ObsPy ported, and
it builds its models a little differently: its times differ from ObsPy's
by up to 0.08 s (multiply reflected core phases such as PKKS), ray
parameters by 0.04 s/deg and angles by about 1 degree for rays near
horizontal at the source. seis's TauP agrees with ObsPy to 1e-9 s
(`tests/taup/test_taup_reference.py`), so these are the differences of
the TauP versions, and the tolerances below cover them with a small
margin: 0.1 s, 0.05 s/deg, 1.5 degrees, and the 0.01 degrees of TauP's
printed purist distance. The comparison is at teleseismic distances
(15 degrees and more) and depths away from discontinuities, where both
find the same arrivals; closer, TauP 2.1.1 finds extra branches of
local triplications (P at 2.5 degrees from 10 km in iasp91).

TauP 2.1.1 differs in two conventions, which the comparison undoes: an
upgoing takeoff angle is negative (ObsPy's and seis's 180 minus the
angle), and a ray horizontal at the source has takeoff 0 and the name of
the downgoing leg (``PS`` for seis's ``pS``), so first letters are
compared in upper case.
"""

from __future__ import annotations

import contextlib
import io
from collections import defaultdict

import numpy as np
import pytest
import taup_helpers
from shared import TAUP_JAVA, requires_reference

from seis.taup.compat import TauPyModel

pytestmark = requires_reference(TAUP_JAVA)

TIME, RAY_PARAM, ANGLE, DISTANCE = 0.1, 0.05, 1.5, 0.01


def _key(name):
    return name[0].upper() + name[1:]


@pytest.mark.parametrize("model", ["iasp91", "ak135", "prem"])
def test_taup_java_times(model):
    """Every phase of ``ttall`` on a grid of distances and source depths."""
    depths = [0.0, 100.0, 300.0, 600.0]
    distances = [float(d) for d in np.arange(15.0, 180.0, 7.5)]
    reference = taup_helpers.taup_time(model, depths, distances, ["ttall"])
    assert len(reference) == len(depths) * len(distances)
    ours = TauPyModel(model)
    compared = 0
    for (distance, depth), rows in reference.items():
        with contextlib.redirect_stdout(io.StringIO()):
            arrivals = ours.get_travel_times(depth, distance, ["ttall"])
        theirs, mine = defaultdict(list), defaultdict(list)
        for row in rows:
            theirs[_key(row[0])].append(row)
        for a in arrivals:
            mine[_key(a.name)].append(a)
        where = (model, distance, depth)
        assert set(theirs) == set(mine), where
        for key, group in theirs.items():
            assert len(group) == len(mine[key]), (where, key)
            # one to one, closest first (arrivals of equal time come in
            # either order)
            costs = sorted(
                (
                    abs(j[1] - a.time) / TIME
                    + abs(j[2] - a.ray_param_sec_degree) / RAY_PARAM,
                    i,
                    k,
                )
                for i, j in enumerate(group)
                for k, a in enumerate(mine[key])
            )
            done_i, done_k = set(), set()
            for _, i, k in costs:
                if i in done_i or k in done_k:
                    continue
                done_i.add(i)
                done_k.add(k)
                j, a = group[i], mine[key][k]
                at = (where, key, j)
                assert abs(j[1] - a.time) < TIME, at
                assert abs(j[2] - a.ray_param_sec_degree) < RAY_PARAM, at
                assert abs(j[4] - a.incident_angle) < ANGLE, at
                assert abs(j[5] - a.purist_distance) <= DISTANCE, at
                takeoff = j[3] + 180.0 if j[3] < 0 else j[3]
                horizontal = j[3] == 0.0 and abs(a.takeoff_angle - 90.0) < 5.0
                if not horizontal:
                    assert abs(takeoff - a.takeoff_angle) < ANGLE, at
                compared += 1
    assert compared > 2000
