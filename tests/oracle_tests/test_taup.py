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


#: Phases whose pierce points TauP 2.1.1 and ObsPy agree on to TauP's
#: printed digits (PP is left out: in the upper mantle's triplications the
#: two TauPs find rays of other ray parameters).
PIERCE_PHASES = ["P", "S", "PcP", "ScS", "sS", "PKIKP", "PKiKP", "SKS", "SKKS", "Pdiff"]
#: TauP's printed digits (0.01 degrees, 0.1 km, 0.1 s) and the 0.05 s
#: its model build moves arrivals by.
PIERCE_DIST, PIERCE_DEPTH, PIERCE_TIME, LATLON = 0.01, 0.1, 0.1, 0.02


def _pairs(java, ours):
    """TauP's arrivals with seis's of the same name and the closest ray
    parameter."""
    assert sorted(j[0] for j in java) == sorted(a.name for a in ours)
    for name, purist, time, ray_param, points in java:
        a = min(
            (a for a in ours if a.name == name),
            key=lambda a: abs(a.ray_param_sec_degree - ray_param),
        )
        assert abs(a.time - time) < TIME and a.purist_name.replace(".0", "") == purist
        yield a, points


@pytest.mark.parametrize("model", ["iasp91", "ak135", "prem"])
def test_taup_java_pierce_points(model):
    """Pierce points at the model's discontinuities and two more depths,
    on a grid of source depths and distances. (TauP 2.1.1's ``TauP_Path``
    is no oracle: its paths end past the distance, at 30.35 and 90.43
    degrees for P at 30 and 90 degrees from 10 km, while its pierce points agree
    with ObsPy's; the paths are compared with ObsPy in
    ``tests/taup/test_taup_paths.py``.)"""
    ours = TauPyModel(model)
    compared = 0
    for depth in (0.0, 100.0, 300.0, 600.0):
        for distance in (30.0, 40.0, 60.0, 95.0, 120.0, 150.0):
            java = taup_helpers.taup_points(
                "pierce",
                model,
                depth,
                PIERCE_PHASES,
                deg=distance,
                pierce=(500.0, 2000.0),
            )
            mine = ours.get_pierce_points(
                depth, distance, PIERCE_PHASES, add_depth=[500.0, 2000.0]
            )
            for a, points in _pairs(java, mine):
                p, at = a.pierce, (model, depth, distance, a.name)
                assert len(points) == len(p), at
                assert (
                    np.abs(np.abs(points[:, 0]) - np.degrees(p["dist"])).max()
                    <= PIERCE_DIST
                ), at
                assert np.abs(points[:, 1] - p["depth"]).max() <= PIERCE_DEPTH, at
                assert np.abs(points[:, 2] - p["time"]).max() <= PIERCE_TIME, at
                compared += 1
    assert compared > 140


def test_taup_java_geo_pierce_points():
    """Latitudes and longitudes on the great circle, the long way round
    for a ray that leaves away from the receiver (the second SKKS)."""
    ours = TauPyModel("iasp91")
    for evt, sta in (
        ((10.0, 20.0), (-30.0, 150.0)),
        ((-45.0, -50.0), (-80.0, -50.0)),
        ((60.0, 170.0), (65.0, -160.0)),
    ):
        phases = ["P", "PKIKP", "SKKS", "ScS"]
        java = taup_helpers.taup_points(
            "pierce", "iasp91", 10.0, phases, evt=evt, sta=sta
        )
        mine = ours.get_pierce_points_geo(10.0, *evt, *sta, phases)
        for a, points in _pairs(java, mine):
            p, at = a.pierce, (evt, sta, a.name)
            assert len(points) == len(p), at
            assert np.abs(points[:, 3] - p["lat"]).max() <= LATLON, at
            dlon = (points[:, 4] - p["lon"] + 180.0) % 360.0 - 180.0
            assert np.abs(dlon).max() <= LATLON, at


def test_taup_java_extra_depths_are_no_discontinuities():
    """Deviation 15 of PORTING.md: a pierce depth at 410 km in PREM, whose
    discontinuity is at 400 km, does not move the conversion of P410s."""
    args = ("pierce", "prem", 104.13, ["P410s", "P^410P"])
    java = taup_helpers.taup_points(*args, deg=86.4, pierce=(410.0,))
    mine = TauPyModel("prem").get_pierce_points(
        104.13, 86.4, ["P410s", "P^410P"], add_depth=[410.0]
    )
    assert [j[1] for j in java] == ["P400s", "P^400P"]
    for a, points in _pairs(java, mine):
        assert 410.0 in points[:, 1] and 410.0 in a.pierce["depth"]
        assert np.abs(points[:, 1] - a.pierce["depth"]).max() <= PIERCE_DEPTH
