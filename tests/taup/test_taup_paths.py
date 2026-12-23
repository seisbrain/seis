"""
Ray paths and pierce points of seis.taup: against ObsPy's TauP (the oracle
they are a port of) over random cases and the deviations from it, against
the TauP Java output that ships with ObsPy's tests, the ObsPy-level
``compat`` methods, the SI API (arrays and catalogs), and the binding
(zero copy, fuzzing, thread-count determinism).

Tolerances:

- ObsPy: the same algorithm in float64. On x86-64 the points agree to the
  last bits (measured over 300 random cases in the three bundled models:
  2.3e-9 s, 4.8e-10 km, 4.6e-12 rad, 1.6e-13 relative in ray parameter);
  the tests allow 1e-6 s, 1e-6 km, 1e-9 rad and 1e-10 relative. On other
  machines (the linux-aarch64 CI runner) the root finder can stop at
  another ray parameter within ObsPy's 1e-6 s/rad, as for travel times
  (`test_taup_reference.py`); there the tests allow ObsPy's travel-time
  tolerance, 1e-3 s and 1e-4 relative in ray parameter, and a tenth of
  ObsPy's pierce-point test tolerances (0.01 degrees, 0.1 km): 1e-4 rad
  and 0.01 km. Where the number of points differs (a turning point on
  the other side of a layer's edge), the points of the same depths are
  compared, and at most two of each are left over (`_matched`).
- TauP Java's printed output: ObsPy's own tests' tolerances (pierce points
  rounded to 0.01 degrees, 0.1 km and 0.1 s; paths interpolated at 100
  distances with a relative tolerance of 1e-4 in radius).
"""

from __future__ import annotations

import contextlib
import difflib
import io
import math
import platform
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import obspy
import obspy.taup
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import common as _common
from seis._seis import taup as _taup
from shared import run_with_threads

from seis import core, taup
from seis.core import geo, velocity
from seis.taup.compat import TauPyModel
from seis.warnings import DepthClampedWarning, PhaseSkippedWarning

R = 6371000.0
DEG = R * math.pi / 180.0
JAVA = Path(obspy.taup.__file__).parent / "tests" / "data" / "TauP_test_data"
SAME_ARITHMETIC = platform.machine().lower() in ("x86_64", "amd64")
TIME_TOL = 1e-6 if SAME_ARITHMETIC else 1e-3
DEPTH_TOL = 1e-6 if SAME_ARITHMETIC else 1e-2
DIST_TOL = 1e-9 if SAME_ARITHMETIC else 1e-4
RAY_PARAM_RTOL = 1e-10 if SAME_ARITHMETIC else 1e-4
FIELDS = ("p", "time", "dist", "depth")
TOLS = dict(zip(FIELDS, (None, TIME_TOL, DIST_TOL, DEPTH_TOL), strict=True))
CRUST = velocity.layered_model(
    [0.0, 20000.0, 35000.0], [5800.0, 6500.0, 8040.0], [3360.0, 3750.0, 4470.0]
)
MODEL = _taup.Model.builtin("iasp91")

#: Phases with every kind of branch and leg.
PHASES = [
    "P",
    "S",
    "PcP",
    "ScS",
    "PKP",
    "PKIKP",
    "PKiKP",
    "SKS",
    "pP",
    "sS",
    "Pdiff",
    "Sdiff",
    "Pn",
    "Sn",
    "PP",
    "SS",
    "PKKP",
    "SKKS",
    "Pg",
    "Sg",
    "p",
    "s",
    "4kmps",
    "PcS",
    "SKiKP",
    "P410s",
    "Pv410P",
    "P^410P",
    "PKIKKIKP",
    "PKJKP",
    "pPdiff",
    "PvmP",
]


def _quiet(f, *args, **kwargs):
    """ObsPy's call without its prints and warnings."""
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def _turns(points) -> int:
    """The number of turning points (deepest points of a leg) of a ray."""
    d = points["depth"]
    return int(np.count_nonzero((d[1:-1] > d[:-2]) & (d[1:-1] >= d[2:])))


def _matched(ours, theirs, where):
    """The points (`TIME_DIST` arrays) of ObsPy and seis of the same depths
    (to 0.01 km), in order: the ends and all others but at most two of
    each per turning point of the ray (a turning point another arithmetic
    puts on the other side of a layer's edge, on every leg)."""
    match = difflib.SequenceMatcher(
        None,
        np.round(ours["depth"], 2).tolist(),
        np.round(theirs["depth"], 2).tolist(),
        autojunk=False,
    )
    pairs = [
        (i + k, j + k)
        for i, j, size in match.get_matching_blocks()
        for k in range(size)
    ]
    i, j = (list(x) for x in zip(*pairs, strict=True))
    assert i[0] == j[0] == 0 and (i[-1], j[-1]) == (len(ours) - 1, len(theirs) - 1)
    spare = 2 * max(_turns(ours), _turns(theirs), 1)
    left = (len(ours) - len(i), len(theirs) - len(j))
    assert max(left) <= spare, (
        f"{where}: {left} points left over, more than {spare}; depths "
        f"{np.round(ours['depth'], 2).tolist()} and "
        f"{np.round(theirs['depth'], 2).tolist()}"
    )
    return ours[i], theirs[j]


def _assert_points(ours, theirs, where):
    """Points (`TIME_DIST` arrays) of ObsPy and seis agree."""
    if not SAME_ARITHMETIC and ours.shape != theirs.shape:
        ours, theirs = _matched(ours, theirs, where)
    assert ours.shape == theirs.shape, where
    np.testing.assert_allclose(
        ours["p"], theirs["p"], rtol=RAY_PARAM_RTOL, err_msg=where
    )
    for name in FIELDS[1:]:
        np.testing.assert_allclose(
            ours[name], theirs[name], rtol=0, atol=TOLS[name], err_msg=where
        )


def test_matched_points(models):
    """`_matched` (the comparison on other machines) pairs the points of a
    path with two points more or less per turning point and refuses
    more."""
    path = models["iasp91"].get_ray_paths(10.0, 60.0, ["P"])[0].path
    assert _turns(path) == 1
    ours, theirs = _matched(path, np.delete(path, 7), "")
    assert len(ours) == len(theirs) == len(path) - 1
    _assert_points(ours, theirs, "")
    with pytest.raises(AssertionError, match="more than 2"):
        _matched(path, np.delete(path, [3, 7, 9]), "")
    with pytest.raises(AssertionError):
        _matched(path, path[1:], "")
    # PP turns twice: two points less on each leg pass, five fail
    pierce = models["ak135"].get_pierce_points(70.5, 126.35, ["PP"])[0].pierce
    assert _turns(pierce) == 2
    legs = np.flatnonzero(pierce["depth"] == pierce["depth"].max())
    fewer = np.delete(pierce, [legs[0] - 1, legs[0] + 1, legs[1] - 1, legs[1] + 1])
    assert len(_matched(fewer, pierce, "")[0]) == len(pierce) - 4
    with pytest.raises(AssertionError, match="more than 4"):
        _matched(np.delete(fewer, 1), pierce, "")


def _cases(seed, n):
    """Random (model, source depth, receiver depth, distance, phases,
    added depths) of ObsPy's comparisons. Pierce points of phases named
    with a depth are left out (deviation 15)."""
    rng = np.random.default_rng(seed)
    for case in range(n):
        name = ("iasp91", "ak135", "prem")[case % 3]
        sd = float((0.0, rng.uniform(0, 700), rng.uniform(0, 40))[case % 3])
        rd = float(rng.uniform(0, 30)) if case % 4 == 0 else 0.0
        dist = float(rng.uniform(0, 180))
        phases = [str(x) for x in rng.choice(PHASES, size=4, replace=False)]
        add = ([], [410.0], [35.5, 210.0], [660.0, 2500.0])[case % 4]
        yield name, sd, rd, dist, phases, add


@pytest.fixture(scope="module")
def obspy_models():
    return {n: obspy.taup.TauPyModel(n) for n in ("iasp91", "ak135", "prem")}


@pytest.fixture(scope="module")
def models():
    return {n: TauPyModel(n) for n in ("iasp91", "ak135", "prem")}


# ---------------------------------------------------------------- ObsPy


@pytest.mark.filterwarnings("ignore::seis.warnings.PhaseSkippedWarning")
def _checked(problems: list, check, *args):
    """Run ``check(*args)``, adding the message of its AssertionError to
    ``problems`` (so a comparison reports every case that differs)."""
    try:
        check(*args)
    except AssertionError as e:
        problems.append(str(e))


def test_obspy_random_paths(obspy_models, models):
    compared, problems = 0, []
    for name, sd, rd, dist, phases, _ in _cases(1, 60):
        theirs = _quiet(obspy_models[name].get_ray_paths, sd, dist, phases, rd)
        ours = models[name].get_ray_paths(sd, dist, phases, rd)
        where = f"{name} {sd} {rd} {dist} {phases}"
        assert [a.name for a in ours] == [a.name for a in theirs], where
        for a, b in zip(ours, theirs, strict=True):
            assert a.purist_name == b.purist_name
            assert a.time == pytest.approx(b.time, abs=TIME_TOL)
            _checked(problems, _assert_points, a.path, b.path, f"{where} {a.name}")
            compared += 1
    assert not problems, "\n\n".join(problems)
    assert compared > 100


@pytest.mark.filterwarnings("ignore::seis.warnings.PhaseSkippedWarning")
def test_obspy_random_pierce_points(obspy_models, models):
    compared = failed = 0
    problems = []
    for name, sd, rd, dist, phases, add in _cases(2, 60):
        phases = [p for p in phases if not any(c.isdigit() for c in p)] or ["P"]
        where = f"{name} {sd} {rd} {dist} {phases} {add}"
        ours = models[name].get_pierce_points(sd, dist, phases, rd, add)
        try:
            theirs = _quiet(
                obspy_models[name].get_pierce_points, sd, dist, phases, rd, add
            )
        except AttributeError:
            # deviation 16: ObsPy fails at S legs turning between added depths
            assert len(add) == 2 and len(ours) > 0, where
            failed += 1
            continue
        assert [a.name for a in ours] == [a.name for a in theirs], where
        for a, b in zip(ours, theirs, strict=True):
            _checked(problems, _assert_points, a.pierce, b.pierce, f"{where} {a.name}")
            compared += 1
    assert not problems, "\n\n".join(problems)
    assert compared > 100 and failed < 15


def test_obspy_pierce_add_depth(models):
    """ObsPy's ``test_pierce_add_depth``."""
    pierce = models["iasp91"].get_pierce_points(
        300.0, 50.0, ["PcP"], add_depth=[1000.0]
    )
    pierce = pierce[0].pierce
    assert pierce[3]["depth"] == 1000.0
    assert abs(pierce[3]["dist"] - 0.051) < 2e-3


def test_pierce_points_step_back_as_obspy(obspy_models, models):
    """Pierce points are interpolated between the model's sampled rays, so
    near a turn just below an extra depth they can step back a little, as
    in ObsPy: SKKP at 85.16 degrees from 800 km with extra depths in the
    inner and outer core (found by the ``pierce_points`` fuzz target) has
    two more arrivals in both, one stepping back 0.03 degrees and 0.08 s
    under the depth at 5067.13 km."""
    extra = [5927.882352941177, 5067.1290150301365]
    args = (800.0, 85.16365300984208, ["SKKP"])
    ours = models["iasp91"].get_pierce_points(*args, add_depth=extra)
    theirs = _quiet(obspy_models["iasp91"].get_pierce_points, *args, add_depth=extra)
    assert len(ours) == len(theirs) == 3
    for a, b in zip(ours, theirs, strict=True):
        _assert_points(a.pierce, b.pierce, a.name)
    back = [np.diff(a.pierce["dist"]).min() for a in ours]
    assert -1e-3 < min(back) < 0 and sum(x < 0 for x in back) == 1


def test_added_depths_are_no_discontinuities(obspy_models, models):
    """Deviation 15: with a pierce depth at 410 km in PREM, P410s still
    converts at PREM's 400 km, as without it and as in TauP Java; ObsPy
    converts at 410 km, and from a source at 405 km at 405 km."""
    args = (104.13, 86.4, ["P410s", "P^410P"], 24.67)
    plain = models["prem"].get_pierce_points(*args)
    ours = models["prem"].get_pierce_points(*args, [410.0])
    theirs = _quiet(obspy_models["prem"].get_pierce_points, *args, [410.0])
    assert [a.purist_name for a in ours] == ["P400.0s", "P^400P"]
    assert [a.purist_name for a in plain] == [a.purist_name for a in ours]
    assert [a.purist_name for a in theirs] == ["P410.0s", "P^410P"]
    for a, b in zip(plain, ours, strict=True):
        assert a.time == pytest.approx(b.time, abs=1e-9) and 410.0 in b.pierce["depth"]
    # nor is a source depth: ObsPy converts P410s from 405 km at 405 km
    ours = models["prem"].get_travel_times(405.0, 60.0, ["P410s"])
    theirs = _quiet(obspy_models["prem"].get_travel_times, 405.0, 60.0, ["P410s"])
    assert ours[0].purist_name == "P400.0s" and theirs[0].purist_name == "P405.0s"


def test_s_legs_between_added_depths(obspy_models, models):
    """Deviation 16: ObsPy raises AttributeError for an S leg turning
    between two added depths."""
    args = (0.0, 61.4, ["S"], 0.0, [1000.0, 2500.0])
    with pytest.raises(AttributeError):
        _quiet(obspy_models["iasp91"].get_pierce_points, *args)
    pierce = models["iasp91"].get_pierce_points(*args)[0].pierce
    assert 1000.0 in pierce["depth"] and pierce["depth"].max() < 2500.0
    # the same points as without the deeper depth, which ObsPy computes
    one = _quiet(obspy_models["iasp91"].get_pierce_points, *args[:-1], [1000.0])
    _assert_points(pierce, one[0].pierce, "S")


# ---------------------------------------------------------------- TauP Java


def _java_blocks(name):
    """TauP Java's output: [(phase, points array), ...]."""
    blocks = []
    for line in (JAVA / name).read_text().splitlines():
        if line.startswith(">"):
            if " at " in line:  # (not a commented-out line)
                blocks.append((line[1:].split()[0], []))
        elif line.strip():
            blocks[-1][1].append([float(x) for x in line.split()])
    return [(phase, np.array(rows)) for phase, rows in blocks]


def test_java_pierce_points_of_ttall(models):
    """ObsPy's ``test_pierce_p_iasp91`` and ``test_vs_java_pierce`` for
    every phase of ``ttall``."""
    expected = defaultdict(list)
    for phase, rows in _java_blocks("java_taup_pierce_h10_deg35_ttall"):
        expected[phase] += [tuple(r) for r in rows]
    actual = defaultdict(list)
    for a in models["iasp91"].get_pierce_points(10.0, 35.0, ["ttall"]):
        for p in a.pierce:
            actual[a.name].append(
                (
                    round(float(np.degrees(p["dist"])), 2),
                    round(float(p["depth"]), 1),
                    round(float(p["time"]), 1),
                )
            )
    assert sorted(actual) == sorted(expected)
    for phase in actual:
        assert sorted(actual[phase]) == sorted(expected[phase]), phase


@pytest.mark.parametrize(
    ("file", "model", "rtol"),
    [
        ("taup_path_-o_stdout_-h_10_-ph_P_-deg_35", "iasp91", 1e-4),
        ("taup_path_-o_stdout_-h_10_-ph_P_-deg_35_-mod_ak135", "ak135", 1e-3),
    ],
)
def test_java_paths(models, file, model, rtol):
    """ObsPy's ``test_single_path_iasp91`` and ``_ak135``, with their
    tolerances."""
    ((_, expected),) = _java_blocks(file)
    (arrival,) = models[model].get_ray_paths(10.0, 35.0, ["P"])
    x = np.linspace(0, 35, 100)
    want = np.interp(x, expected[:, 0], expected[:, 1])
    path = arrival.path
    got = np.interp(
        x, np.round(np.degrees(path["dist"]), 2), np.round(6371 - path["depth"], 2)
    )
    np.testing.assert_allclose(got, want, rtol=rtol, atol=0)


def test_java_geo(models):
    """ObsPy's ``test_single_path_geo_iasp91`` and
    ``test_pierce_p_iasp91_geo``: latitudes and longitudes too."""
    ((_, expected),) = _java_blocks(
        "taup_path_-mod_iasp91_-o_stdout_-h_10_-ph_P_-sta_-45_-60_evt_-80_-60"
    )
    (arrival,) = models["iasp91"].get_ray_paths_geo(
        10.0, -80.0, -60.0, -45.0, -60.0, ["P"]
    )
    path, x = arrival.path, np.linspace(0, 35, 100)
    dist = np.round(np.degrees(path["dist"]), 2)
    for column, values in (
        (1, 6371 - path["depth"]),
        (2, path["lat"]),
        (3, path["lon"]),
    ):
        np.testing.assert_allclose(
            np.interp(x, dist, np.round(values, 2)),
            np.interp(x, expected[:, 0], expected[:, column]),
            rtol=1e-4,
            atol=0,
        )
    ((_, expected),) = _java_blocks(
        "taup_pierce_-mod_isp91_ph_P_-h_10_-evt_-45_-50_-sta_-80_-50"
    )
    (arrival,) = models["iasp91"].get_pierce_points_geo(
        10.0, -45.0, -50.0, -80.0, -50.0, ["P"]
    )
    p = arrival.pierce
    np.testing.assert_almost_equal(expected[:, 0], np.degrees(p["dist"]), 2)
    np.testing.assert_almost_equal(expected[:, 1], p["depth"], 1)
    np.testing.assert_almost_equal(expected[:, 2], p["time"], 1)
    np.testing.assert_almost_equal(expected[:, 3], p["lat"], 1)
    np.testing.assert_almost_equal(expected[:, 4], p["lon"], 1)
    assert arrival.azimuth == pytest.approx(180.0)


# ---------------------------------------------------------------- compat


def test_compat_paths_as_obspy(models, obspy_models):
    ours = models["iasp91"].get_ray_paths(10.0, 35.0, ["P", "S"])
    theirs = obspy_models["iasp91"].get_ray_paths(10.0, 35.0, ["P", "S"])
    for a, b in zip(ours, theirs, strict=True):
        assert a.path.dtype == b.path.dtype and a.pierce is None
        assert a.ray_param == pytest.approx(b.ray_param, rel=RAY_PARAM_RTOL)
        assert str(a) == str(b)
    ours = models["iasp91"].get_pierce_points(10.0, 35.0, ["P"])
    assert ours[0].pierce.dtype == theirs[0].path.dtype and ours[0].path is None
    assert len(models["iasp91"].get_ray_paths(10.0, 35.0, [])) == 0
    # a phase name is a list of one
    assert len(models["iasp91"].get_pierce_points(10.0, 35.0, "P")) == 1
    with pytest.warns(PhaseSkippedWarning, match="Pb"):
        assert len(models["iasp91"].get_ray_paths(10.0, 10.0, ["Pb", "P"])) == 1
    with pytest.raises(NotImplementedError, match="ray_param_tol"):
        models["iasp91"].get_ray_paths(10.0, 35.0, ray_param_tol=0.1)
    with pytest.raises(ValueError, match="distance_in_degree"):
        models["iasp91"].get_ray_paths(10.0)
    with pytest.raises(ValueError, match="extra depth"):
        models["iasp91"].get_pierce_points(10.0, 35.0, add_depth=[-5.0])
    # add_depth None is none (as ObsPy)
    none = models["iasp91"].get_pierce_points(10.0, 35.0, ["P"], add_depth=None)
    np.testing.assert_array_equal(none[0].pierce, ours[0].pierce)
    assert none[0].path is None
    geo_none = models["iasp91"].get_pierce_points_geo(
        10.0, 0.0, 0.0, 0.0, 35.0, ["P"], add_depth=None
    )
    np.testing.assert_array_equal(geo_none[0].pierce["dist"], ours[0].pierce["dist"])


def _arc_degrees(lat, lon, lat2, lon2):
    return geo.distance(lat, lon, lat2, lon2) / geo.EARTH_RADIUS * 180 / np.pi


def _bearing(path):
    """The azimuth (degrees, [0, 360)) of a path's point 10 degrees from
    its source, seen from there (the initial bearing on a sphere)."""
    i = np.searchsorted(path["dist"], np.radians(10.0))
    p1, p2 = np.radians(path["lat"][0]), np.radians(path["lat"][i])
    dl = np.radians(path["lon"][i] - path["lon"][0])
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return math.degrees(math.atan2(y, x)) % 360


@pytest.mark.parametrize("resample", [False, True])
def test_compat_geo(models, resample):
    """Points lie on the great circle through the source and receiver, at
    their distance from the source (the long way round for a ray that
    leaves away from the receiver), and paths end at the receiver; the
    azimuth is the direction they leave in. Resampled paths have points at
    most 200 km apart, their values interpolated linearly in distance."""
    src, rcv = (10.0, 20.0), (-30.0, 150.0)
    total = _arc_degrees(*src, *rcv)
    phases = ["PKKP", "SKSSKS", "Sdiff", "P"]
    plain = models["iasp91"].get_ray_paths(300.0, total, phases)
    arrivals = models["iasp91"].get_ray_paths_geo(300.0, *src, *rcv, phases, resample)
    flipped = grown = 0
    for a, b in zip(arrivals, plain, strict=True):
        path = a.path
        folded = np.degrees(path["dist"]) % 360
        np.testing.assert_allclose(
            _arc_degrees(*src, path["lat"], path["lon"]),
            np.minimum(folded, 360 - folded),
            atol=1e-7,
        )
        assert _arc_degrees(*rcv, path["lat"][-1], path["lon"][-1]) < 1e-3
        flipped += a.purist_distance % 360 > 180
        assert (_bearing(path) - a.azimuth % 360 + 180) % 360 - 180 == pytest.approx(
            0, abs=1e-9
        )
        # (the distance of the plain call is the haversine's, within 1e-13)
        kept = np.searchsorted(path["dist"], b.path["dist"] - 1e-12)
        np.testing.assert_allclose(path["dist"][kept], b.path["dist"], atol=1e-12)
        if resample:
            radii = 6371 - path["depth"]
            gaps = np.sqrt(radii[1:] * radii[:-1]) * np.diff(path["dist"])
            assert gaps.max() <= 200.0 + 1e-9
            grown += len(path) > len(b.path)
            for name in ("time", "depth"):
                np.testing.assert_allclose(
                    np.interp(path["dist"], b.path["dist"], b.path[name]),
                    path[name],
                    atol=1e-6,  # (s, km: rounding where points share a distance)
                )
        else:
            for name in FIELDS:
                np.testing.assert_allclose(path[name], b.path[name], rtol=1e-12)
    assert flipped and grown == (2 if resample else 0)  # (Sdiff, the long SKSSKS)
    # pierce points are never resampled (as ObsPy)
    a = models["iasp91"].get_pierce_points_geo(10.0, *src, *rcv, ["PKIKP"], True)[0]
    b = models["iasp91"].get_pierce_points(10.0, total, ["PKIKP"])[0]
    np.testing.assert_allclose(a.pierce["dist"], b.pierce["dist"], rtol=1e-12)


def test_compat_geo_same_and_antipodal_points(models):
    """Every great circle joins two points that are the same or antipodal
    (within roundoff): the rays go south from the same point and north to
    the antipode (as GeographicLib's on a sphere, which ObsPy uses), with
    that azimuth, and an antipode is 180 degrees away (one PP)."""
    m = models["iasp91"]
    for rcv in ((0.0, 180.0), (0.0, -180.0)):
        (a,) = m.get_ray_paths_geo(10.0, 0.0, 0.0, *rcv, ["PP"])
        assert a.azimuth == 0.0 and a.distance == 180.0
        assert np.all(np.diff(a.path["lat"][a.path["dist"] < np.pi / 2]) >= 0)
        # (over the north pole: longitude 0, then 180)
        lon = np.abs(a.path["lon"])
        assert a.path["lat"].max() > 80.0 and np.all(np.minimum(lon, 180 - lon) < 1e-9)
        assert _arc_degrees(*rcv, a.path["lat"][-1], a.path["lon"][-1]) < 1e-6
    lat, lon = 39.95404782028901, -119.94350299568512
    for rcv in ((-lat, lon + 180.0), (-lat, lon - 180.0)):
        (a,) = m.get_pierce_points_geo(10.0, lat, lon, *rcv, ["PP"])
        assert a.azimuth == pytest.approx(0.0, abs=1e-12) and a.distance == 180.0
    (a,) = m.get_ray_paths_geo(10.0, 10.0, 20.0, 10.0, 20.0, ["PcP"])
    assert a.azimuth == 180.0 and a.distance == 0.0
    arrivals = m.get_ray_paths_geo(10.0, 10.0, 20.0, 10.0, 20.0, ["PKIKKIKP"])
    assert len(arrivals) > 1
    for a in arrivals:
        south = a.purist_distance % 360 <= 180
        assert a.azimuth == (180.0 if south else 0.0)
        first = a.path["lat"][np.flatnonzero(a.path["dist"] > 0.01)[0]]
        assert (first < 10.0) == south


# ---------------------------------------------------------------- arrays


def test_arrays_in_si_units(models):
    """The arrays are the compat points in SI units: m along the surface,
    m deep, s/m."""
    r = taup.ray_paths_arrays([10000.0, 300000.0], 35 * DEG, phases=["P", "S"])
    assert list(r) == [
        "index",
        "arrival",
        "phase",
        "purist_name",
        "ray_parameter",
        "point_distance",
        "point_depth",
        "point_time",
    ]
    assert r["index"].dtype == r["arrival"].dtype == np.int64
    assert pd.array(r["phase"], dtype="str").dtype == "str"
    assert r["arrival"].tolist() == sorted(r["arrival"].tolist())
    assert np.unique(r["arrival"]).tolist() == [0, 1, 2, 3]
    for arrival in range(4):
        rows = r["arrival"] == arrival
        k = int(r["index"][rows][0])
        a = models["iasp91"].get_ray_paths((10.0, 300.0)[k], 35.0, ["P", "S"])
        a = a[arrival - 2 * k]
        assert r["phase"][np.flatnonzero(rows)[0]].as_py() == a.name
        np.testing.assert_allclose(
            r["point_distance"][rows], a.path["dist"] * R, rtol=1e-15
        )
        np.testing.assert_allclose(
            r["point_depth"][rows], a.path["depth"] * 1000.0, rtol=1e-15
        )
        np.testing.assert_array_equal(r["point_time"][rows], a.path["time"])
        assert r["ray_parameter"][rows] == pytest.approx(a.ray_param / R)
        # the source and receiver depths are exact
        assert (
            r["point_depth"][rows][0] == (10000.0, 300000.0)[k]
            and r["point_depth"][rows][-1] == 0
        )
    p = taup.pierce_points_arrays(
        10000.0,
        35 * DEG,
        receiver_depth=1234.5,
        phases="P",
        extra_depths=[300000.0, 5000.0],
    )
    assert list(p) == list(r)
    assert np.count_nonzero(p["point_depth"] == 300000.0) == 2
    assert np.count_nonzero(p["point_depth"] == 5000.0) == 1  # (only on the way up)
    assert p["point_depth"][-1] == 1234.5
    a = models["iasp91"].get_pierce_points(10.0, 35.0, ["P"], 1.2345, [300.0, 5.0])
    np.testing.assert_allclose(p["point_distance"], a[0].pierce["dist"] * R, rtol=1e-15)
    # no extra depths: the model's discontinuities only
    q = taup.pierce_points_arrays(10000.0, 35 * DEG, phases="P")
    assert (
        300000.0 not in q["point_depth"]
        and len(q["point_depth"]) == len(p["point_depth"]) - 3
    )


def test_arrays_errors_and_warnings():
    with pytest.raises(ValueError, match="phase"):
        taup.ray_paths_arrays(0.0, 1e6, phases="Xyz")
    with pytest.raises(ValueError, match="broadcast"):
        taup.ray_paths_arrays([0.0, 1.0], [1e6, 2e6, 3e6])
    with pytest.raises(ValueError, match="extra_depths: must be finite"):
        taup.pierce_points_arrays(0.0, 1e6, extra_depths=[np.nan])
    with pytest.raises(ValueError, match=r"extra_depths\[1\]"):
        taup.pierce_points_arrays(0.0, 1e6, extra_depths=[1.0, -1.0])
    with pytest.raises(ValueError, match="extra_depths"):
        taup.pierce_points_arrays(0.0, 1e6, extra_depths=[R])
    with pytest.raises(ValueError, match="1D"):
        taup.pierce_points_arrays(0.0, 1e6, extra_depths=np.zeros((2, 2)))
    with pytest.warns(PhaseSkippedWarning, match="Pb"):
        r = taup.ray_paths_arrays(10000.0, 10 * DEG, phases=["Pb", "P"])
    assert set(r["phase"].to_pylist()) == {"P"}
    with pytest.warns(PhaseSkippedWarning, match="Pb"):
        taup.pierce_points_arrays(10000.0, 10 * DEG, phases=["Pb", "P"])
    # no queries: no points
    empty = taup.pierce_points_arrays([], [], phases="P", extra_depths=1000.0)
    assert len(empty["point_depth"]) == 0 and len(empty["phase"]) == 0


def test_paths_of_user_models():
    r = taup.ray_paths_arrays(
        5000.0, 100000.0, phases=["p", "P", "s"], velocity_model=CRUST
    )
    assert set(r["phase"].to_pylist()) == {"p", "P", "s"}
    assert r["point_depth"].max() < 6371000.0 and r[
        "point_distance"
    ].max() == pytest.approx(100000.0)


# ---------------------------------------------------------------- catalogs


def _origin(catalog):
    return core.select.reference_origins(core.to_tables(catalog)).iloc[0]


def test_ray_paths_of_a_catalog(synthetic):
    cat = synthetic.catalog[:2]
    df = taup.ray_paths(cat, synthetic.inventory, CRUST, phases=["p", "P", "s"])
    assert list(df.columns) == [
        "event_id",
        "network",
        "station",
        "arrival",
        "phase",
        "purist_name",
        "ray_parameter",
        "point_distance",
        "point_depth",
        "point_latitude",
        "point_longitude",
        "point_time",
        "point_travel_time",
    ]
    assert df["point_time"].dtype == "datetime64[ns]" and df["phase"].dtype == "str"
    tt = taup.travel_times(cat, synthetic.inventory, CRUST, phases=["p", "P", "s"])
    assert df["arrival"].nunique() == len(tt) and df["arrival"].is_monotonic_increasing
    chans = core.station_table(synthetic.inventory).set_index("station")
    origins = core.select.reference_origins(core.to_tables(cat)).set_index("event_id")
    for (event, station, _), rows in df.groupby(["event_id", "station", "arrival"]):
        o, s = origins.loc[event], chans.loc[station]
        first, last = rows.iloc[0], rows.iloc[-1]
        assert (first["point_latitude"], first["point_longitude"]) == pytest.approx(
            (o["latitude"], o["longitude"])
        )
        assert (last["point_latitude"], last["point_longitude"]) == pytest.approx(
            (s["latitude"], s["longitude"]), abs=1e-6
        )
        # the station's elevation is the model's top (datum None)
        assert (
            first["point_depth"] == o["depth"]
            and last["point_depth"] == -s["elevation"] + 0.0
        )
        assert rows["point_time"].iloc[0] == o["time"]
        assert np.all(np.diff(rows["point_travel_time"]) >= 0)
    # each pair is ray_paths_arrays' path, with the depths below sea level
    rows = df[df["arrival"] == 0]
    row = tt.iloc[0]
    assert (row["event_id"], row["station"]) == (
        rows["event_id"].iloc[0],
        rows["station"].iloc[0],
    )
    s, o = chans.loc[row["station"]], origins.loc[row["event_id"]]
    r = taup.ray_paths_arrays(
        o["depth"] + s["elevation"],
        row["distance"],
        phases=row["phase"],
        velocity_model=CRUST,
    )
    np.testing.assert_allclose(
        r["point_depth"][1:-1] - s["elevation"], rows["point_depth"].iloc[1:-1]
    )
    np.testing.assert_array_equal(r["point_time"], rows["point_travel_time"])
    np.testing.assert_array_equal(r["point_distance"], rows["point_distance"])


def _stations(synthetic, **columns):
    """The first two stations of the synthetic inventory, as a channel table
    with ``columns`` (one value per station) replaced."""
    chans = core.channel_table(synthetic.inventory)
    names = chans["station"].unique()[:2]
    chans = chans[chans["station"].isin(names)].reset_index(drop=True)
    for name, values in columns.items():
        chans[name] = chans["station"].map(dict(zip(names, values, strict=True)))
    return chans


def test_catalog_depths_below_sea_level(synthetic):
    """Depths are below sea level whatever the model's top: the source's
    and receiver's exactly, the others the model's depth less the top's
    height; the extra depths of pierce points are below sea level too."""
    cat = synthetic.catalog[:1]
    o = _origin(cat)
    chans = _stations(synthetic, elevation=[1000.0, -3000.0], depth=[0.0, 200.0])
    for datum in (None, 1500.0):
        df = taup.ray_paths(cat, chans, CRUST, phases="p", datum=datum)
        assert set(df["station"]) == {"S000", "S001"}
        tops = {"S000": 1000.0, "S001": -3000.0} if datum is None else None
        for station, rows in df.groupby("station"):
            top = tops[station] if tops else datum
            height = {"S000": 1000.0, "S001": -3200.0}[station]
            assert rows["point_depth"].iloc[0] == o["depth"]
            assert rows["point_depth"].iloc[-1] == -height
            r = taup.ray_paths_arrays(
                o["depth"] + top,
                _distance(cat, chans, station),
                receiver_depth=top - height,
                phases="p",
                velocity_model=CRUST,
            )
            np.testing.assert_allclose(
                rows["point_depth"].iloc[1:-1], r["point_depth"][1:-1] - top
            )
        p = taup.pierce_points(
            cat, chans, CRUST, phases="p", datum=datum, extra_depths=[-500.0, 4000.0]
        )
        assert set(p["station"]) == {"S000", "S001"}
        for station, rows in p.groupby("station"):
            # 500 m above sea level is above the ocean-bottom station's
            # model when the model's top is there (datum None), and above
            # its receiver otherwise: no ray of it crosses that depth
            crossed = station == "S000"
            assert (-500.0 in rows["point_depth"].to_numpy()) == crossed
            assert 4000.0 in rows["point_depth"].to_numpy()
    with pytest.raises(ValueError, match="below the model's centre"):
        taup.pierce_points(cat, chans, CRUST, phases="p", extra_depths=[6.4e6])
    with pytest.raises(ValueError, match="extra_depths: must be finite"):
        taup.pierce_points(cat, chans, CRUST, phases="p", extra_depths=[np.inf])


def _distance(cat, chans, station):
    tt = taup.travel_times(cat, chans, CRUST, phases="p")
    return tt[tt["station"] == station]["distance"].iloc[0]


def test_catalog_paths_on_the_great_circle(synthetic):
    """A ray that leaves away from the station (purist distance over 180
    degrees) goes the long way round; a station at the epicentre has rays
    straight down and up."""
    cat = synthetic.catalog[:1]
    o = _origin(cat)
    lat = o["latitude"] - 150.0 if o["latitude"] > 0 else o["latitude"] + 150.0
    chans = _stations(
        synthetic, latitude=[lat, o["latitude"]], longitude=[o["longitude"]] * 2
    )
    df = taup.ray_paths(cat, chans, phases=["SKKS", "PKIKP", "PcP"])
    far = df[df["station"] == "S000"]
    for _, rows in far.groupby("arrival"):
        lat, lon = rows["point_latitude"].to_numpy(), rows["point_longitude"].to_numpy()
        arc = _arc_degrees(o["latitude"], o["longitude"], lat, lon)
        folded = np.degrees(rows["point_distance"].to_numpy() / R) % 360
        np.testing.assert_allclose(arc, np.minimum(folded, 360 - folded), atol=1e-7)
        s = chans.iloc[0]
        assert _arc_degrees(s["latitude"], s["longitude"], lat[-1], lon[-1]) < 1e-3
    assert (far["point_distance"] / DEG).max() > 180
    near = df[df["station"] == "S001"]
    assert len(near) and np.allclose(near["point_latitude"], o["latitude"])


def test_catalog_edge_cases(synthetic):
    import obspy as _obspy

    empty = _obspy.Catalog()
    for f in (taup.ray_paths, taup.pierce_points):
        df = f(empty, synthetic.inventory, CRUST, phases="p")
        assert len(df) == 0 and "point_travel_time" in df.columns
    # a source above the model's top is moved down to it, and its depth is
    # the top's
    ev = synthetic.catalog[0]
    up = ev.replace(
        origins=[ev.origins[0].replace(depth=-5000.0)], preferred_origin_id=None
    )
    chans = _stations(synthetic, elevation=[100.0, 100.0])
    with pytest.warns(DepthClampedWarning, match="1 event"):
        df = taup.pierce_points(_obspy.Catalog([up]), chans, CRUST, phases="P")
    assert set(df["station"]) == {"S000", "S001"}
    assert (df.groupby("arrival")["point_depth"].first() == -100.0).all()
    # skipped phases warn once, whatever the groups
    chans = _stations(synthetic, elevation=[100.0, -100.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        taup.pierce_points(synthetic.catalog[:1], chans, CRUST, phases=["p", "Pb"])
    skipped = [w for w in caught if issubclass(w.category, PhaseSkippedWarning)]
    assert len(skipped) == 1 and "Pb" in str(skipped[0].message)
    with pytest.warns(PhaseSkippedWarning, match="Pb"):
        taup.ray_paths(synthetic.catalog[:1], chans, CRUST, phases=["p", "Pb"])


def test_catalog_antipodes(synthetic):
    """A station at the antipode (within roundoff) is 180 degrees away: one
    PP, along the meridian to the north."""
    cat = synthetic.catalog[:1]
    o = _origin(cat)
    lat, lon = -o["latitude"], o["longitude"]
    chans = _stations(synthetic, latitude=[lat, lat], longitude=[lon + 180, lon - 180])
    for f in (taup.ray_paths, taup.pierce_points):
        df = f(cat, chans, phases="PP")
        assert df.groupby("station")["arrival"].nunique().to_dict() == {
            "S000": 1,
            "S001": 1,
        }
        assert df.groupby("arrival")["point_latitude"].max().gt(80.0).all()
        assert df["point_distance"].iloc[-1] == pytest.approx(math.pi * R, rel=1e-9)


def test_catalog_pierce_points_share_the_limit(synthetic, monkeypatch):
    """The calls of `pierce_points()` (one per height of the model's top)
    share ``LIMITS["max_points"]``: each is given the points made before."""
    calls = []

    class Recording:
        def __init__(self, model):
            self.model = model
            self.radius = model.radius

        def pierce_points(self, *args, points_before):
            calls.append(points_before)
            out = self.model.pierce_points(*args, points_before=points_before)
            calls.append(len(out["point_depth"]))
            return out

    real = taup.core._model
    monkeypatch.setattr(taup.core, "_model", lambda m: Recording(real(m)))
    chans = _stations(synthetic, elevation=[100.0, -100.0])
    taup.pierce_points(synthetic.catalog[:1], chans, CRUST, phases="p")
    assert len(calls) == 4 and calls[0] == 0 and calls[2] == calls[1] > 0
    sd, d, rd = np.array([10000.0]), np.array([3e6]), np.zeros(1)
    limit = taup.LIMITS["max_points"]
    with pytest.raises(ValueError, match=f"more than {limit} points"):
        MODEL.pierce_points(sd, d, rd, ["P"], np.empty(0), points_before=limit - 5)
    ok = MODEL.pierce_points(sd, d, rd, ["P"], np.empty(0), points_before=limit - 50)
    assert len(ok["point_depth"]) <= 50


def test_nearly_equal_depths_are_one(synthetic):
    """Source, receiver and extra depths within 1 mm of each other are one
    depth of the model (TauP fails on them: "TauBranch not compatible with
    slowness sampling"); the point there has the first of them (the
    source's, the receiver's, then the extra depths in order)."""
    r = taup.travel_times_arrays(1000.0000001, 3e6, receiver_depth=1000.0, phases="P")
    s = taup.travel_times_arrays(1000.0000001, 3e6, receiver_depth=1000.0000001)
    assert r["time"][0] == s["time"][0]
    p = taup.pierce_points_arrays(
        0.0, 3e6, phases="P", extra_depths=[1000.0, 1000.0000001, 1000.0005]
    )
    q = taup.pierce_points_arrays(0.0, 3e6, phases="P", extra_depths=[1000.0])
    for k in p:
        np.testing.assert_array_equal(np.asarray(p[k]), np.asarray(q[k]))
    p = taup.pierce_points_arrays(
        10000.0,
        3e6,
        receiver_depth=5000.0,
        phases="P",
        extra_depths=[10000.0001, 4999.9999],
    )
    assert 10000.0001 not in p["point_depth"] and 4999.9999 not in p["point_depth"]
    assert p["point_depth"][0] == 10000.0 and p["point_depth"][-1] == 5000.0
    # a station at 100.1 m with its sensor 0.2 m down, and a pierce depth
    # of 99.9 m above sea level: one depth (0.2 m in the model, within
    # roundoff), the receiver's
    chans = _stations(synthetic, elevation=[100.1, 100.1], depth=[0.2, 0.2])
    df = taup.pierce_points(synthetic.catalog[:1], chans, CRUST, extra_depths=[-99.9])
    ends = df.groupby("arrival")["point_depth"].last()
    assert len(ends) and (ends == 0.0 - (100.1 - 0.2)).all()
    with pytest.raises(ValueError, match="extra_depths: must be at most 64, got 65"):
        taup.pierce_points_arrays(0.0, 3e6, extra_depths=np.arange(65) * 1000.0)
    assert taup.LIMITS["max_extra_depths"] == 64


def test_depths_near_a_discontinuity_are_on_it():
    """Source, receiver and extra depths within 1 mm of a discontinuity
    (iasp91's at 210 km) are on it: the three functions find the same
    arrivals, with no warning (ObsPy fails on a source at 209.999999 km,
    and loses P and pP from one at 210.0000005 km, and P's pierce points
    with an extra depth there), and the points there keep the depths asked
    for."""
    names = ["P", "pP", "S"]
    for source, distance in ((209999.999, 50 * DEG), (210000.0005, 78.6 * DEG)):
        tt = taup.travel_times_arrays(source, distance, phases=names)
        on = taup.travel_times_arrays(210000.0, distance, phases=names)
        np.testing.assert_array_equal(tt["time"], on["time"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = taup.ray_paths_arrays(source, distance, phases=names)
            p = taup.pierce_points_arrays(
                source, distance, phases=names, extra_depths=[210000.0005, 35000.0001]
            )
        for out in (r, p):
            first = np.flatnonzero(np.diff(out["arrival"], prepend=-1))
            assert out["phase"].take(first).to_pylist() == tt["phase"].to_pylist()
            assert (out["point_depth"][first] == source).all()
        # (the extra depths are the discontinuity's, kept at the source's
        # depth, and the 35 km discontinuity's, kept at the depth asked for)
        assert 210000.0005 not in p["point_depth"] or source == 210000.0005
        assert 35000.0001 in p["point_depth"] and 35000.0 not in p["point_depth"]
    # a receiver within 1 mm of the discontinuity and of a source 1.2 mm
    # above it is on the discontinuity, not at the source's depth
    at = {
        r: taup.travel_times_arrays(34999.9988, 50 * DEG, receiver_depth=r, phases="P")
        for r in (34999.9995, 35000.0)
    }
    assert at[34999.9995]["incidence_angle"] == at[35000.0]["incidence_angle"]
    p = taup.pierce_points_arrays(
        34999.9988, 50 * DEG, receiver_depth=34999.9995, phases="P"
    )
    assert p["point_depth"][0] == 34999.9988 and p["point_depth"][-1] == 34999.9995
    # an extra depth left out (within 1 mm of the source's) does not take
    # the place of one kept 0.3 mm from it
    p = taup.pierce_points_arrays(
        10000.0, 50 * DEG, phases="P", extra_depths=[10000.0008, 10000.0011]
    )
    assert 10000.0011 in p["point_depth"] and 10000.0008 not in p["point_depth"]
    p = taup.pierce_points_arrays(
        10000.0, 50 * DEG, phases="P", extra_depths=210000.0005
    )
    q = taup.pierce_points_arrays(10000.0, 50 * DEG, phases="P")
    assert np.count_nonzero(p["point_depth"] == 210000.0005) == 2
    assert len(p["point_depth"]) == len(q["point_depth"])


def test_catalog_longitudes_wrap(synthetic):
    """Longitudes are in [-180, 180): a PP to the antipode of (0, 0) runs
    over the north pole and down the meridian at -180 degrees."""
    ev = synthetic.catalog[0]
    at = ev.origins[0].replace(latitude=0.0, longitude=0.0, depth=10000.0)
    cat = obspy.Catalog([ev.replace(origins=[at], preferred_origin_id=None)])
    chans = _stations(synthetic, latitude=[0.0, 10.0], longitude=[180.0, 179.0])
    for f in (taup.ray_paths, taup.pierce_points):
        df = f(cat, chans, phases="PP")
        lon = df["point_longitude"].to_numpy()
        assert ((lon >= -180.0) & (lon < 180.0)).all()
        assert (lon[df["station"] == "S000"] == -180.0).any()


def test_obspy_keywords_name_their_replacement():
    with pytest.raises(TypeError, match="extra_depths, in m"):
        taup.pierce_points_arrays(0.0, 3e6, add_depth=[100.0])
    with pytest.raises(TypeError, match=r"add_depth.*extra_depths"):
        taup.pierce_points(obspy.Catalog(), pd.DataFrame(), add_depth=[100.0])
    with pytest.raises(TypeError, match=r"unexpected keyword argument 'depths'$"):
        taup.pierce_points_arrays(0.0, 3e6, depths=[100.0])


# ---------------------------------------------------------------- binding


def _moved(arr: np.ndarray) -> bool:
    return arr.flags.owndata is False and arr.base is not None


def test_binding_zero_copy():
    sd, d, rd = np.array([10000.0, 50000.0]), np.array([1e6, 3e6]), np.zeros(2)
    extra = np.array([100000.0])
    for out, names in (
        (MODEL.ray_paths(sd, d, rd, ["P", "S"], _debug_input_addresses=True), ()),
        (
            MODEL.pierce_points(sd, d, rd, ["P"], extra, _debug_input_addresses=True),
            ("extra_depths",),
        ),
    ):
        addresses = out["_input_addresses"]
        for name, arr in (
            ("source_depth", sd),
            ("distance", d),
            ("receiver_depth", rd),
        ):
            assert addresses[name] == _common._data_address(arr)
        for name in names:
            assert addresses[name] == _common._data_address(extra)
        for k in (
            "index",
            "arrival",
            "ray_parameter",
            "point_distance",
            "point_depth",
            "point_time",
        ):
            assert _moved(out[k]), k
    assert "_input_addresses" not in MODEL.ray_paths(sd, d, rd, ["P"])
    out = MODEL.paths_taup(10.0, 30.0, 0.0, ["P"], None)
    assert all(_moved(v) for v in out["points"].values()) and _moved(out["starts"])


def test_binding_shape_errors():
    with pytest.raises(ValueError, match="same length"):
        MODEL.ray_paths(np.zeros(2), np.zeros(3), np.zeros(2), ["P"])
    with pytest.raises(ValueError, match="dimension"):
        MODEL.pierce_points(
            np.zeros(2), np.zeros(2), np.zeros(2), ["P"], np.zeros((1, 1))
        )
    with pytest.raises(ValueError, match=r"extra_depths\[0\]: must be"):
        MODEL.pierce_points(
            np.zeros(1), np.zeros(1), np.zeros(1), ["P"], np.array([-1.0])
        )
    with pytest.raises(ValueError, match="extra depth"):
        MODEL.paths_taup(10.0, 30.0, 0.0, ["P"], [7000.0])
    assert taup.LIMITS["max_points"] == 2**21


finite = st.one_of(
    st.floats(-1e7, 1e8), st.sampled_from([np.nan, np.inf, -np.inf, 0.0, 6371000.0])
)


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    n=st.integers(0, 3),
    data=st.data(),
    phases=st.lists(
        st.sampled_from(
            ["P", "S", "PKP", "Pn", "pP", "ScS", "4kmps", "Xx", "P'P'", "Pdiff", ""]
        ),
        min_size=0,
        max_size=3,
    ),
    extra=st.lists(finite, max_size=3),
)
def test_fuzz_paths(n, data, phases, extra):
    """Any shapes and values: ValueError or finite points, never a crash."""
    sd, d, rd = (
        np.array(data.draw(st.lists(finite, min_size=n, max_size=n))) for _ in range(3)
    )
    for call in (
        lambda: MODEL.ray_paths(sd, d, rd, phases),
        lambda: MODEL.pierce_points(sd, d, rd, phases, np.array(extra, dtype=float)),
    ):
        try:
            out = call()
        except ValueError:
            continue
        assert np.all(out["index"] < max(n, 1))
        for k in ("point_distance", "point_depth", "point_time", "ray_parameter"):
            assert np.all(np.isfinite(out[k])), k


def test_thread_count_determinism():
    script = """
import pickle, sys
import numpy as np
from seis._seis import taup
m = taup.Model.builtin("ak135")
sd = np.repeat([0.0, 10e3, 410e3, 660e3], 15)
d = np.tile(np.linspace(0.0, 2.0e7, 15), 4)
r = {}
for name, out in (
    ("paths", m.ray_paths(sd, d, np.zeros(60), ["ttbasic"])),
    ("pierce", m.pierce_points(sd, d, np.zeros(60), ["ttbasic"], np.array([5e5, 2e6]))),
):
    for k, v in out.items():
        r[name + k] = v.to_pylist() if hasattr(v, "to_pylist") else v
sys.stdout.buffer.write(pickle.dumps(r))
"""
    run_with_threads(script, threads=("1", "4", None))
