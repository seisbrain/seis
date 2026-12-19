"""
The rewrite against the original NonLinLoc (``seis.test.reference.nonlinloc``):
locations, travel-time grids and every file the original programs write
(grids, control file, observations, hyp and scatter files), read and
written back by :mod:`seis.locate.nonlinloc`.

The rewrite's travel times come from both of its solvers (Podvin-Lecomte,
the default, and fast marching); the original's from Grid2Time
(Podvin-Lecomte). Caps are the measured values per solver plus a stated
margin; events are excused from a check only by a per-event cause.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from nll_helpers import epicentral_m, is_mapped
from shared import requires_reference, written

from seis.core import grid as G
from seis.core import to_obspy
from seis.examples import make_synthetic
from seis.locate import nonlinloc as nll
from seis.test.reference.nonlinloc import locate as reference_locate

pytestmark = requires_reference("Vel2Grid", "Grid2Time", "NLLoc")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """The original programs on a synthetic dataset; their files are kept."""
    ds = make_synthetic()
    wd = tmp_path_factory.mktemp("nll")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cat = reference_locate(ds.catalog, ds.inventory, ds.model, workdir=wd)
    return ds, cat, wd


def hyp_files(wd: Path) -> list[Path]:
    files = sorted(p for p in (wd / "loc").glob("seis.2*.grid0.loc.hyp"))
    assert len(files) == 6
    return files


#: Measured differences from the original per solver (all six events, on
#: the original's projection and search grid; with Podvin-Lecomte, the
#: original's method, the maximum-likelihood points coincide to 0.06 m):
#: epicentre (km), depth (m), origin time (s), azimuthal gap (deg),
#: minimum distance (deg), RMS (s); ellipsoid axes, depth error and the
#: horizontal covariance (relative); major-axis direction (deg); the
#: normalized ellipse azimuth and ellipsoid rotation (see
#: :func:`test_catalog_locations_match`, :func:`test_catalog_errors_match`)
#: and the latitude/longitude errors (relative, largest and mean |log|).
#: The location values are deterministic; the ellipsoid, covariance and
#: error values come from the pdf samples (random), so they are the largest
#: over ``seed`` 0-9 (and the earlier per-event random streams), not one
#: draw's. They sit within the original's own spread: two runs of the
#: original, whose global random stream is moved on by copies of the events
#: before them, differ by up to (max over 45 pairs of 10 runs) axes 0.11,
#: depth_error 0.075, covariance 0.20, azimuth 12.7, axis 6.3 deg,
#: rotation 19.5, errors 0.123 and errors_mean 0.046 (locations: 0).
MEASURED = {
    "fmm": dict(
        epicentre=0.026,
        depth=32.1,
        time=0.0112,
        gap=0.0519,
        min_distance=2.19e-4,
        rms=0.00647,
        axes=0.0696,
        depth_error=0.0784,
        covariance=0.134,
        axis=6.93,
        azimuth=5.92,
        rotation=7.23,
        errors=0.0838,
        errors_mean=0.0363,
    ),
    "plfd": dict(
        epicentre=5.67e-5,
        depth=16.1,
        time=0.00355,
        gap=1.15e-4,
        min_distance=4.12e-7,
        rms=0.00123,
        axes=0.0989,
        depth_error=0.0842,
        covariance=0.176,
        axis=6.24,
        azimuth=6.83,
        rotation=7.47,
        errors=0.11,
        errors_mean=0.0338,
    ),
}


#: Largest axis direction difference (deg) allowed for any ellipse, however
#: round: half the 90 deg range of an axis direction, so that each event's
#: check can fail (event 5's normalized caps alone allow 45-144 deg).
MAX_TURN = 45.0


def _allowed_turn(solver: str, name: str, ratio: float) -> float:
    """
    Cap (deg) on an axis direction difference at axis ratio ``ratio``: the
    solver's normalized cap over ``ratio**2 - 1`` (the eigenvalue gap,
    Davis-Kahan), at most :data:`MAX_TURN`.
    """
    gap = ratio**2 - 1
    return min(cap(solver, name) / gap, MAX_TURN) if gap > 0 else MAX_TURN


def cap(solver: str, name: str) -> float:
    """
    Measured value plus 50%: the oct-tree samples nearly flat pdfs, and a
    small change of the times moves the sampled cells and with them the
    maximum-likelihood point and the ellipsoid by a sizeable fraction of
    their difference from the original's.
    """
    return 1.5 * MEASURED[solver][name]


@pytest.fixture(scope="module", params=["fmm", "plfd"])
def located(run, request):
    """The rewrite's locations with its own grids of each solver, and with
    ``legacy_nonlinloc``, on the original's search: the projection
    (``TRANS``) and search grid (``LOCGRID``) of the reference run's control
    file, so both sample the same volume from the same initial cells."""
    ds, _, wd = run
    solver = request.param
    inputs = nll.io.read_control_inputs(wd / "nll_P.in")
    same = dict(
        projection=inputs["projection"],
        search_grid=inputs["locate"]["search_grid"],
        solver=solver,
    )
    new = nll.locate(ds.catalog, ds.inventory, ds.model, **same)
    legacy = nll.locate(
        ds.catalog, ds.inventory, ds.model, legacy_nonlinloc=True, **same
    )
    return solver, new, legacy


def test_catalog_locations_match(run, located):
    """``locate`` with its own grids against the original on the same picks,
    every event within the solver's caps (:data:`MEASURED`): oct-tree
    sampling of nearly flat pdfs and the solvers' travel-time differences
    bound the agreement.

    The ellipse azimuth (an axis, modulo 180 deg) of a nearly round ellipse
    is ill-defined: a covariance change ``dC`` turns the major axis by
    about ``|dC| / (a^2 - b^2)`` (Davis-Kahan), so the azimuth difference
    is compared normalized by the eigenvalue gap, times ``r^2 - 1`` for the
    axis ratio ``r`` (the smaller of the two ellipses'), and at most
    :data:`MAX_TURN` (:func:`_allowed_turn`). Measured 0.8-10.7 deg raw at
    ratios 1.11-1.33."""
    _, ref, _ = run
    solver, new, _ = located
    check_locations(ref, new, solver)


def test_control_file_matches_the_original_run_on_it(run):
    """The control file the original ran on, given to ``locate`` as the
    velocity model (its ``LAYER`` statements, constant layers: read without
    loss), locates within the same caps as the model it was written from."""
    ds, ref, wd = run
    control = wd / "nll_P.in"
    inputs = nll.io.read_control_inputs(control)
    model = nll.locate(
        ds.catalog,
        ds.inventory,
        control,
        projection=inputs["projection"],
        search_grid=inputs["locate"]["search_grid"],
    )
    check_locations(ref, model, "plfd")


def check_locations(ref, new, solver: str) -> None:
    """The checks of :func:`test_catalog_locations_match`."""
    for a, b in zip(ref, new, strict=True):
        oa, ob = a.preferred_origin(), b.preferred_origin()
        assert ob.comments[0].text.startswith("NonLinLoc (seis)")
        # (km, as MEASURED)
        dist = epicentral_m(oa.latitude, oa.longitude, ob.latitude, ob.longitude) / 1e3
        assert dist <= cap(solver, "epicentre")
        assert abs(oa.depth - ob.depth) <= cap(solver, "depth")
        assert abs(oa.time - ob.time) <= cap(solver, "time")
        assert len(oa.arrivals) == len(ob.arrivals) == 32
        assert {x.pick_id for x in oa.arrivals} == {x.pick_id for x in ob.arrivals}
        assert ob.quality.used_phase_count == oa.quality.used_phase_count
        assert ob.quality.used_station_count == oa.quality.used_station_count
        qa, qb = oa.quality, ob.quality
        assert abs(qb.azimuthal_gap - qa.azimuthal_gap) <= cap(solver, "gap")
        assert abs(qb.minimum_distance - qa.minimum_distance) <= cap(
            solver, "min_distance"
        )
        assert abs(qb.standard_error - qa.standard_error) <= cap(solver, "rms")
        ea = oa.origin_uncertainty.confidence_ellipsoid
        eb = ob.origin_uncertainty.confidence_ellipsoid
        # (the reference wrapper converts ObsPy's km axes to m)
        for axis in ("semi_major_axis_length", "semi_minor_axis_length"):
            ratio = getattr(eb, axis) / getattr(ea, axis)
            assert abs(ratio - 1) <= cap(solver, "axes"), axis
        depth_error = ob.depth_errors.uncertainty / oa.depth_errors.uncertainty
        assert abs(depth_error - 1) <= cap(solver, "depth_error")
        # horizontal ellipse: its covariance (Frobenius norm) and its
        # azimuth normalized by the axis ratio (above)
        ua, ub = oa.origin_uncertainty, ob.origin_uncertainty
        ca, cb = _horizontal_covariance(ua), _horizontal_covariance(ub)
        cov = np.linalg.norm(cb - ca) / np.linalg.norm(ca)
        assert cov <= cap(solver, "covariance")
        ratio = min(_axis_ratio(ua), _axis_ratio(ub))
        azimuth = _axial(
            ua.azimuth_max_horizontal_uncertainty,
            ub.azimuth_max_horizontal_uncertainty,
        )
        allowed = _allowed_turn(solver, "azimuth", ratio)
        assert azimuth <= allowed, (azimuth, ratio, allowed)
        # major axis direction (an axis)
        assert _axis_angle(ea, eb) <= cap(solver, "axis")


def _axis_ratio(u) -> float:
    return u.max_horizontal_uncertainty / u.min_horizontal_uncertainty


def _horizontal_covariance(u) -> np.ndarray:
    """East-north covariance (m^2) of a QuakeML horizontal ellipse."""
    az = np.radians(u.azimuth_max_horizontal_uncertainty)
    major = np.array([np.sin(az), np.cos(az)])
    minor = np.array([-major[1], major[0]])
    return u.max_horizontal_uncertainty**2 * np.outer(
        major, major
    ) + u.min_horizontal_uncertainty**2 * np.outer(minor, minor)


def _axial(a: float, b: float, period: float = 180.0) -> float:
    d = (a - b) % period
    return min(d, period - d)


def _axis_angle(ea, eb) -> float:
    """Angle (deg) between the major axes of two QuakeML ellipsoids."""

    def axis(e):
        az, pl = np.radians(e.major_axis_azimuth), np.radians(e.major_axis_plunge)
        return np.array([np.cos(pl) * np.sin(az), np.cos(pl) * np.cos(az), np.sin(pl)])

    return math.degrees(math.acos(min(1.0, abs(float(axis(ea) @ axis(eb))))))


def test_catalog_errors_match(run, located):
    """Latitude and longitude errors in degrees against the original's,
    within the solver's caps per event and on average (:data:`MEASURED`).
    obspy's hyp reader divides the longitude error by km per degree without
    cos(latitude), so the original's value is compared with ours times
    cos(latitude).

    The ellipsoid rotation of ``legacy_nonlinloc`` (the original's formula)
    orients the intermediate and minor axes about the major one: normalized
    like the ellipse azimuth by ``d^2 - 1`` for the intermediate-to-minor
    axis ratio ``d``, and at most :data:`MAX_TURN` (event 5, ``d`` 1.03,
    is held to that). Where the major axis is within 5 deg of vertical the
    rotation trades with the azimuth (gimbal lock), and it is not compared
    (two events here, plunge 85.8 and 86.3 deg)."""
    _, ref, _ = run
    solver, new, legacy = located
    logs = []
    checked = 0
    for a, b, c in zip(ref, new, legacy, strict=True):
        oa, ob, oc = a.preferred_origin(), b.preferred_origin(), c.preferred_origin()
        cos = math.cos(math.radians(ob.latitude))
        pairs = [
            (oa.latitude_errors.uncertainty, ob.latitude_errors.uncertainty),
            (oa.longitude_errors.uncertainty, ob.longitude_errors.uncertainty * cos),
        ]
        for x, y in pairs:
            assert abs(y / x - 1) <= cap(solver, "errors")
            logs.append(abs(math.log(y / x)))
        ea = oa.origin_uncertainty.confidence_ellipsoid
        ec = oc.origin_uncertainty.confidence_ellipsoid
        if abs(ea.major_axis_plunge) < 85.0:
            checked += 1
            d = min(
                e.semi_intermediate_axis_length / e.semi_minor_axis_length
                for e in (ea, ec)
            )
            rotation = _axial(ea.major_axis_rotation, ec.major_axis_rotation)
            allowed = _allowed_turn(solver, "rotation", d)
            assert rotation <= allowed, (rotation, d, allowed)
    assert np.mean(logs) <= cap(solver, "errors_mean")
    assert checked == 4


def test_locations_with_the_original_files_match_the_hyp_files(run):
    """``locate_arrays`` on the original's memory-mapped float32 grids,
    observation file and control file finds the original's
    maximum-likelihood hypocenter and origin time (same grids, same oct-tree
    subdivision), and its statistics within the scatter sampling error."""
    _, _, wd = run
    inputs = nll.io.read_control_inputs(wd / "nll_P.in")
    obs = nll.io.read_obs(
        wd / "seis.obs", qual2err=inputs["qual2err"], phase_ids=inputs["phase_ids"]
    )
    grids = [G._read_grid(p) for p in sorted((wd / "time").glob("*.time.hdr"))]
    times = [g["time"].values for g in grids]
    assert len(grids) == 32 and all(map(is_mapped, times))
    assert all(t.dtype == np.float32 and not t.flags.writeable for t in times)
    res = nll.locate_arrays(
        obs["station"],
        obs["phase"],
        obs["time"],
        obs["error"],
        obs["offsets"],
        grids,
        weight=obs["weight"],
        _debug_input_addresses=True,
        **inputs["locate"],
    )
    addresses = res.pop("_input_addresses")
    for i, t in enumerate(times):
        assert addresses[f"grid_times[{i}]"] == t.ctypes.data  # float32
    assert list(res["status"]) == [0] * 6
    for row, path in enumerate(hyp_files(wd)):
        (h,) = nll.io.read_hyp(path)
        v = h["values"]
        assert h["status"] == "LOCATED"
        hypo = res["hypocenter"][row]
        np.testing.assert_allclose(
            hypo, [v["HYPOCENTER.x"], v["HYPOCENTER.y"], v["HYPOCENTER.z"]], atol=1.0
        )
        assert res["origin_time"][row] == pytest.approx(h["origin_time"], abs=1e-3)
        assert res["latitude"][row] == pytest.approx(v["GEOGRAPHIC.Lat"], abs=1e-5)
        assert res["rms"][row] == pytest.approx(v["QUALITY.RMS"], rel=1e-3)
        assert res["used_phase_count"][row] == v["QUALITY.Nphs"]
        sd = np.sqrt([v["STATISTICS.CovXX"], v["STATISTICS.YY"], v["STATISTICS.ZZ"]])
        expect = [v["STATISTICS.ExpectX"], v["STATISTICS.Y"], v["STATISTICS.Z"]]
        assert np.all(np.abs(res["expectation"][row] - expect) <= 0.2 * sd)
        np.testing.assert_allclose(np.diag(res["covariance"][row]), sd**2, rtol=0.3)
        ph = h["phases"]
        sel = res["arrival_event"] == row
        assert sel.sum() == len(ph["station"]) == 32
        # hyp phases are in distance order; match them by station and phase
        picks = res["arrival_pick"][sel]
        keys = [(obs["station"][k], obs["phase"][k]) for k in picks]
        order = [
            keys.index(key) for key in zip(ph["station"], ph["phase"], strict=True)
        ]
        np.testing.assert_allclose(
            res["arrival_residual"][sel][order], ph["residual"], atol=2e-3
        )
        np.testing.assert_allclose(
            res["arrival_distance"][sel][order], ph["distance"], atol=1.0
        )
        dip = res["arrival_takeoff_angle"][sel][order]
        assert np.all(np.isfinite(dip)) and np.all(np.isfinite(ph["takeoff_angle"]))
        np.testing.assert_allclose(dip, ph["takeoff_angle"], atol=0.11)


@pytest.mark.parametrize(
    ("solver", "measured"),
    [
        # largest and mean |dt| / (1 + t), fraction of take-off angles
        # more than 5 deg apart, largest angle difference (deg)
        ("fmm", (3.46e-3, 1.39e-3, 0.0045, 7.53)),
        ("plfd", (3.05e-3, 1.14e-4, 0.0, 2.09)),
    ],
)
def test_travel_times_match_grid2time(run, solver, measured):
    """2D grids of each solver against Grid2Time's at random points of the
    search volume, within the measured values plus 15% (0.2% of the points
    for the angle fraction; angles at layer interfaces differ most, see
    PORTING.md)."""
    ds, _, wd = run
    ref = {
        (g.attrs["station"], g.attrs["phase"]): g
        for g in map(G._read_grid, sorted((wd / "time").glob("*.time.hdr")))
    }
    proj = G.projection_of(next(iter(ref.values())))
    new = nll.travel_time_angle_grids(
        ds.inventory,
        ds.model,
        projection=proj,
        max_distance=130000.0,
        top=-1000.0,
        max_depth=40000.0,
        solver=solver,
    )
    assert set(new) == set(ref)
    rng = np.random.default_rng(0)
    x, y, z = (
        rng.uniform(-40000, 40000, 400),
        rng.uniform(-40000, 40000, 400),
        rng.uniform(0, 30000, 400),
    )
    rel, dangle = [], []
    for key, g in new.items():
        r = ref[key]
        assert g.attrs["source"][0] == pytest.approx(r.attrs["source"][0], abs=1.0)
        a = G.travel_time_and_angles(g, x, y, z)
        b = G.travel_time_and_angles(r, x, y, z)
        assert np.all(np.isfinite(a["time"])) and np.all(np.isfinite(b["time"]))
        rel.append(np.abs(a["time"] - b["time"]) / (1 + b["time"]))
        dangle.append(np.abs(a["takeoff_angle"] - b["takeoff_angle"]))
    rel, dangle = np.concatenate(rel), np.concatenate(dangle)
    assert np.all(np.isfinite(dangle))
    got = (rel.max(), rel.mean(), np.mean(dangle >= 5.0), dangle.max())
    caps = (1.15 * measured[0], 1.15 * measured[1], measured[2] + 0.002)
    caps += (1.15 * measured[3],)
    assert all(g <= c for g, c in zip(got, caps, strict=True)), (got, caps)


def test_grid_files_round_trip(run, tmp_path):
    """Original model, time and angle grids are read (memory-mapped or not)
    and written back byte for byte. Grid2Time writes 2D grids with the
    buffer of its 2-sheet computation grid; the header's single sheet is
    the first half, and only that is written back."""
    _, _, wd = run
    paths = [
        wd / "model" / "layer.P.mod",
        wd / "time" / "layer.S.XX_S003_--.time",
        wd / "time" / "layer.S.XX_S003_--.angle",
    ]
    for path in paths:
        # each grid alone: the time grid without its angles
        g = (
            G._read_grid(path, phase="S")
            if path.suffix == ".time"
            else G._read_grid(path)
        )
        g = g["time"] if isinstance(g, xr.Dataset) else g
        assert is_mapped(g.values)
        h = nll.io.read_grid_header(path.with_name(path.name + ".hdr"))
        assert G._nll_arrays(g)[0].shape == tuple(h["shape"])
        out = G._write_grid(g, tmp_path / path.name)
        written = out.with_name(out.name + ".buf").read_bytes()
        assert len(written) == 4 * g.size
        assert (
            path.with_name(path.name + ".buf").read_bytes()[: len(written)] == written
        )
        assert (
            out.with_name(out.name + ".hdr").read_text()
            == path.with_name(path.name + ".hdr").read_text()
        )
        loaded = G._read_grid(str(path) + ".buf", mmap=False)
        loaded = loaded["time"] if isinstance(loaded, xr.Dataset) else loaded
        assert not is_mapped(loaded.values)
        np.testing.assert_array_equal(loaded.values, g.values)
    model = G._read_grid(paths[0])
    assert model.attrs["grid_type"] == "SLOW_LEN" and "source" not in model.attrs
    angles = G._read_grid(paths[2])
    u = G.unpack_angles(angles)
    az, dip, q = (u[k].values for k in ("azimuth_flag", "dip", "quality"))
    assert np.all((q >= 0) & (q <= 10)) and (q > 0).mean() > 0.9
    # Edge nodes hold NonLinLoc's null angles (azimuth 400, dip 200),
    # unpacked as NaN.
    assert np.all((dip[q > 0] >= 0) & (dip[q > 0] <= 180))
    assert np.all(np.isnan(dip[q == 0])) and np.all(np.isnan(az[q == 0]))
    words = angles.values.view(np.uint32)
    assert np.all(words[q == 0] == (4000 << 16) | (2000 * 16))


def test_control_file_round_trip(run):
    _, _, wd = run
    text = (wd / "nll_P.in").read_text()
    statements = nll.io.read_control(text=text)
    keywords = [k for k, _ in statements]
    assert keywords.count("LAYER") == 4 and keywords.count("GTSRCE") == 16
    assert (
        nll.io.read_control(text=written(nll.io.write_control, statements))
        == statements
    )
    assert dict(statements)["LOCGRID"]["save"] == "SAVE"
    inputs = nll.io.read_control_inputs(str(wd / "nll_P.in"))
    assert inputs["mode"] == "2D" and inputs["angles"] is True
    assert inputs["station_xyz"].shape == (16, 3)


def test_observations_match_the_catalog(run):
    ds, _, wd = run
    obs = nll.io.read_obs(wd / "seis.obs")
    assert list(np.diff(obs["offsets"])) == [32] * 6
    assert obs["public_id"] == [str(i) for i in range(1, 7)]
    picks = sorted(
        (p.time.timestamp, p.phase_hint) for e in ds.catalog for p in e.picks
    )
    got = sorted(zip(obs["time"], obs["phase"], strict=True))
    np.testing.assert_allclose([t for t, _ in got], [t for t, _ in picks], atol=1e-4)
    assert [p for _, p in got] == [p for _, p in picks]


def test_hyp_and_scatter_files(run, tmp_path):
    """Hyp files parse to the reference catalog; scatter files to samples
    whose mean is the hyp expectation; both are written back exactly."""
    _, ref, wd = run
    for event, path in zip(ref, hyp_files(wd), strict=True):
        (h,) = nll.io.read_hyp(text=path.read_text())
        o = event.preferred_origin()
        assert h["values"]["GEOGRAPHIC.Lat"] == pytest.approx(o.latitude, abs=1e-6)
        assert h["values"]["HYPOCENTER.z"] == pytest.approx(o.depth, abs=1.0)
        assert h["origin_time"] == pytest.approx(o.time.timestamp, abs=1e-3)
        assert h["text"]["SIGNATURE"].startswith("seis")
        ph = h["phases"]
        assert len(ph["station"]) == 32 and np.all(np.isfinite(ph["residual"]))
        scat = path.with_suffix(".scat")
        prob_max, samples = nll.io.read_scatter(scat)
        # LOCSEARCH asks for 1000 samples; the oct-tree draws about that many
        assert 900 < len(samples) <= 1000 and np.all(np.isfinite(samples))
        v = h["values"]
        sd = math.sqrt(v["STATISTICS.ZZ"])
        assert samples[:, 2].mean() == pytest.approx(v["STATISTICS.Z"], abs=0.2 * sd)
        nll.io.write_scatter(samples, tmp_path / "x.scat", prob_max=prob_max)
        assert (tmp_path / "x.scat").read_bytes() == scat.read_bytes()
    # The summary file holds every event.
    events = nll.io.read_hyp(wd / "loc" / "seis.sum.grid0.loc.hyp")
    assert len(events) == 6 and all(e["status"] == "LOCATED" for e in events)


def test_both_apply_the_same_uncertainty_rule(tmp_path):
    """
    The original and the rewrite get the same observations: on picks with
    one-sided, two-sided, zero, missing, negative and infinite
    uncertainties, and ones at a confidence level (converted to one
    standard deviation, at a level just below 100 % too), the reference
    wrapper writes exactly the picks and errors the rewrite locates with
    (missing and 0 take the default; an infinite or negative value leaves
    the pick out, as no time does). A pick left out does not place its
    station either: the first event's first two are in an epoch of their
    station at another position.
    """
    from obspy.core.event import Pick, QuantityError

    from seis.core import tables as T
    from seis.core.stations import channel_table
    from seis.locate.nonlinloc._catalog import collect

    ds = make_synthetic(n_events=2, seed=11)
    cat = to_obspy(ds.catalog)
    rules = [
        QuantityError(lower_uncertainty=0.1),
        QuantityError(upper_uncertainty=0.2),
        QuantityError(lower_uncertainty=0.05, upper_uncertainty=0.15),
        QuantityError(uncertainty=-0.1),
        QuantityError(uncertainty=math.inf),
        QuantityError(lower_uncertainty=math.inf),
        QuantityError(uncertainty=0.0),
        QuantityError(),
        QuantityError(uncertainty=0.03),
        QuantityError(uncertainty=0.196, confidence_level=95.0),
        QuantityError(uncertainty=0.196, confidence_level=50.0),
        QuantityError(uncertainty=0.196, confidence_level=99.99999999999999),
        QuantityError(uncertainty=0.0, confidence_level=99.99999999999999),
    ]
    for event in cat:
        for k, pick in enumerate(event.picks):
            pick.time_errors = rules[k % len(rules)].copy()
    here = cat[0].picks[0].waveform_id
    start = min(p.time for e in cat for p in e.picks) - 60
    for error in (-0.1, math.inf):
        cat[0].picks.insert(
            0,
            Pick(
                time=start - 60,
                phase_hint="P",
                waveform_id=here,
                time_errors=QuantityError(uncertainty=error),
            ),
        )
    cat[1].picks.append(Pick(phase_hint="P", waveform_id=here))
    table = channel_table(ds.inventory)
    first = table["station"] == here.station_code
    old = table[first].assign(end_date=start.datetime, latitude=table["latitude"] + 1)
    new = table.assign(start_date=table["start_date"].mask(first, start.datetime))
    stations = pd.concat([old, new])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference_locate(cat, stations, ds.model, workdir=tmp_path)
        port, grids = collect(T.to_tables(cat, need_origin=False), stations, 0.05)
    words = [s.split() for s in (tmp_path / "nll_P.in").read_text().splitlines()]
    placed = {w[1]: float(w[3]) for w in words if w[:1] == ["GTSRCE"]}
    label = port["label"][port["station"] == here.station_code].iloc[0]
    assert placed[label] == pytest.approx(table["latitude"][first].iloc[0], abs=1e-6)
    # Both place the other picked stations alike too (the rewrite's grids
    # also cover the stations without a pick).
    assert placed.keys() == set(port["label"])
    for row in grids.drop_duplicates(["network", "station", "location"]).itertuples():
        key = G.station_label(row.network, row.station, row.location)
        if key in placed:
            assert placed[key] == pytest.approx(row.latitude, abs=1e-6)
    obs = nll.io.read_obs(tmp_path / "seis.obs")
    event = np.repeat(np.arange(len(obs["offsets"]) - 1), np.diff(obs["offsets"]))
    reference = {
        (int(e), s, p): err
        for e, s, p, err in zip(
            event, obs["station"], obs["phase"], obs["error"], strict=True
        )
    }
    rewrite = {
        (int(e), s, p): err
        for e, s, p, err in zip(
            port["event"], port["label"], port["phase"], port["error"], strict=True
        )
    }
    assert reference.keys() == rewrite.keys()
    # rules 3-5 (negative, infinite) leave their picks out
    out = (3, 4, 5)
    n = [len(cat[0].picks) - 2, len(cat[1].picks) - 1]
    skipped = sum(k % len(rules) in out for m in n for k in range(m))
    assert len(rewrite) == sum(n) - skipped > 0
    for key, err in rewrite.items():
        assert reference[key] == pytest.approx(err, rel=1e-3), key
    errors = set(np.round(list(rewrite.values()), 6))
    # 0.196 s at 95 % is 0.100002 s, at 50 % 0.290590 s, at 100 - 1 ulp
    # 0.023720 s
    assert {0.1, 0.2, 0.05, 0.03, 0.100002, 0.29059, 0.02372} <= errors


def test_both_locate_an_event_with_an_unreadable_origin(tmp_path):
    """
    An event whose reference origin is dated 1500 (out of range for the
    event tables) is located by both, with the same picks: only that origin
    is left out of the tables (``need_origin=False``), not the event.
    """
    from obspy import UTCDateTime
    from obspy.core.event import Origin

    from seis.core import tables as T
    from seis.locate.nonlinloc._catalog import collect

    ds = make_synthetic(n_events=2, seed=11)
    cat = to_obspy(ds.catalog)
    given = cat[0].preferred_origin()
    # where the event is, so the oracle's grid keeps its size
    old = Origin(
        time=UTCDateTime(1500, 1, 1),
        latitude=given.latitude,
        longitude=given.longitude,
        depth=given.depth,
    )
    cat[0].origins.append(old)
    cat[0].preferred_origin_id = old.resource_id
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = reference_locate(cat, ds.inventory, ds.model, workdir=tmp_path)
        out = nll.locate(cat, ds.inventory, ds.model)
        port, _ = collect(T.to_tables(cat, need_origin=False), ds.inventory, 0.05)
    for located in (ref, out):
        assert located[0].preferred_origin_id != old.resource_id
        assert located[0].preferred_origin().time.year != 1500
    obs = nll.io.read_obs(tmp_path / "seis.obs")
    assert len(obs["offsets"]) - 1 == len(cat)
    event = np.repeat(np.arange(len(cat)), np.diff(obs["offsets"]))
    reference = set(zip(event.tolist(), obs["station"], obs["phase"], strict=True))
    rewrite = set(
        zip(port["event"].tolist(), port["label"], port["phase"], strict=True)
    )
    assert reference == rewrite
    assert {e for e, _, _ in rewrite} == {0, 1}


def test_nlloc_on_3d_grids(tmp_path):
    """The original NLLoc on the 3D grids of ``travel_time_grids`` (a 3D
    velocity model, written as Grid2Time writes its grids) against
    ``locate_arrays`` on its control and observation files, and against
    ``locate`` with the 3D model and the same search: the grid search is
    deterministic, so the maximum-likelihood nodes coincide."""
    from seis.core.stations import StationLookup
    from seis.examples import load
    from seis.test.reference._events import pick_table
    from seis.test.reference._programs import run_program
    from seis.test.reference.nonlinloc.core import write_observations

    ex = load("synthetic3d")
    frame = G.projection_of(ex.model["vp"])
    wd = tmp_path
    for sub in ("time", "loc"):
        (wd / sub).mkdir()
    grids = nll.travel_time_angle_grids(ex.inventory, ex.model, directory=wd / "time")
    assert len(grids) == 32
    picks = pick_table(ex.catalog, need_origin=False)
    write_observations(
        wd / "seis.obs", ex.catalog, picks, StationLookup(ex.inventory), 0.05
    )
    search = ([41, 41, 21], [-20000.0, -20000.0, 0.0], [1000.0] * 3)
    lines = [
        "CONTROL 1 54321",
        f"TRANS {frame.trans}",
        "LOCSIG seis",
        "LOCFILES ./seis.obs NLLOC_OBS ./time/seis ./loc/seis",
        "LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2 FILENAME_PUBLIC_ID",
        "LOCSEARCH GRID 500",
        "LOCGRID 41 41 21 -20.0 -20.0 0.0 1.0 1.0 1.0 PROB_DENSITY SAVE",
        "LOCMETH GAU_ANALYTIC 9999.0 4 -1 -1 -1 -1 -1.0 1",
        "LOCGAU 0.2 0.0",
        "LOCGAU2 0.02 0.05 2.0",
        "LOCPHASEID P P p",
        "LOCPHASEID S S s",
        "LOCQUAL2ERR 0.1 0.5 1.0 2.0 99999.9",
        "LOCANGLES ANGLES_YES 5",
    ]
    (wd / "nll.in").write_text("\n".join(lines) + "\n")
    run_program("NLLoc", ["nll.in"], cwd=wd)
    hyps = {}
    for path in (wd / "loc").glob("seis.*.grid0.loc.hyp"):
        if ".sum." not in path.name:
            (h,) = nll.io.read_hyp(path)
            hyps[int(h["text"]["PUBLIC_ID"])] = h
    assert sorted(hyps) == list(range(1, 13))
    assert all(h["status"] == "LOCATED" for h in hyps.values())
    inputs = nll.io.read_control_inputs(wd / "nll.in")
    obs = nll.io.read_obs(
        wd / "seis.obs", qual2err=inputs["qual2err"], phase_ids=inputs["phase_ids"]
    )
    files = [G._read_grid(p) for p in sorted((wd / "time").glob("*.time.hdr"))]
    res = nll.locate_arrays(
        obs["station"],
        obs["phase"],
        obs["time"],
        obs["error"],
        obs["offsets"],
        files,
        weight=obs["weight"],
        **inputs["locate"],
    )
    assert list(res["status"]) == [0] * 12
    out = nll.locate(
        ex.catalog,
        ex.inventory,
        velocity_model=ex.model,
        search="grid",
        method="GAU_ANALYTIC",
        search_grid=search,
    )
    for row in range(12):
        v = hyps[row + 1]["values"]
        ml = [v["HYPOCENTER.x"], v["HYPOCENTER.y"], v["HYPOCENTER.z"]]
        np.testing.assert_allclose(res["hypocenter"][row], ml, atol=1.0)
        assert res["origin_time"][row] == pytest.approx(
            hyps[row + 1]["origin_time"], abs=1e-3
        )
        assert res["rms"][row] == pytest.approx(v["QUALITY.RMS"], rel=1e-3, abs=1e-4)
        o = out[row].preferred_origin()
        assert o.latitude == pytest.approx(v["GEOGRAPHIC.Lat"], abs=1e-5)
        assert o.longitude == pytest.approx(v["GEOGRAPHIC.Long"], abs=1e-5)
        assert o.depth == pytest.approx(v["GEOGRAPHIC.Depth"], abs=1.0)
        assert o.time.timestamp == pytest.approx(hyps[row + 1]["origin_time"], abs=2e-3)


@pytest.mark.parametrize("phases", ["P", "PS"])
def test_vp_vs_ratio_matches_nlloc(run, tmp_path, phases):
    """``LOCMETH`` with a positive ``VpVsRatio`` (1.70, not the model's
    1.75): the original NLLoc and ``locate_arrays`` with ``vp_vs_ratio`` on
    the reference run's grids and oct-tree search, with observations
    without station S000's P picks, find the same maximum-likelihood points
    (the same oct-tree subdivision) and predict the same travel times (to
    the 0.1 ms of the hyp files).

    With P grids only, every S time is the P time times the ratio; with S
    grids too, an S pick with a used P pick of its station still takes the
    P grid times the ratio, and S000's S picks (no P pick) take their S
    grids."""
    from seis.test.reference._programs import run_program

    _, _, wd = run
    ratio = 1.70
    for sub in ("time", "loc"):
        (tmp_path / sub).mkdir()
    for path in (wd / "time").glob("layer.*"):
        if path.name.split(".")[1] in phases:
            (tmp_path / "time" / path.name).symlink_to(path)
    obs = nll.io.read_obs(wd / "seis.obs")
    event = np.repeat(np.arange(len(obs["public_id"])), np.diff(obs["offsets"]))
    keep = ~(
        (np.array(obs["station"]) == "XX_S000_--") & (np.array(obs["phase"]) == "P")
    )
    columns = {
        k: [v for v, kept in zip(obs[k], keep, strict=True) if kept]
        if isinstance(obs[k], list)
        else obs[k][keep]
        for k in obs
        if k not in ("offsets", "public_id")
    }
    offsets = np.searchsorted(event[keep], np.arange(len(obs["public_id"]) + 1))
    nll.io.write_obs(
        **columns,
        offsets=offsets,
        path=tmp_path / "seis.obs",
        public_id=obs["public_id"],
    )
    text = "\n".join(
        f"LOCMETH EDT_OT_WT 9999.0 4 -1 -1 {ratio} 6 -1.0 1  # S from P"
        if line.startswith("LOCMETH")
        else line
        for line in (wd / "nll_P.in").read_text().splitlines()
        if not line.startswith(("GT", "VG", "LAYER"))
    )
    (tmp_path / "nll.in").write_text(text + "\n")
    run_program("NLLoc", ["nll.in"], cwd=tmp_path)
    hyps = {}
    for path in (tmp_path / "loc").glob("seis.*.grid0.loc.hyp"):
        if ".sum." not in path.name:
            (h,) = nll.io.read_hyp(path)
            hyps[h["text"]["PUBLIC_ID"]] = h
    assert sorted(hyps) == sorted(obs["public_id"])
    inputs = nll.io.read_control_inputs(tmp_path / "nll.in")
    assert inputs["locate"]["vp_vs_ratio"] == ratio
    picks = nll.io.read_obs_inputs(
        tmp_path / "seis.obs",
        qual2err=inputs["qual2err"],
        phase_ids=inputs["phase_ids"],
    )
    grids = [G._read_grid(p) for p in sorted((tmp_path / "time").glob("*.time.hdr"))]
    res = nll.locate_arrays(**picks, grids=grids, **inputs["locate"])
    assert list(res["status"]) == [0] * len(hyps)
    p_grid = {
        g["time"].attrs["station"]: g for g in grids if nll.core._grid_phase(g) == "P"
    }
    s_grid = {
        g["time"].attrs["station"]: g for g in grids if nll.core._grid_phase(g) == "S"
    }
    on_s_grid = 0
    for row, public_id in enumerate(obs["public_id"]):
        h = hyps[public_id]
        v = h["values"]
        assert h["status"] == "LOCATED"
        np.testing.assert_allclose(
            res["hypocenter"][row],
            [v["HYPOCENTER.x"], v["HYPOCENTER.y"], v["HYPOCENTER.z"]],
            atol=1.0,
        )
        assert res["origin_time"][row] == pytest.approx(h["origin_time"], abs=1e-3)
        assert res["rms"][row] == pytest.approx(v["QUALITY.RMS"], rel=1e-3, abs=1e-4)
        assert res["used_phase_count"][row] == v["QUALITY.Nphs"] == 31
        ph = h["phases"]
        sel = res["arrival_event"] == row
        keys = [
            (picks["station"][k], picks["phase"][k]) for k in res["arrival_pick"][sel]
        ]
        order = [keys.index(k) for k in zip(ph["station"], ph["phase"], strict=True)]
        tt = res["arrival_travel_time"][sel][order]
        np.testing.assert_allclose(tt, ph["travel_time"], atol=2e-4)
        # take-off angles of the grid used (the P ray's on a P grid)
        dip = res["arrival_takeoff_angle"][sel][order]
        assert np.all(np.isfinite(dip))
        np.testing.assert_allclose(dip, ph["takeoff_angle"], atol=0.11)
        x, y, z = res["hypocenter"][row]
        for (station, phase), t in zip(np.array(keys)[order], tt, strict=True):
            if phase != "S":
                continue
            if station == "XX_S000_--" and phases == "PS":
                want = float(G.travel_time(s_grid[station], x, y, z))
                on_s_grid += 1
            else:
                want = ratio * float(G.travel_time(p_grid[station], x, y, z))
            assert t == pytest.approx(want, rel=1e-6)
    assert on_s_grid == (len(hyps) if phases == "PS" else 0)
