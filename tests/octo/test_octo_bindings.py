"""The Rust bindings ``seis._seis.octo``: tables, models, validation,
zero copy, fuzzing and thread-count determinism."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays
from octo_helpers import (
    SMALL,
    VP_M,
    VS_M,
    grid_stations,
    in_metres,
    limits_m,
    synthetic_picks,
)
from seis._seis import octo as R
from shared import run_with_threads

from seis.test import assert_runs_on_seis_pool

F, INT = np.float64, np.int64


def _arrays(stations, picks):
    ids = {s: i for i, s in enumerate(stations["id"])}
    return dict(
        station_x=stations["x"].to_numpy(F),
        station_y=stations["y"].to_numpy(F),
        station_depth=stations["depth"].to_numpy(F),
        pick_time=picks["time"].to_numpy(F),
        pick_station=picks["station"].map(ids).to_numpy(INT),
        pick_phase=(picks["phase"] == "S").to_numpy(INT),
    )


@pytest.fixture(scope="module")
def case():
    stations = grid_stations()
    picks, truth = synthetic_picks(stations)
    return in_metres(stations), picks, in_metres(truth)


def _run(case, **kw):
    stations, picks, _ = case
    kw = {"model": R.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0)} | kw
    return R.associate(**_arrays(stations, picks), **limits_m(stations), **SMALL, **kw)


class TestTable:
    def test_homogeneous_is_straight_rays(self):
        t = R.TravelTimeTable.homogeneous(6000.0, 3000.0, 500.0, 21, 11)
        assert (t.nx, t.nz, t.grid_spacing) == (21, 11, 500.0)
        x = np.arange(21)[:, None] * 500.0
        z = np.arange(11)[None, :] * 500.0
        np.testing.assert_allclose(t.p_times, np.hypot(x, z) / 6000.0)
        np.testing.assert_allclose(t.s_times, np.hypot(x, z) / 3000.0)
        assert "nx=21" in repr(t) and "grid_spacing=500)" in repr(t)

    def test_interpolate(self):
        t = R.TravelTimeTable.homogeneous(5000.0, 3000.0, 1000.0, 11, 11)
        x, z = np.array([3000.0, 500.0, 20000.0]), np.array([4000.0, 0.0, 1000.0])
        got = t.interpolate(x, z, "P")
        assert got[0] == pytest.approx(1.0)
        assert got[1] == pytest.approx(0.1)
        assert np.isnan(got[2])
        assert t.interpolate(np.array([3000.0]), np.array([4000.0]), "S")[0] == (
            pytest.approx(5 / 3)
        )

    def test_from_times_and_files(self, tmp_path):
        p = np.arange(12, dtype=F).reshape(4, 3)
        t = R.TravelTimeTable.from_times(p, 2 * p, 2000.0)
        path = tmp_path / "t.pyocto"
        t.write(path)
        back = R.TravelTimeTable.read(path)
        assert back.grid_spacing == 2000.0
        np.testing.assert_array_equal(back.p_times, p)
        np.testing.assert_array_equal(back.s_times, 2 * p)
        # PyOcto's format: int32 nx, int32 nz, float64 grid_spacing (km), then P and S
        raw = path.read_bytes()
        assert np.frombuffer(raw[:8], "<i4").tolist() == [4, 3]
        assert np.frombuffer(raw[8:16], "<f8")[0] == 2.0
        np.testing.assert_array_equal(np.frombuffer(raw[16:112], "<f8"), p.ravel())

    @pytest.mark.parametrize(
        "data, match",
        [
            (b"", "header"),
            (
                np.array([2, 2], "<i4").tobytes() + np.array([1.0]).tobytes(),
                "truncated",
            ),
            (np.array([1, 2], "<i4").tobytes() + np.array([1.0]).tobytes(), "2 nodes"),
            (
                np.array([2, 2], "<i4").tobytes() + np.array([-1.0]).tobytes(),
                "grid_spacing",
            ),
            (
                np.array([2, 2], "<i4").tobytes()
                + np.array([1.0] + [np.nan] * 8).tobytes(),
                "finite",
            ),
        ],
    )
    def test_read_rejects_bad_files(self, tmp_path, data, match):
        path = tmp_path / "bad"
        path.write_bytes(data)
        with pytest.raises(ValueError, match=match):
            R.TravelTimeTable.read(path)

    def test_huge_broadcast_inputs_are_rejected_before_copying(self):
        huge = np.broadcast_to(np.zeros(1), (2**27, 2))
        with pytest.raises(ValueError, match="nodes"):
            R.TravelTimeTable.from_times(huge, huge, 1.0)
        v = np.broadcast_to(np.ones(1), (2**40,))
        with pytest.raises(ValueError, match="cell velocities"):
            R.TravelTimeTable.from_velocities(v, v, 1.0, 3, 3)

    def test_read_missing_file(self, tmp_path):
        with pytest.raises(ValueError):
            R.TravelTimeTable.read(tmp_path / "nope")

    @pytest.mark.parametrize(
        "args, match",
        [
            ((np.zeros((2, 2)), np.zeros((2, 3)), 1.0), "shape"),
            ((np.zeros((1, 2)), np.zeros((1, 2)), 1.0), "2 nodes"),
            ((np.zeros((2, 2)), np.zeros((2, 2)), 0.0), "grid_spacing"),
            ((np.full((2, 2), np.inf), np.zeros((2, 2)), 1.0), "finite"),
        ],
    )
    def test_from_times_rejects(self, args, match):
        with pytest.raises(ValueError, match=match):
            R.TravelTimeTable.from_times(*args)

    @pytest.mark.parametrize("solver", ["plfd", "fmm"])
    def test_from_velocities_half_space(self, solver):
        t = R.TravelTimeTable.from_velocities(
            np.full(40, 6000.0), np.full(40, 3500.0), 1000.0, 61, 41, solver=solver
        )
        x = np.arange(61)[:, None] * 1000.0
        z = np.arange(41)[None, :] * 1000.0
        np.testing.assert_allclose(t.p_times, np.hypot(x, z) / 6000.0, atol=1e-3)
        np.testing.assert_allclose(t.s_times, np.hypot(x, z) / 3500.0, atol=2e-3)

    @pytest.mark.parametrize(
        "kw, match",
        [
            (dict(solver="podvin"), "solver"),
            (dict(vp=np.full(3, 6.0)), "cell velocities"),
            (dict(vp=np.full(4, -6.0)), "velocit"),
            (dict(grid_spacing=np.nan), "grid_spacing"),
        ],
    )
    def test_from_velocities_rejects(self, kw, match):
        args = dict(
            vp=np.full(4, 6000.0),
            vs=np.full(4, 3500.0),
            grid_spacing=1000.0,
            nx=5,
            nz=5,
        )
        args |= kw
        solver = args.pop("solver", "plfd")
        with pytest.raises(ValueError, match=match):
            R.TravelTimeTable.from_velocities(**args, solver=solver)

    def test_bad_phase(self):
        t = R.TravelTimeTable.homogeneous(5.0, 3.0, 1.0, 3, 3)
        with pytest.raises(ValueError, match="phase"):
            t.interpolate(np.zeros(1), np.zeros(1), "Q")


class TestModel:
    def test_homogeneous_travel_time(self):
        m = R.TravelTimeModel.homogeneous(5000.0, 3000.0, 1.0)
        assert m.kind == "homogeneous"
        assert "homogeneous" in repr(m)
        tt = m.travel_time(
            np.array([3000.0]), np.array([4000.0]), np.array([0.0]), "P", 0.0, 0.0, 0.0
        )
        assert tt[0] == pytest.approx(1.0)
        tt = m.travel_time(
            np.array([3000.0]),
            np.array([4000.0]),
            np.array([0.0]),
            "S",
            0.0,
            0.0,
            0.0,
            station_delay=0.5,
        )
        assert tt[0] == pytest.approx(5 / 3 + 0.5)

    def test_table_travel_time_with_elevation(self):
        table = R.TravelTimeTable.homogeneous(5000.0, 3000.0, 1000.0, 11, 11)
        m = R.TravelTimeModel.table(table, 1.0, surface_p_velocity=5000.0, datum=-500.0)
        assert m.kind == "table" and m.datum == -500.0
        m = R.TravelTimeModel.table(table, 1.0, surface_p_velocity=5000.0)
        args = (np.array([3000.0]), np.array([0.0]), np.array([4000.0]), "P", 0.0, 0.0)
        assert m.travel_time(*args, 0.0)[0] == pytest.approx(1.0)
        # a station 1000 m up: 1000 m more at the surface velocity
        assert m.travel_time(*args, -1000.0)[0] == pytest.approx(1.2)

    def test_station_tables(self):
        # stations 2 nodes below the tables' tops
        v = np.full(12, 5000.0)
        table = R.TravelTimeTable.from_velocities(v, v * 0.6, 1000.0, 11, 13, source=2)
        m = R.TravelTimeModel.station_tables([table, table], 2, 1.0)
        assert m.kind == "station_tables"
        assert m.datum is None
        x, z = np.array([3000.0]), np.array([4000.0])
        args = (x, np.array([0.0]), z, "P", 0.0, 0.0, 0.0)
        assert m.travel_time(*args, station=1)[0] == pytest.approx(1.0)
        with pytest.raises(ValueError, match="table row"):
            m.travel_time(*args, station=2)

    @pytest.mark.parametrize(
        "make",
        [
            lambda: R.TravelTimeModel.homogeneous(-5.0, 3.0, 1.0),
            lambda: R.TravelTimeModel.homogeneous(5.0, 3.0, np.nan),
            lambda: R.TravelTimeModel.homogeneous(
                5.0, 3.0, 1.0, association_cutoff_distance=-1.0
            ),
            lambda: R.TravelTimeModel.table(
                R.TravelTimeTable.homogeneous(5.0, 3.0, 1.0, 3, 3),
                1.0,
                surface_p_velocity=0.0,
            ),
        ],
    )
    def test_rejects(self, make):
        with pytest.raises(ValueError):
            make()


class TestAssociate:
    def test_finds_the_events(self, case):
        _, picks, truth = case
        out = _run(case)
        assert len(out["time"]) == len(truth)
        np.testing.assert_allclose(out["time"], truth["time"], atol=0.5)
        np.testing.assert_allclose(out["x"], truth["x"], atol=4000.0)
        np.testing.assert_allclose(out["y"], truth["y"], atol=4000.0)
        ev = picks["event"].to_numpy()[out["assignment_pick"]]
        assert (ev == out["assignment_event"]).mean() > 0.97
        assert out["n_picks"].sum() == len(out["assignment_pick"])
        assert np.abs(out["assignment_residual"]).max() < 1.5

    def test_legacy_matches_default_here(self, case):
        a, b = _run(case), _run(case, legacy_pyocto=True)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_outputs_are_moved(self, case):
        out = _run(case)
        for name, arr in out.items():
            assert arr.flags.owndata is False and arr.base is not None, name

    def test_inputs_are_not_copied(self, case):
        stations, picks, _ = case
        arrays = _arrays(stations, picks)
        arrays["station_p_delay"] = np.zeros(len(stations))
        arrays["station_s_delay"] = np.zeros(len(stations))
        out = R.associate(
            **arrays,
            model=R.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0),
            **limits_m(stations),
            **SMALL,
            _debug_input_addresses=True,
        )
        seen = out["_input_addresses"]
        for name, arr in arrays.items():
            assert seen[name] == arr.ctypes.data, name
        assert "_input_addresses" not in _run(case)

    def test_no_picks(self, case):
        stations, picks, _ = case
        arrays = _arrays(stations, picks.iloc[:0])
        out = R.associate(
            **arrays,
            model=R.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0),
            **limits_m(stations),
        )
        assert all(len(v) == 0 for v in out.values())

    def test_residuals_shift_the_origin(self, case):
        stations, _, _ = case
        n = len(stations)
        a = _run(case)
        b = _run(case, station_p_delay=np.full(n, 0.5), station_s_delay=np.zeros(n))
        assert not np.array_equal(a["time"], b["time"])

    def test_location_model(self, case):
        out = _run(case, location_model=R.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0))
        np.testing.assert_array_equal(out["time"], _run(case)["time"])

    @pytest.mark.parametrize(
        "change, match",
        [
            (dict(pick_phase=2), "phase"),
            (dict(pick_station=99), "station"),
            (dict(pick_time=np.nan), "finite"),
            (dict(station_x=np.inf), "finite"),
        ],
    )
    def test_rejects_bad_rows(self, case, change, match):
        stations, picks, _ = case
        arrays = _arrays(stations, picks)
        for k, v in change.items():
            arrays[k] = arrays[k].copy()
            arrays[k][0] = v
        with pytest.raises(ValueError, match=match):
            R.associate(
                **arrays,
                model=R.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0),
                **limits_m(stations),
            )

    @pytest.mark.parametrize(
        "kw",
        [
            dict(min_picks=0),
            dict(refinement_iterations=0),
            dict(location_split_depth=4, location_split_return=4),
            dict(location_split_depth=21, location_split_return=4),
            dict(time_slicing=-1.0),
            dict(min_node_size=np.nan),
            dict(xlim=(1.0, 0.0)),
            dict(time_before=-1.0),
        ],
    )
    def test_rejects_bad_settings(self, case, kw):
        stations, picks, _ = case
        args = limits_m(stations) | kw
        with pytest.raises(ValueError):
            R.associate(
                **_arrays(stations, picks),
                model=R.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0),
                **args,
            )

    def test_errors_state_si_units(self, case):
        """Model errors give values in m and m/s; setting errors about
        lengths give none (the compatibility layer passes km)."""
        for make, expected in (
            (
                lambda: R.TravelTimeModel.homogeneous(-6000.0, 3500.0, 1.0),
                "p_velocity: must be finite and positive, got -6000 m/s",
            ),
            (
                lambda: R.TravelTimeModel.homogeneous(
                    6000.0, 3500.0, 1.0, location_cutoff_distance=-2000.0
                ),
                "location_cutoff_distance: must not be negative or NaN, got -2000",
            ),
            (
                lambda: R.TravelTimeTable.homogeneous(6000.0, -3500.0, 1000.0, 3, 3),
                "vs: must be finite and positive, got -3500 m/s",
            ),
            (
                lambda: R.TravelTimeTable.homogeneous(6000.0, 3500.0, -1000.0, 3, 3),
                "grid_spacing: must be finite and positive$",
            ),
        ):
            with pytest.raises(ValueError, match=expected):
                make()
        stations, picks, _ = case
        for kw, expected in (
            (
                dict(xlim=(1000, -1000)),
                "xlim: must be finite with the lower limit first$",
            ),
            (
                dict(depth_range=(1000, -1000)),
                "min_depth, max_depth: must be finite with the lower limit first$",
            ),
            (
                dict(min_node_size=-1000.0),
                "min_node_size: must be finite and positive$",
            ),
            (
                dict(time_before=-1.0),
                "time_before: must be finite and not negative, got -1",
            ),
        ):
            with pytest.raises(ValueError, match=expected):
                R.associate(
                    **_arrays(stations, picks),
                    model=R.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0),
                    **limits_m(stations) | kw,
                )

    def test_mismatched_lengths(self, case):
        stations, picks, _ = case
        arrays = _arrays(stations, picks)
        arrays["pick_phase"] = arrays["pick_phase"][:-1]
        with pytest.raises(ValueError, match="elements"):
            R.associate(
                **arrays,
                model=R.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0),
                **limits_m(stations),
            )

    def test_station_table_count_must_match(self, case):
        stations, picks, _ = case
        tables = [R.TravelTimeTable.homogeneous(VP_M, VS_M, 1000.0, 200, 60)]
        model = R.TravelTimeModel.station_tables(tables, 0, 1.0)
        with pytest.raises(ValueError, match="table"):
            R.associate(**_arrays(stations, picks), model=model, **limits_m(stations))

    def test_defaults(self):
        assert R.DEFAULTS["min_picks"] == 10
        assert R.DEFAULTS["time_slicing"] == 1200.0
        # what no option or setting is
        assert not {"legacy_pyocto", "min_p_and_s_picks"} & R.DEFAULTS.keys()
        # lengths in m (the crate's 10 and 1.5 km)
        assert R.DEFAULTS["min_node_size"] == 10000.0
        assert R.DEFAULTS["min_node_size_location"] == 1500.0


@st.composite
def fuzz_case(draw):
    n_st = draw(st.integers(0, 6))
    n_pk = draw(st.integers(0, 40))
    floats = st.floats(allow_nan=True, allow_infinity=True, width=64)
    coords = arrays(F, n_st, elements=st.one_of(st.floats(-5e4, 5e4), floats))
    return dict(
        station_x=draw(coords),
        station_y=draw(coords),
        station_depth=draw(arrays(F, n_st, elements=st.floats(-2000, 30000))),
        pick_time=draw(arrays(F, n_pk, elements=st.one_of(st.floats(0, 3000), floats))),
        pick_station=draw(arrays(INT, n_pk, elements=st.integers(-2, n_st))),
        pick_phase=draw(arrays(INT, n_pk, elements=st.integers(-1, 2))),
        min_picks=draw(st.integers(0, 6)),
        min_node_size=draw(st.sampled_from([0.0, 1000.0, 10000.0, np.nan])),
        legacy_pyocto=draw(st.booleans()),
    )


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(fuzz_case())
def test_fuzz_never_crashes(kw):
    try:
        out = R.associate(
            **kw,
            model=R.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0),
            xlim=(-60000.0, 60000.0),
            ylim=(-60000.0, 60000.0),
            depth_range=(0.0, 30000.0),
            time_before=30.0,
            min_p_picks=1,
            min_s_picks=1,
            min_p_and_s_picks=1,
        )
    except ValueError:
        return
    assert len(out["assignment_event"]) == out["n_picks"].sum()


@settings(max_examples=80, deadline=None)
@given(
    nx=st.integers(-3, 6),
    nz=st.integers(-3, 6),
    grid_spacing=st.floats(allow_nan=True, allow_infinity=True),
    rest=st.binary(max_size=200),
)
def test_fuzz_table_files(nx, nz, grid_spacing, rest, tmp_path_factory):
    path = tmp_path_factory.mktemp("fuzz") / "t"
    path.write_bytes(
        np.array([nx, nz], "<i4").tobytes() + np.array([grid_spacing]).tobytes() + rest
    )
    try:
        t = R.TravelTimeTable.read(path)
    except ValueError:
        return
    assert t.p_times.shape == (nx, nz)


DETERMINISM = """
import pickle, sys
import numpy as np
from octo_helpers import (SMALL, VP_M, VS_M, grid_stations, in_metres, limits_m,
    synthetic_picks)
from seis._seis import octo as R
stations = grid_stations(6)
picks, _ = synthetic_picks(stations, 40, gap=20.0, false_per_event=20)
stations = in_metres(stations)
ids = {s: i for i, s in enumerate(stations["id"])}
v = np.full(80, VP_M)
table = R.TravelTimeTable.from_velocities(v, v * VS_M / VP_M, 1000.0, 200, 81)
out = {}
for name, model in [("0d", R.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0)),
                    ("1d", R.TravelTimeModel.table(table, 1.0))]:
    for legacy in (False, True):
        r = R.associate(stations["x"].to_numpy(), stations["y"].to_numpy(),
            stations["depth"].to_numpy(), picks["time"].to_numpy(),
            picks["station"].map(ids).to_numpy(np.int64),
            (picks["phase"] == "S").to_numpy(np.int64), model=model,
            time_slicing=200.0, legacy_pyocto=legacy, **limits_m(stations), **SMALL)
        out[f"{name}{legacy}"] = dict(r)
pickle.dump(out, sys.stdout.buffer)
"""


def test_same_results_for_any_thread_count():
    runs = run_with_threads(
        DETERMINISM, threads=("1", "3", None), path=[os.path.dirname(__file__)]
    )
    assert all(len(r["time"]) > 30 for r in runs[0].values())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc")
def test_runs_on_seis_pool():
    here = os.path.dirname(__file__)
    assert_runs_on_seis_pool(
        f"import sys; sys.path.insert(0, {here!r})\n"
        "import numpy as np\n"
        "from octo_helpers import SMALL, VP_M, VS_M, grid_stations, in_metres, "
        "limits_m, synthetic_picks\n"
        "from seis._seis import octo as R\n"
        "s = grid_stations()\n"
        "p, _ = synthetic_picks(s, 30, gap=20.0)\n"
        "s = in_metres(s)\n"
        "ids = {x: i for i, x in enumerate(s['id'])}\n"
        "R.TravelTimeTable.from_velocities(np.full(9, 6000.0), np.full(9, 3500.0), "
        "1000.0, "
        "10, 10)\n"
        "R.associate(s['x'].to_numpy(), s['y'].to_numpy(), s['depth'].to_numpy(), "
        "p['time'].to_numpy(), p['station'].map(ids).to_numpy(np.int64), "
        "(p['phase'] == 'S').to_numpy(np.int64), "
        "model=R.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0), time_slicing=100.0, "
        "**limits_m(s), **SMALL)\n",
        threads=3,
    )
