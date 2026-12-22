"""The example datasets the documentation uses."""

import numpy as np
import pytest

import seis
import seis.locate.growclust
import seis.locate.hypodd
import seis.locate.hypoinverse
import seis.locate.nonlinloc
import seis.source.hash
from seis import core, examples, source
from seis.core import grid as G
from seis.core import to_tables
from seis.core.velocity import check_velocity_grid


def test_names():
    assert examples.names() == ("synthetic", "synthetic3d")


def test_unknown_name():
    with pytest.raises(ValueError, match="unknown example 'nope'"):
        examples.load("nope")


def test_synthetic_has_everything_the_programs_take():
    ex = examples.load()
    assert isinstance(ex.catalog, core.EventTables)
    assert isinstance(ex.inventory, seis.Inventory)
    assert len(ex.catalog.events) == 12 == len(ex.truth)
    assert len(ex.inventory.stations) == 16
    assert set(ex.differential_times["kind"]) == {"ct"}
    assert set(ex.differential_times["phase"]) == {"P", "S"}


def test_loads_are_independent():
    first, second = examples.load(), examples.load()
    vp = second.model.vp[0]
    assert first.catalog is not second.catalog
    with pytest.raises(ValueError, match="read-only"):  # models are immutable
        first.model.vp[0] += 1.0
    assert second.model.vp[0] == vp
    assert examples.load().model.vp[0] == vp


def test_the_start_of_the_events():
    """Any kind of time; the events follow by the hour, the rest is the same."""
    given = examples.make_synthetic(n_events=2, n_stations=4)
    later = examples.make_synthetic(
        n_events=2, n_stations=4, start=np.datetime64("2024-05-02T12:00:00")
    )
    for a, b in (
        (given.truth, later.truth),
        (given.catalog.picks, later.catalog.picks),
        (given.catalog.origins, later.catalog.origins),
    ):
        assert (b["time"] - a["time"] == np.timedelta64(1, "D")).all()
    with pytest.raises(ValueError, match="start: must be a time"):
        examples.make_synthetic(start=None)
    with pytest.raises(ValueError, match="times must lie between 1677"):
        examples.make_synthetic(start="2500-01-01")
    with pytest.raises(ValueError, match="n_events: must be at least 1, got 0"):
        examples.make_synthetic(n_events=0)


def test_radiation_of_a_double_couple():
    """The radiation of `double_couple_tensor` (QuakeML's order) along a
    ray is Aki & Richards' (2002) closed form in strike, dip, rake, azimuth
    and takeoff angle: signed for P, and as `source.radiation_pattern`
    gives it for S."""
    rng = np.random.default_rng(1)
    rays = rng.uniform([0, 0, -180, 0, 0], [360, 90, 180, 360, 180], (200, 5))
    s_want = source.radiation_pattern(*rays.T[:3], rays[:, 4], rays[:, 3])["s"]
    for (strike, dip, rake, azimuth, takeoff), s_ray in zip(rays, s_want, strict=True):
        lam, d, i, f = np.radians([rake, dip, takeoff, azimuth - strike])
        want = (
            np.cos(lam) * np.sin(d) * np.sin(i) ** 2 * np.sin(2 * f)
            - np.cos(lam) * np.cos(d) * np.sin(2 * i) * np.cos(f)
            + np.sin(lam)
            * np.sin(2 * d)
            * (np.cos(i) ** 2 - np.sin(i) ** 2 * np.sin(f) ** 2)
            + np.sin(lam) * np.cos(2 * d) * np.sin(2 * i) * np.sin(f)
        )
        tensor = examples.double_couple_tensor(strike, dip, rake)
        p, s = examples.radiation(tensor, azimuth, takeoff)
        assert p == pytest.approx(want, abs=1e-12)
        assert s == pytest.approx(s_ray, abs=1e-12)


def test_radiation_takes_the_six_elements():
    """The two sources of conventions.qmd's example: a left-lateral
    strike-slip on a vertical fault striking north is m_tp = -M0 and pushes
    to the north-east; an explosion pushes everywhere and has no S."""
    tensor = examples.double_couple_tensor(0.0, 90.0, 0.0)
    np.testing.assert_allclose(tensor, [0, 0, 0, 0, 0, -1], atol=1e-15)
    assert examples.radiation(tensor, 45.0, 90.0)[0] == pytest.approx(1.0)
    assert examples.radiation(tensor, 135.0, 90.0)[0] == pytest.approx(-1.0)
    p, s = examples.radiation(tensor, 0.0, 90.0)  # along the fault: S only
    assert p == pytest.approx(0.0, abs=1e-15) and s == pytest.approx(1.0)
    p, s = examples.radiation([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], 37.0, 123.0)
    assert p == pytest.approx(1.0) and s == pytest.approx(0.0, abs=1e-15)
    with pytest.raises(ValueError, match=r"shape \(6,\)"):
        examples.radiation(np.eye(3), 0.0, 90.0)


def test_double_couple_tensor_is_float64():
    """Angles of a small NumPy type give the same double-precision tensor
    (no float16 overflow when scaled by a seismic moment)."""
    want = examples.double_couple_tensor(30.0, 60.0, 90.0)
    got = examples.double_couple_tensor(*np.array([30, 60, 90], dtype=np.int8))
    assert got.dtype == np.float64
    np.testing.assert_array_equal(1e15 * got, 1e15 * want)


def test_every_program_runs_on_the_synthetic_example():
    ex = examples.load()
    located = seis.locate.hypoinverse.locate(ex.catalog, ex.inventory, ex.model)
    mechanisms = seis.source.hash.focal_mechanisms(located, ex.inventory, ex.model)
    assert mechanisms.focal_mechanisms["preferred"].sum() == 12
    dt = ex.differential_times
    for program, out in {
        "hypoinverse": located,
        "nonlinloc": seis.locate.nonlinloc.locate(ex.catalog, ex.inventory, ex.model),
        "growclust": seis.locate.growclust.relocate(
            located, ex.inventory, ex.model, differential_times=dt
        ),
        "hypodd": seis.locate.hypodd.relocate(
            located, ex.inventory, ex.model, differential_times=dt
        ),
    }.items():
        origins = out.origins.query("preferred")
        made = origins["method_id"].str.endswith(program)
        # (a relocation leaves events without enough links as they are)
        least = 9 if program in ("growclust", "hypodd") else 12
        assert len(origins) == 12 and made.sum() >= least, program


def test_synthetic3d_has_a_laterally_varying_model():
    ex, flat = examples.load("synthetic3d"), examples.load()
    model = check_velocity_grid(ex.model, cubic=True)
    vp = model["vp"].values
    assert vp[-1, 0, 10] > vp[0, 0, 10] and np.all(vp[:, :, 10] == vp[:, :1, 10])
    assert G.projection_of(model).trans == "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
    assert ex.truth.equals(flat.truth)
    picks, flat_picks = ex.catalog.picks, flat.catalog.picks
    assert picks["resource_id"].equals(flat_picks["resource_id"])
    origin = flat_picks["event_id"].map(flat.truth.set_index("event_id")["time"])
    shifts = (picks["time"] - flat_picks["time"]).abs() / (flat_picks["time"] - origin)
    # the same events with other travel times: the model departs from the
    # flat one by up to 5%, plus about 1% of grid error
    assert 0 < shifts.max() < 0.06
    assert (picks.query("phase_hint == 'P'")["polarity"] != "").all()
    assert set(ex.differential_times["phase"]) == {"P", "S"}


def test_source_waveforms_are_a_patch_per_record():
    """Three channels, labelled, in m/s, of every event at every station."""
    rate = 99.98
    data = examples.make_source(n_events=2, n_stations=3, sampling_rate=rate)
    assert type(data.waveforms) is seis.Spool and len(data.waveforms) == 2 * 3
    picks = to_tables(data.catalog).picks
    origins = to_tables(data.catalog).origins.set_index("event_id")["time"]
    for patch in data.waveforms:
        assert patch.dims == ("channel", "time") and patch.shape == (3, int(80 * rate))
        assert patch.attrs["data_units"] == "m/s"
        assert patch.get_array("seed_channel").to_pylist() == ["HHZ", "HHN", "HHE"]
        assert not patch.data.flags.writeable
        (station,) = set(patch.get_array("station").to_pylist())
        time = patch.get_array("time")
        (event,) = origins.index[(origins >= time[0]) & (origins <= time[-1])]
        assert time[0] == origins[event].to_datetime64() - np.timedelta64(20, "s")
        assert float(1 / patch.get_coord("time").step_exact) == pytest.approx(rate)
        of = picks[(picks["station"] == station) & (picks["event_id"] == event)]
        s = of.set_index("phase_hint")["time"]["S"].to_datetime64()
        # the S pulse is on the horizontals, at the S pick
        _, n, e = np.abs(patch.data)
        for horizontal in (n, e):
            assert abs(time[horizontal.argmax()] - s) < np.timedelta64(300, "ms")
            before = horizontal[time < s - np.timedelta64(100, "ms")]
            assert before.max() < 0.1 * horizontal.max()


def test_dvv_waveforms_are_patches_a_day_apart():
    reference, current = examples.make_dvv_pair([0.0, 0.01], duration=10.0)
    assert type(reference) is seis.Patch and type(current) is seis.Spool
    same, faster = current
    np.testing.assert_array_equal(same.data, reference.data)
    assert not np.allclose(faster.data, reference.data)
    for day, patch in enumerate((reference, same, faster)):
        assert patch.shape == (1, 201)
        time = patch.get_array("time")
        assert time[0] == np.datetime64("2020-01-01") + np.timedelta64(day, "D")
        assert time[-1] - time[0] == np.timedelta64(10, "s")
        assert patch.to_obspy()[0].id == "XX.DVV..HHZ"
