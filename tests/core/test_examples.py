"""The example datasets the documentation uses."""

import numpy as np
import pytest

import seis.locate.growclust
import seis.locate.hypodd
import seis.locate.hypoinverse
import seis.locate.nonlinloc
import seis.source.hash
from seis import examples, source
from seis.core import grid as G
from seis.core.velocity import check_velocity_grid


def test_names():
    assert examples.names() == ("synthetic", "synthetic3d")


def test_unknown_name():
    with pytest.raises(ValueError, match="unknown example 'nope'"):
        examples.load("nope")


def test_synthetic_has_everything_the_programs_take():
    ex = examples.load()
    assert len(ex.catalog) == 12 == len(ex.truth)
    assert len(ex.inventory[0]) == 16
    assert set(ex.differential_times["kind"]) == {"ct"}
    assert set(ex.differential_times["phase"]) == {"P", "S"}


def test_loads_are_independent():
    first, second = examples.load(), examples.load()
    vp = second.model.vp[0]
    with pytest.raises(TypeError, match="immutable"):  # so are catalogs
        first.catalog.events.clear()
    assert first.catalog is not second.catalog
    with pytest.raises(ValueError, match="read-only"):  # models are immutable
        first.model.vp[0] += 1.0
    assert len(second.catalog) == 12
    assert second.model.vp[0] == vp
    assert examples.load().model.vp[0] == vp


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
    assert all(e.preferred_origin().method_id for e in located)
    assert seis.locate.nonlinloc.locate(ex.catalog, ex.inventory, ex.model)
    mechanisms = seis.source.hash.focal_mechanisms(located, ex.inventory, ex.model)
    assert all(e.preferred_focal_mechanism() for e in mechanisms)
    assert seis.locate.growclust.relocate(
        located, ex.inventory, ex.model, differential_times=ex.differential_times
    )
    assert seis.locate.hypodd.relocate(
        located, ex.inventory, ex.model, differential_times=ex.differential_times
    )


def test_synthetic3d_has_a_laterally_varying_model():
    ex, flat = examples.load("synthetic3d"), examples.load()
    model = check_velocity_grid(ex.model, cubic=True)
    vp = model["vp"].values
    assert vp[-1, 0, 10] > vp[0, 0, 10] and np.all(vp[:, :, 10] == vp[:, :1, 10])
    assert G.projection_of(model).trans == "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
    assert len(ex.catalog) == 12 and ex.truth.equals(flat.truth)
    shifts = [
        abs(a.time - b.time) / (b.time - f.origins[0].time)
        for e, f in zip(ex.catalog, flat.catalog, strict=True)
        for a, b in zip(e.picks, f.picks, strict=True)
    ]
    # the same events with other travel times: the model departs from the
    # flat one by up to 5%, plus about 1% of grid error
    assert 0 < max(shifts) < 0.06
    assert all(p.polarity for e in ex.catalog for p in e.picks if p.phase_hint == "P")
    assert set(ex.differential_times["phase"]) == {"P", "S"}


def test_example_waveforms_are_seis_waveforms():
    """The example streams are seis's, whose methods return new objects."""
    import seis

    st = examples.make_source(n_events=1, n_stations=1).stream
    ref, current = examples.make_dvv_pair(np.array([0.0]))
    assert type(st) is seis.Stream and {type(tr) for tr in st} == {seis.Trace}
    assert type(ref) is seis.Trace and type(current) is seis.Stream
    before = st[0].data.copy()
    assert st.detrend("constant") is not st
    np.testing.assert_array_equal(st[0].data, before)
