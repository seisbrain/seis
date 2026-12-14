"""Readers of GrowClust's own input files (``aseis.growclust.io``)."""

from __future__ import annotations

import contextlib
import warnings

import numpy as np
import pandas as pd
import pytest
from aseis._aseis import growclust as _growclust
from conftest import requires_reference
from hypothesis import given, settings
from hypothesis import strategies as st

from aseis.core.velocity import VelocityModel
from aseis.growclust import catalog_differential_times, io, relocate_tables
from aseis.testing import make_synthetic_dataset

EVLIST = """\
2012 10 13 5 53 3.920 39.66333 -119.68800 7.500 0.01 0.000 0.000 0.000 956586
2013 1 2 23 0 59.125 -12.50000 170.25000 0.000 -0.50 0.000 0.000 0.000 17
"""
STLIST = """\
PAH    39.7106 -119.3854 1250.0
CI SRV2   39.6533 -120.3432 -12.5
PAH    1.0 2.0 3.0
"""
XCOR = """\
#   956586   17  0.000
    PAH -0.05600 0.9300 P
    SRV2 0.25 -0.5 S
# 17 956586
    PAH 1.5 0.7 s
"""
VZMODEL = """\
  0.0 3.0 0.0
  1.0 3.0 0.0
  1.0 4.5 2.5

  2.0 5.5 3.0
  2.0 6.0 3.5
"""


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_read_events(tmp_path):
    events = io.read_events(write(tmp_path, "evlist.txt", EVLIST), 1)
    assert list(events.columns) == [
        "event_id",
        "time",
        "latitude",
        "longitude",
        "depth",
        "magnitude",
    ]
    assert list(events["event_id"]) == ["956586", "17"]
    assert events["event_id"].dtype == "str"
    assert events["time"].iloc[0] == pd.Timestamp("2012-10-13T05:53:03.920")
    assert events["time"].iloc[1] == pd.Timestamp("2013-01-02T23:00:59.125")
    np.testing.assert_array_equal(events["depth"], [7500.0, 0.0])  # m
    np.testing.assert_array_equal(events["latitude"], [39.66333, -12.5])
    np.testing.assert_array_equal(events["magnitude"], [0.01, -0.5])


def test_read_stations(tmp_path):
    stations = io.read_stations(write(tmp_path, "stlist.txt", STLIST), 2)
    # A repeated name keeps its first entry; the network code is not kept,
    # as GrowClust matches stations by name.
    assert list(stations["station"]) == ["PAH", "SRV2"]
    assert list(stations["network"]) == ["", ""]
    np.testing.assert_array_equal(stations["elevation"], [1250.0, -12.5])
    np.testing.assert_array_equal(stations["longitude"], [-119.3854, -120.3432])
    flat = io.read_stations(write(tmp_path, "stlist1.txt", STLIST), 1)
    np.testing.assert_array_equal(flat["elevation"], [0.0, 0.0])


def test_read_differential_times(tmp_path):
    path = write(tmp_path, "xcordata.txt", XCOR)
    dts = io.read_differential_times(path, 12)
    assert list(dts["event_id_1"]) == ["956586", "956586", "17"]
    assert list(dts["event_id_2"]) == ["17", "17", "956586"]
    assert list(dts["station"]) == ["PAH", "SRV2", "PAH"]
    assert list(dts["phase"]) == ["P", "S", "S"]
    assert list(dts["kind"]) == ["cc"] * 3
    assert list(dts["network"]) == [""] * 3
    np.testing.assert_array_equal(dts["dt"], [-0.056, 0.25, 1.5])
    np.testing.assert_array_equal(dts["cc"], [0.93, -0.5, 0.7])
    # tdif_fmt 21: the file holds travel time 2 minus travel time 1.
    np.testing.assert_array_equal(
        io.read_differential_times(path, 21)["dt"], [0.056, -0.25, -1.5]
    )
    with pytest.raises(ValueError, match="tdif_fmt must be 12 or 21"):
        io.read_differential_times(path, 1)


def test_read_velocity_model(tmp_path):
    path = write(tmp_path, "vzmodel.txt", VZMODEL)
    model = io.read_velocity_model(path, gradient_step_km=0.5)
    # 0-1 km constant, 1-2 km a gradient in two layers of their mean
    # velocities, then the half-space; a Vs of 0 is Vp / vpvs_factor.
    np.testing.assert_allclose(model.depth, [0.0, 1.0, 1.5, 2.0])
    np.testing.assert_allclose(model.vp, [3.0, 4.75, 5.25, 6.0])
    np.testing.assert_allclose(model.vs, [3.0 / 1.732, 2.625, 2.875, 3.5])
    # Depths below the datum become depths below sea level.
    shifted = io.read_velocity_model(path, datum_km=1.25, vpvs_factor=2.0)
    np.testing.assert_allclose(shifted.depth[:2], [-1.25, -0.25])
    assert shifted.vs[0] == 1.5
    # A factor below 0.01 is GrowClust's sqrt(3); one above is used as is.
    for factor in (0.0, 0.005):
        model = io.read_velocity_model(path, vpvs_factor=factor)
        assert model.vs[0] == pytest.approx(3.0 / np.sqrt(3.0))
    with pytest.raises(ValueError, match="point 1"):
        io.read_velocity_model(path, vpvs_factor=0.5)  # Vs 6 > Vp 3
    # The default step splits the 1 km gradient in four.
    assert len(io.read_velocity_model(path).depth) == 6


def test_layered_velocity_model_reads_back_exactly(tmp_path):
    """A model written as GrowClust points (the reference wrapper's way:
    interfaces as repeated depths, the half-space to a bottom) reads back
    as the same layers."""
    model = make_synthetic_dataset(n_events=2, n_stations=3).model
    depth, vp = model.nodes(60.0, "P")
    _, vs = model.nodes(60.0, "S")
    lines = [f"{d} {p} {s}" for d, p, s in zip(depth, vp, vs, strict=True)]
    path = write(tmp_path, "vzmodel.txt", "\n".join(lines) + "\n")
    back = io.read_velocity_model(path)
    for name in ("depth", "vp", "vs"):
        np.testing.assert_array_equal(getattr(back, name), getattr(model, name))


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "no points"),
        ("1.0 3.0 0.0\n0.5 3.0 0.0\n", "must not decrease"),
        ("0.0 3.0\n", "expected depth, vp and vs"),
        ("0.0 x 0.0\n", "cannot read"),
        # Invalid points fail even where an interface would hide them.
        ("0.0 3.0 4.0\n", "point 1 must be finite with 0 < Vs < Vp"),
        ("0 -3 1\n0 4 2\n1 4 2\n", "point 1 must be"),
        ("0 4 2\n1 4 -2\n1 5 3\n", "point 2 must be"),
        ("0 4 2\ninf 4 2\n", "point 2 must be"),
        ("0 4 2\n1D999 4 2\n", "point 2 must be"),
    ],
)
def test_bad_velocity_models(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        io.read_velocity_model(write(tmp_path, "vzmodel.txt", text))


def test_bad_gradient_step(tmp_path):
    path = write(tmp_path, "vzmodel.txt", VZMODEL)
    for step in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="gradient_step_km"):
            io.read_velocity_model(path, gradient_step_km=step)


@pytest.mark.parametrize(
    ("reader", "text", "match"),
    [
        (lambda p: io.read_events(p, 4), EVLIST, "evlist_fmt"),
        (lambda p: io.read_events(p, 1), "2012 10 13\n", "evlist.txt"),
        (lambda p: io.read_stations(p, 3), STLIST, "stlist_fmt"),
        (lambda p: io.read_stations(p, 2), "PAH 1.0 2.0\n", "coordinates"),
        (lambda p: io.read_differential_times(p, 12), "PAH 1 1 P\n", "first pair"),
        (lambda p: io.read_differential_times(p, 12), "# 1\n", "two event ids"),
    ],
)
def test_parse_errors_name_the_file(tmp_path, reader, text, match):
    path = write(tmp_path, "evlist.txt", text)
    with pytest.raises(ValueError, match=match):
        reader(path)


def test_parsers_return_numpy_without_a_copy():
    events = _growclust.parse_event_list(EVLIST, 1)
    xcor = _growclust.parse_xcor(XCOR)
    model = _growclust.parse_velocity_model(VZMODEL)
    stations = _growclust.parse_station_list(STLIST, 2)
    for out in (events, xcor, model, stations):
        for name, value in out.items():
            if isinstance(value, np.ndarray):
                assert value.flags.owndata is False, name
                assert value.base is not None, name
    assert stations["station"].to_pylist() == ["PAH", "SRV2"]


TEXT = st.text(alphabet=st.sampled_from("0123456789 .-+eEdD#PSps\nAB\t,x"))


@settings(max_examples=200, deadline=None)
@given(text=TEXT, fmt=st.integers(-2, 4))
def test_parsers_raise_value_error_or_succeed(text, fmt):
    calls = (
        lambda: _growclust.parse_event_list(text, fmt),
        lambda: _growclust.parse_station_list(text, fmt),
        lambda: _growclust.parse_xcor(text),
        lambda: _growclust.parse_velocity_model(text),
    )
    for call in calls:
        with contextlib.suppress(ValueError):
            call()


@requires_reference("growclust")
def test_reference_files_relocate_as_the_original(tmp_path):
    """
    The files the reference wrapper writes for the original, read back with
    ``aseis.growclust.io``, relocate as the original does with them. The
    stations stand at 1000 m and the model's top is 1.5 km below sea level,
    so the datum (station list format 2) shifts the model's depths and the
    top layer is extended up to it. Both read the same numbers, so the
    tolerances are those of ``test_growclust_reference.py`` for its tight
    cases, one printed digit (1.5e-5 degrees, 2 m, 2 ms; observed below
    0.5 m and 0.5 ms).
    """
    from aseis.reference.growclust import read_catalog
    from aseis.reference.growclust import relocate as reference

    ds = make_synthetic_dataset(
        n_events=16,
        n_stations=20,
        event_radius_km=2.5,
        depth_range_km=(6.0, 10.0),
        seed=21,
    )
    inventory = ds.inventory.copy()
    for sta in inventory[0]:
        for item in (sta, *sta.channels):
            item.elevation = 1000.0
    model = VelocityModel(
        depth=np.r_[1.5, ds.model.depth[1:]], vp=ds.model.vp, vs=ds.model.vs
    )
    dts = catalog_differential_times(ds.catalog)
    dts["cc"] = np.random.default_rng(0).uniform(0.5, 1.0, len(dts)).round(4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference(ds.catalog, inventory, dts, model, workdir=tmp_path)
    original = read_catalog(tmp_path / "out.growclust_cat")

    stations = io.read_stations(tmp_path / "stlist.txt", 2)
    datum_km = stations["elevation"].mean() / 1000.0
    assert datum_km == 1.0
    table, results = relocate_tables(
        io.read_events(tmp_path / "evlist.txt", 1),
        stations,
        io.read_differential_times(tmp_path / "xcordata.txt", 12),
        io.read_velocity_model(
            tmp_path / "vzmodel.txt",
            datum_km=datum_km,
            vpvs_factor=float(model.vp_vs.mean()),
        ),
        return_results=True,
    )
    assert results["datum_km"] == pytest.approx(datum_km)
    assert list(table["event_id"]) == [str(n) for n in original["evid"]]
    relocated = original["n_branch"].to_numpy() > 1
    np.testing.assert_array_equal(table["relocated"], relocated)
    assert relocated.sum() >= 8
    for mine, theirs in (
        ("cluster_size", "n_branch"),
        ("n_pairs", "n_pairs"),
        ("n_dt_p", "n_diff_p"),
        ("n_dt_s", "n_diff_s"),
    ):
        np.testing.assert_array_equal(
            table[mine].to_numpy()[relocated], original[theirs].to_numpy()[relocated]
        )
    rows, ref = table[relocated], original[relocated]
    close = dict(rtol=0.0)
    np.testing.assert_allclose(rows["latitude"], ref["latitude"], atol=1.5e-5, **close)
    np.testing.assert_allclose(
        rows["longitude"], ref["longitude"], atol=1.5e-5, **close
    )
    np.testing.assert_allclose(rows["depth"], ref["depth"] * 1000.0, atol=2.0, **close)
    ref_time = pd.to_datetime(ref[["year", "month", "day", "hour", "minute"]])
    ref_time += pd.to_timedelta(ref["second"], unit="s")
    lag = (rows["time"].to_numpy() - ref_time.to_numpy()) / np.timedelta64(1, "s")
    assert np.abs(lag).max() <= 0.002
