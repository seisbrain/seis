"""Readers of GrowClust's own input files (``seis.locate.growclust.io``)."""

from __future__ import annotations

import contextlib

import numpy as np
import pandas as pd
import pytest
from growclust_helpers import read_vzmodel
from hypothesis import given, settings
from hypothesis import strategies as st
from seis._seis import growclust as _growclust

from seis.core._relative import (
    DT_COLUMNS,
    check_differential_times,
    travel_time_differences,
)
from seis.core.select import PHASE_CODES
from seis.core.velocity import layer_nodes
from seis.examples import make_synthetic
from seis.locate.growclust import io
from seis.warnings import DifferentialTimeSkippedWarning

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
    events = io.read_evlist_inputs(write(tmp_path, "evlist.txt", EVLIST), fmt=1)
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
    stations = io.read_stlist_inputs(write(tmp_path, "stlist.txt", STLIST), fmt=2)
    # A repeated name keeps its first entry; the network code is not kept,
    # as GrowClust matches stations by name.
    assert list(stations["station"]) == ["PAH", "SRV2"]
    assert list(stations["network"]) == ["", ""]
    np.testing.assert_array_equal(stations["elevation"], [1250.0, -12.5])
    np.testing.assert_array_equal(stations["longitude"], [-119.3854, -120.3432])
    flat = io.read_stlist_inputs(write(tmp_path, "stlist1.txt", STLIST), fmt=1)
    np.testing.assert_array_equal(flat["elevation"], [0.0, 0.0])


def test_read_xcordat_inputs(tmp_path):
    path = write(tmp_path, "xcordata.txt", XCOR)
    dts = io.read_xcordat_inputs(path, tdif_fmt=12)
    assert list(dts["event_id_1"]) == ["956586", "956586", "17"]
    assert list(dts["event_id_2"]) == ["17", "17", "956586"]
    assert list(dts["station"]) == ["PAH", "SRV2", "PAH"]
    assert list(dts["phase"]) == ["P", "S", "S"]
    assert list(dts["kind"]) == ["cc"] * 3
    assert list(dts["network"]) == [""] * 3
    np.testing.assert_array_equal(dts["dt"], [-0.056, 0.25, 1.5])
    np.testing.assert_array_equal(dts["cc"], [0.93, -0.5, 0.7])
    # The shared differential-time schema, weight (seis's correlation
    # weight, cc squared) included, so the table runs in HypoDD as read
    # (before: no weight, location or channel).
    assert list(dts.columns) == [*DT_COLUMNS, "cc", "kind", "origin_time_correction"]
    assert list(dts["location"]) == list(dts["channel"]) == [""] * 3
    np.testing.assert_allclose(dts["weight"], np.square([0.93, -0.5, 0.7]))
    pd.testing.assert_frame_equal(check_differential_times(dts), dts)
    # tdif_fmt 21: the file holds travel time 2 minus travel time 1.
    np.testing.assert_array_equal(
        io.read_xcordat_inputs(path, tdif_fmt=21)["dt"], [0.056, -0.25, -1.5]
    )
    with pytest.raises(ValueError, match="tdif_fmt must be 12 or 21"):
        io.read_xcordat_inputs(path, tdif_fmt=1)


def test_read_xcordat_inputs_keeps_the_otc(tmp_path):
    """The pair lines' origin time correction is kept (negated with
    tdif_fmt 21), so that dt - origin_time_correction is the corrected
    travel time 1 minus travel time 2 for every reader; an unknown one
    (-999) leaves its observations out with a warning, as HypoDD does
    (before: the OTC was not read, so one dt.cc relocated with or without
    its corrections depending on the reader)."""
    text = "# 956586 17 0.02\n PAH 0.3 0.9 P\n# 17 956586\n PAH 0.1 0.8 S\n"
    text += "# 17 956586 -999\n SRV2 0.5 0.7 P\n"
    path = write(tmp_path, "xcordata.txt", text)
    with pytest.warns(
        DifferentialTimeSkippedWarning, match="1 differential time.*-999"
    ):
        dts = io.read_xcordat_inputs(path, tdif_fmt=12)
    np.testing.assert_array_equal(dts["dt"], [0.3, 0.1])
    np.testing.assert_array_equal(dts["origin_time_correction"], [0.02, 0.0])
    np.testing.assert_allclose(travel_time_differences(dts), [0.28, 0.1])
    with pytest.warns(DifferentialTimeSkippedWarning):
        reverse = io.read_xcordat_inputs(path, tdif_fmt=21)
    np.testing.assert_allclose(travel_time_differences(reverse), [-0.28, -0.1])


def test_read_velocity_model(tmp_path):
    path = write(tmp_path, "vzmodel.txt", VZMODEL)
    model = read_vzmodel(path, gradient_step=500.0)
    # The file's km and km/s in m and m/s: 0-1000 m constant, 1000-2000 m
    # a gradient in two layers of their mean velocities, then the
    # half-space; a Vs of 0 is Vp / vp_vs_ratio.
    np.testing.assert_allclose(model.depth, [0.0, 1000.0, 1500.0, 2000.0])
    np.testing.assert_allclose(model.vp, [3000.0, 4750.0, 5250.0, 6000.0])
    np.testing.assert_allclose(model.vs, [3000.0 / 1.732, 2625.0, 2875.0, 3500.0])
    # Depths below the datum (m) become depths below sea level.
    shifted = read_vzmodel(path, datum=1250.0, vp_vs_ratio=2.0)
    np.testing.assert_allclose(shifted.depth[:2], [-1250.0, -250.0])
    assert shifted.vs[0] == 1500.0
    # A factor below 0.01 is GrowClust's sqrt(3); one above is used as is.
    for factor in (0.0, 0.005):
        model = read_vzmodel(path, vp_vs_ratio=factor)
        assert model.vs[0] == pytest.approx(3000.0 / np.sqrt(3.0))
    with pytest.raises(ValueError, match="point 1"):
        read_vzmodel(path, vp_vs_ratio=0.5)  # Vs 6 > Vp 3
    # The default step (250 m, GrowClust's 0.25 km) splits the 1000 m
    # gradient in four.
    assert len(read_vzmodel(path).depth) == 6


def test_layered_velocity_model_reads_back_exactly(tmp_path):
    """A model written as GrowClust points (the reference wrapper's way:
    interfaces as repeated depths, the half-space to a bottom) reads back
    as the same layers, to the last bit but for the file's km: a value
    divided by 1000 and multiplied back may differ by one unit in the last
    place (rtol 1e-15)."""
    model = make_synthetic(n_events=2, n_stations=3).model
    depth, vp = layer_nodes(model, 60000.0, "P")
    _, vs = layer_nodes(model, 60000.0, "S")
    lines = [
        f"{d / 1000} {p / 1000} {s / 1000}"
        for d, p, s in zip(depth, vp, vs, strict=True)
    ]
    path = write(tmp_path, "vzmodel.txt", "\n".join(lines) + "\n")
    back = read_vzmodel(path)
    for name in ("depth", "vp", "vs"):
        np.testing.assert_allclose(
            getattr(back, name), getattr(model, name), rtol=1e-15, atol=0
        )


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
        read_vzmodel(write(tmp_path, "vzmodel.txt", text))


def test_bad_gradient_step(tmp_path):
    path = write(tmp_path, "vzmodel.txt", VZMODEL)
    for step in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="gradient_step"):
            read_vzmodel(path, gradient_step=step)


@pytest.mark.parametrize(
    ("reader", "text", "match"),
    [
        (lambda p: io.read_evlist_inputs(p, fmt=4), EVLIST, "evlist_fmt"),
        (lambda p: io.read_evlist_inputs(p, fmt=1), "2012 10 13\n", "evlist.txt"),
        (lambda p: io.read_stlist_inputs(p, fmt=3), STLIST, "stlist_fmt"),
        (
            lambda p: io.read_stlist_inputs(p, fmt=2),
            "PAH 1.0 2.0\n",
            r":1: format 2 expects name, latitude, longitude, elevation; got 3 "
            r"fields \(use format 1 for files without elevation\)",
        ),
        (lambda p: io.read_xcordat_inputs(p, tdif_fmt=12), "PAH 1 1 P\n", "first pair"),
        (lambda p: io.read_xcordat_inputs(p, tdif_fmt=12), "# 1\n", "two event ids"),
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
    # Phases in the codes of every public array: 0 P, 1 S (the file's 1 and
    # 2 were passed through before).
    assert xcor["phase"].tolist() == [PHASE_CODES[p] for p in "PSS"] == [0, 1, 1]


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


#: Lines of the EXAMPLE's out.growclust_cat (the second with bootstrap MADs
#: put in) and out.growclust_clust: a cluster of two and one of one.
CATALOG = """\
2015  3 29  4 43 12.984   1252635  39.65270 -119.68200   8.012  0.21    1608       6       2     1     4     6  0.01  0.00  -1.000  -1.000  -1.000    39.65383 -119.68083   6.720
2015  3 29  4 43 50.866   1252650  39.65280 -119.68200   8.088  0.47    1609       6       2     1     4     6  0.01  0.00   0.012   0.034   0.005    39.65167 -119.68317   9.380
2013 10 28 10  4 12.836   1107342  39.67480 -119.69170   9.730  0.25     891       7       1     0     0     0  0.00  0.00  -1.000  -1.000  -1.000    39.67480 -119.69170   9.730
"""  # noqa: E501
CLUSTERS = """\
       6       2  39.65275 -119.68200   8.050   0.000
       6     1608   1252635  0.21 2015  3 29  4 43 12.984  39.65270 -119.68200   8.012    0.0000   -0.0055   -0.0382  -1.000  -1.000  -1.000    39.65383 -119.68083   6.720
       6     1609   1252650  0.47 2015  3 29  4 43 50.866  39.65280 -119.68200   8.088    0.0000    0.0055    0.0382  -1.000  -1.000  -1.000    39.65167 -119.68317   9.380
       7       1  39.67480 -119.69170   9.730   0.000
       7      891   1107342  0.25 2013 10 28 10  4 12.836  39.67480 -119.69170   9.730    0.0000    0.0000    0.0000  -1.000  -1.000  -1.000    39.67480 -119.69170   9.730
"""  # noqa: E501


def test_read_catalog(tmp_path):
    cat = io.read_catalog(write(tmp_path, "out.growclust_cat", CATALOG))
    pd.testing.assert_frame_equal(cat, io.read_catalog(text=CATALOG))
    assert list(cat["event_id"]) == ["1252635", "1252650", "1107342"]
    assert cat["time"].iloc[0] == pd.Timestamp("2015-03-29T04:43:12.984")
    np.testing.assert_allclose(cat["depth"], [8012.0, 8088.0, 9730.0])
    np.testing.assert_array_equal(cat["event_number"], [1608, 1609, 891])
    np.testing.assert_array_equal(cat["cluster"], [6, 6, 7])
    np.testing.assert_array_equal(cat["cluster_size"], [2, 2, 1])
    np.testing.assert_array_equal(cat["relocated"], [True, True, False])
    for name, values in (("n_pairs", [1, 1, 0]), ("n_dt_p", [4, 4, 0])):
        np.testing.assert_array_equal(cat[name], values)
    np.testing.assert_array_equal(cat["n_dt_s"], [6, 6, 0])
    np.testing.assert_allclose(cat["rms_p"], [0.01, 0.01, 0.0])
    np.testing.assert_allclose(cat["rms_s"], [0.0, 0.0, 0.0])
    # -1 (no bootstrap) reads as NaN; MADs in m (time in s).
    np.testing.assert_allclose(cat["horizontal_uncertainty"], [np.nan, 12.0, np.nan])
    np.testing.assert_allclose(cat["depth_uncertainty"], [np.nan, 34.0, np.nan])
    np.testing.assert_allclose(cat["time_uncertainty"], [np.nan, 0.005, np.nan])
    np.testing.assert_allclose(cat["catalog_latitude"], [39.65383, 39.65167, 39.6748])
    np.testing.assert_allclose(cat["catalog_depth"], [6720.0, 9380.0, 9730.0])
    # The same file read as an event list (evlist_fmt 2) has the same events.
    events = io.read_evlist_inputs(tmp_path / "out.growclust_cat", fmt=2)
    pd.testing.assert_frame_equal(
        events[["event_id", "time", "latitude", "longitude", "depth"]],
        cat[["event_id", "time", "latitude", "longitude", "depth"]],
    )


def test_read_clusters(tmp_path):
    cl = io.read_clusters(write(tmp_path, "out.growclust_clust", CLUSTERS))
    pd.testing.assert_frame_equal(cl, io.read_clusters(text=CLUSTERS))
    assert list(cl["event_id"]) == ["1252635", "1252650", "1107342"]
    np.testing.assert_array_equal(cl["cluster"], [6, 6, 7])
    np.testing.assert_array_equal(cl["cluster_size"], [2, 2, 1])
    np.testing.assert_array_equal(cl["event_number"], [1608, 1609, 891])
    np.testing.assert_allclose(cl["depth"], [8012.0, 8088.0, 9730.0])
    np.testing.assert_allclose(cl["z"], [-38.2, 38.2, 0.0])
    np.testing.assert_allclose(cl["catalog_depth"], [6720.0, 9380.0, 9730.0])
    np.testing.assert_allclose(cl["cluster_latitude"], [39.65275, 39.65275, 39.6748])
    np.testing.assert_allclose(cl["cluster_depth"], [8050.0, 8050.0, 9730.0])
    np.testing.assert_array_equal(cl["cluster_time_offset"], [0.0, 0.0, 0.0])


def test_output_reader_errors(tmp_path):
    with pytest.raises(ValueError, match="give a file"):
        io.read_catalog()
    with pytest.raises(ValueError, match="not both"):
        io.read_clusters(tmp_path / "x", text=CLUSTERS)
    with pytest.raises(
        ValueError, match=r"out\.growclust_cat:1: line ends at column 10"
    ):
        io.read_catalog(write(tmp_path, "out.growclust_cat", "2015  3 29\n"))
    lines = CLUSTERS.splitlines(keepends=True)
    # a header whose size is not its number of event lines
    with pytest.raises(ValueError, match="cluster 6 has 2 events but 1 event lines"):
        io.read_clusters(text="".join(lines[:1] + lines[1:2] + lines[3:]))
    # an event line under another cluster's header
    swapped = lines[4].replace("       7      891", "       6      891")
    with pytest.raises(ValueError, match=r"line of cluster 6 under .* cluster 7"):
        io.read_clusters(text="".join([*lines[:4], swapped]))
    # every header ahead of the event lines
    with pytest.raises(ValueError, match="has 2 events but 0 event lines"):
        io.read_clusters(text="".join([lines[0], lines[3], *lines[1:3], lines[4]]))
    # a line cut off inside its last field (6.720 would read as 6.7)
    cut = "".join([lines[0], lines[1].rstrip()[:-2] + "\n", *lines[2:]])
    with pytest.raises(ValueError, match="before column 171"):
        io.read_clusters(text=cut)


def test_read_catalog_nan_magnitude():
    # gfortran writes a missing (NaN) magnitude as NaN
    first = CATALOG.splitlines()[0]
    assert first[62:68] == "  0.21"
    cat = io.read_catalog(text=first[:62] + "   NaN" + first[68:])
    assert np.isnan(cat["magnitude"].iloc[0])


def test_output_parsers_return_numpy_without_a_copy():
    cat = _growclust.parse_catalog(CATALOG)
    clusters = _growclust.parse_clusters(CLUSTERS)
    for out in (cat, clusters["clusters"], clusters["members"]):
        for name, value in out.items():
            assert value.flags.owndata is False, name
            assert value.base is not None, name


@settings(max_examples=200, deadline=None)
@given(text=TEXT, keep=st.integers(0, 5))
def test_output_readers_raise_value_error_or_succeed(text, keep):
    # random text, and the sample files cut and with random text added
    for sample, read in ((CATALOG, io.read_catalog), (CLUSTERS, io.read_clusters)):
        for t in (text, "".join(sample.splitlines(keepends=True)[:keep]) + text):
            with contextlib.suppress(ValueError):
                read(text=t)
