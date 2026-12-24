"""The shared map projection (``seis.core.proj``)."""

from __future__ import annotations

import math
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from obspy.geodetics import gps2dist_azimuth

from seis.core.proj import Projection, _centre_projection, as_projection
from seis.test import assert_runs_on_seis_pool

NLL_TRANS = [
    "NONE",
    "SIMPLE 40 -120 30",
    "SDC 40 -120 -10",
    "AZIMUTHAL_EQUIDIST WGS-84 40 -120 15",
    "AZIMUTHAL_EQUIDIST GRS-80 -33.5 151.2 0",
    "LAMBERT WGS-84 35 -118 33.5 36.5 -15",
    "TRANS_MERC WGS-84 35 -118 20",
    "TRANS_MERC Clarke-1880 50 10 -30 1 300000 0.9996",
]
PROJ = [
    ("tmerc", "WGS84", 35.0, -118.0, 20.0, None),
    ("aeqd", "GRS80", 40.0, -120.0, -5.0, None),
    ("merc", "clrk66", 10.0, 30.0, 0.0, None),
    ("lcc", "intl", 45.0, 5.0, 12.0, (43.0, 47.0)),
]
LAT = np.array([39.5, 40.0, 40.3, 34.2, 35.5, 50.6])
LON = np.array([-120.4, -120.0, -119.8, -118.9, -117.5, 11.0])


def _same(a, b):
    """Bit-identical, NaN equal to NaN."""
    a, b = np.asarray(a), np.asarray(b)
    return np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("trans", NLL_TRANS[:5])
def test_nonlinloc_kinds_round_trip(trans):
    """NonLinLoc's kinds (NonLinLoc's own projection since it moved here;
    against the C original in ``crates/seis-nonlinloc/tests/grids.rs``)."""
    p = Projection.from_trans(trans)
    x, y = p.to_xy(LAT, LON)
    lat, lon = p.to_latlon(x, y)
    np.testing.assert_allclose(lat, LAT, atol=1e-6)
    np.testing.assert_allclose(lon, LON, atol=1e-6)
    assert p.trans is not None and Projection.from_trans(p.trans) == p
    assert Projection.from_trans(p.transform) == p
    assert p.ellipsoid_table in ("nonlinloc", None)


@pytest.mark.parametrize(
    "trans, lat, lon, x, y, tol",
    [
        # NonLinLoc's C map_project.c (TRANS_MERC, LAMBERT), linked and run
        # on these points; transverse Mercator differs in the last digits
        # because NonLinLoc's series is replaced by Krueger's (PORTING)
        ("TRANS_MERC WGS-84 35 -118 0", 35.5, -117.5, 45.364885418741871,
         55.587526018618604, 1e-6),
        ("TRANS_MERC WGS-84 35 -118 0", 34.2, -118.9, -82.952204279383551,
         -88.380399215631186, 1e-6),
        ("TRANS_MERC WGS-84 35 -118 20 1 500000 0.9996", 35.5, -117.5,
         531.462755639076818, -134.305276061622180, 1e-6),
        ("TRANS_MERC Clarke-1880 50 10 -30 1 300000 0.9996", 50.6, 11.0,
         287.503856207643935, 243.576856463776295, 1e-6),
        ("LAMBERT WGS-84 35 -118 33.5 36.5 -15", 35.5, -117.5,
         29.423415303487495, 65.412051616985124, 1e-9),
        ("LAMBERT Clarke-1880 40.7804 15.4155 43.1993 44.9961 0", 41.2, 16.0,
         49.085310383511469, 46.833053251020608, 1e-9),
    ],
)  # fmt: skip
def test_trans_merc_and_lambert_match_nonlinloc_c(trans, lat, lon, x, y, tol):
    # x and y are NonLinLoc's km; seis's are metres
    p = Projection.from_trans(trans)
    px, py = p.to_xy(lat, lon)
    assert abs(px / 1000 - x) < tol and abs(py / 1000 - y) < tol
    assert Projection.from_trans(p.trans) == p
    assert Projection.from_trans(p.transform).to_xy(lat, lon) == pytest.approx(
        (x * 1000, y * 1000), abs=1e-2
    )


@pytest.mark.parametrize("args", PROJ)
def test_proj_kinds(args):
    # (bit identity with GrowClust's former projections: seis-core's
    # growclust_kinds_are_bit_identical and GrowClust's golden digests)
    p = Projection.from_proj(*args)
    x, y = p.to_xy(LAT, LON)
    lat, lon = p.to_latlon(x, y)
    np.testing.assert_allclose(lat, LAT, atol=1e-9)
    np.testing.assert_allclose(lon, LON, atol=1e-9)
    assert p.kind == args[0] and p.ellipsoid == args[1]
    assert p.ellipsoid_table == "proj"
    assert p.parallels == args[5]
    assert p.latitude == args[2] and p.longitude == args[3] and p.rotation == args[4]


def test_transverse_mercator_scale_and_false_easting():
    p = Projection.from_proj(
        "tmerc", "WGS84", 36, -117, scale=0.9996, false_easting=500000.0
    )
    # PROJ 9.5.1: +proj=tmerc +lat_0=36 +lon_0=-117 +k_0=0.9996 +x_0=500000
    x, y = p.to_xy([36.5, 35.4], [-117.5, -116.2])
    np.testing.assert_allclose(
        x, [455222.2001952508, 572645.0758234498], atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(
        y, [55575.84742478494, -66251.6442119232], atol=1e-6, rtol=0
    )
    assert (p.scale, p.false_easting) == (0.9996, 500000.0)
    # NonLinLoc's TRANS_MERC with its own ellipsoid table
    nll = Projection.from_trans("TRANS_MERC WGS-84 36 -117 0 1 500000 0.9996")
    assert (nll.scale, nll.false_easting) == (0.9996, 500000.0)
    assert nll.trans == "TRANS_MERC WGS-84 36 -117 0 1 500000 0.9996"
    assert nll != p and nll.a == p.a and nll.f != p.f
    with pytest.raises(ValueError, match="tmerc"):
        Projection.from_proj("aeqd", "WGS84", 0, 0, scale=0.9)
    with pytest.raises(
        ValueError, match="at most 10000000 m in magnitude, got 20000000 m"
    ):
        Projection.from_proj("tmerc", "WGS84", 0, 0, false_easting=2e7)


def test_text_form_is_lossless_and_projections_pickle():
    projections = [Projection.from_trans(t) for t in NLL_TRANS]
    projections += [Projection.from_proj(*a) for a in PROJ]
    projections.append(
        Projection.from_proj(
            "tmerc", "sphere", 0.1 + 0.2, 1 / 3, -7.25, scale=0.9996, false_easting=0.3
        )
    )
    for p in projections:
        text = p.to_string()
        q = Projection.from_string(text)
        assert q == p and hash(q) == hash(p) and q.to_string() == text
        assert pickle.loads(pickle.dumps(p)) == p
        assert repr(p) == f'Projection.from_string("{text}")'
        assert as_projection(text) == p
    assert len(set(projections)) == len(projections)


def test_proj_names_have_no_nonlinloc_form():
    for args in PROJ:
        p = Projection.from_proj(*args)
        assert p.trans is None and p.transform is None


def test_attributes():
    p = Projection.from_trans("NONE")
    assert p.kind == "identity" and p.ellipsoid is None and p.a is None
    assert p.f is None and p.ellipsoid_table is None and p.parallels is None
    assert p.trans == "NONE"
    assert Projection.from_trans("SIMPLE 1 2 3").kind == "simple"
    lam = Projection.from_trans("LAMBERT WGS-84 35 -118 33.5 36.5 -15")
    assert lam.kind == "lcc" and lam.parallels == (33.5, 36.5)
    assert lam.a == 6378137.0 and lam.rotation == -15.0


def test_as_projection():
    p = Projection.from_trans("SIMPLE 1 2 3")
    assert as_projection(None) is None and as_projection(p) is p
    assert as_projection("SIMPLE 1 2 3") == p
    assert as_projection("TRANSFORM  SIMPLE LatOrig 1 LongOrig 2 RotCW 3") == p
    with pytest.raises(ValueError, match="not int"):
        as_projection(3)


@pytest.mark.parametrize(
    "call",
    [
        lambda: Projection.from_trans("LAMBERT 1 2 3"),
        lambda: Projection.from_trans("AZIMUTHAL_EQUIDIST Moon 1 2 3"),
        lambda: Projection.from_trans("SIMPLE 95 0 0"),
        lambda: Projection.from_trans("TRANSFORM  BOGUS"),
        lambda: Projection.from_proj("utm", "WGS84", 0, 0),
        lambda: Projection.from_proj("tmerc", "nope", 0, 0),
        lambda: Projection.from_proj("lcc", "WGS84", 0, 0),
        lambda: Projection.from_string("simple lat0=1"),
        lambda: Projection.from_string(""),
    ],
)
def test_errors(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.parametrize(
    "text",
    [
        "TRANS AZIMUTHAL_EQUIDIST WGS-84 41.5 -109.5 0",
        "AZIMUTHAL_EQUIDIST WGS-84 41.5 -109.5 0",
        "NONE",
    ],
)
def test_from_string_names_from_trans_for_trans_text(text):
    """NonLinLoc TRANS text in from_string points to from_trans (Green
    River case study), which reads it."""
    with pytest.raises(ValueError, match=r"NonLinLoc TRANS text.*from_trans\(\)"):
        Projection.from_string(text)
    Projection.from_trans(text)


def test_a_network_as_wide_as_the_globe_has_no_default_map():
    lat, lon = np.array([0.0, 10.0, 60.0]), np.array([0.0, 176.0, 90.0])
    with pytest.raises(ValueError, match=r"^stations: 1 too far .* \(23.33, 89.87"):
        _centre_projection(lat, lon)
    assert _centre_projection(lat[1:], lon[1:]).kind == "tmerc"


@pytest.mark.parametrize("lat", [0.0, 20.0, 40.0, 65.0, -41.0])
def test_the_default_map_keeps_distances(lat):
    """Against geodesics, some 100 km from the middle of the stations, and from a
    place 300 km east of it."""
    frame = _centre_projection(np.array([lat - 1.0, lat + 1.0]), np.array([24.0, 26.0]))
    stretch = 1.0 / math.cos(math.radians(lat))
    for east, tolerance in ((0.0, 5e-5), (2.7 * stretch, 1.7e-3)):
        for north, side in ((0.9, 0.0), (0.0, 0.9), (0.7, -0.6), (-0.6, 0.7)):
            ends = [lat, 25.0 + east], [lat + north, 25.0 + east + side * stretch]
            x, y = frame.to_xy(*np.transpose(ends))
            truth = gps2dist_azimuth(*ends[0], *ends[1])[0]
            assert math.hypot(*np.diff([x, y]).ravel()) == pytest.approx(
                truth, rel=tolerance
            )


def test_arrays_broadcast_and_scalars():
    p = Projection.from_trans("AZIMUTHAL_EQUIDIST WGS-84 40 -120 0")
    x, y = p.to_xy(40.1, -120.0)
    assert x.shape == () and y == pytest.approx(11120.0, rel=0.01)
    x, y = p.to_xy([[40.0], [40.1]], [-120.1, -120.0, -119.9])
    assert x.shape == (2, 3)
    ref = p.to_xy(np.repeat([40.0, 40.1], 3), np.tile([-120.1, -120.0, -119.9], 2))
    assert _same(x.ravel(), ref[0]) and _same(y.ravel(), ref[1])
    lat, _ = p.to_latlon(np.zeros((2, 2)), 0.0)
    assert lat.shape == (2, 2) and np.all(lat == 40.0)
    assert p.to_xy(np.array([]), np.array([]))[0].shape == (0,)
    with pytest.raises(ValueError, match="different shapes"):
        p.to_xy([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="numbers"):
        p.to_xy(["a"], [1.0])
    with pytest.raises(ValueError, match="elements"):
        p.to_xy(np.zeros(2), np.zeros(3))


def test_zero_copy_inputs_and_outputs():
    p = Projection.from_trans("SIMPLE 40 -120 0")
    lat, lon = np.full(5, 40.0), np.full(5, -120.0)
    x, y, addresses = p.to_xy(lat, lon, _debug_input_addresses=True)
    assert addresses == {"latitude": lat.ctypes.data, "longitude": lon.ctypes.data}
    for a in (x, y):
        assert a.flags.owndata is False and a.base is not None
    # strided inputs are read in place
    strided = np.full(10, 40.0)[::2]
    *_, addresses = p.to_latlon(strided, lon, _debug_input_addresses=True)
    assert addresses["x"] == strided.ctypes.data


_THREADS_SCRIPT = """
import hashlib, numpy as np
from seis._seis.common import _testing
from seis.core.proj import Projection
lat = np.linspace(30, 40, 10001)
lon = np.linspace(-125, -110, 10001)
h = hashlib.sha256()
for p in (
    Projection.from_trans("LAMBERT WGS-84 35 -118 33.5 36.5 -15"),
    Projection.from_proj("aeqd", "GRS80", 40.0, -120.0, -5.0),
):
    x, y = p.to_xy(lat, lon)
    for a in (x, y, *p.to_latlon(x, y)):
        h.update(a.tobytes())
print(_testing._pool_threads(), h.hexdigest())
"""


@pytest.mark.parametrize("threads", [2, 4])
def test_thread_count_does_not_change_results(threads):
    """Each point is independent: one thread and several give the same bits
    (each run in a new process, whose pool has the requested size)."""

    def run(n):
        out = subprocess.run(
            [sys.executable, "-c", _THREADS_SCRIPT],
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "RAYON_NUM_THREADS": str(n)},
            check=True,
        )
        pool, digest = out.stdout.split()
        assert int(pool) == n
        return digest

    assert run(threads) == run(1)


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_projection_runs_on_seis_pool():
    """The projection itself (nothing asks for the pool first) runs on
    seis's pool, not rayon's global one."""
    assert_runs_on_seis_pool(
        "import numpy as np\n"
        "from seis.core.proj import Projection\n"
        "p = Projection.from_trans('LAMBERT WGS-84 35 -118 33.5 36.5 -15')\n"
        "p.to_xy(np.linspace(30, 40, 10001), np.linspace(-125, -110, 10001))\n",
        threads=3,
    )


finite = st.floats(allow_nan=True, allow_infinity=True)


@settings(max_examples=200, deadline=None)
@given(
    kind=st.sampled_from(NLL_TRANS + [";".join(map(str, a[:5])) for a in PROJ]),
    lat=st.lists(finite, max_size=5),
    lon=st.lists(finite, max_size=5),
)
def test_any_floats_never_crash(kind, lat, lon):
    if ";" in kind:
        k, e, a, b, r = kind.split(";")
        p = Projection.from_proj(
            k, e, float(a), float(b), float(r), (43.0, 47.0) if k == "lcc" else None
        )
    else:
        p = Projection.from_trans(kind)
    n = min(len(lat), len(lon))
    lat, lon = np.array(lat[:n]), np.array(lon[:n])
    x, y = p.to_xy(lat, lon)
    p.to_latlon(x, y)
    assert x.shape == (n,)


@settings(max_examples=200, deadline=None)
@given(text=st.text(max_size=80))
def test_any_text_raises_value_error_or_parses(text):
    for parse in (Projection.from_string, Projection.from_trans):
        try:
            p = parse(text)
        except ValueError:
            continue
        assert Projection.from_string(p.to_string()) == p


def test_round_trip_statistics():
    """Forward then inverse recovers random points (a seeded sample: the
    statistic does not depend on hypothesis's example sequence)."""
    rng = np.random.default_rng(7)
    lat = rng.uniform(30, 50, 2000)
    lon = rng.uniform(-130, -110, 2000)
    for p in [Projection.from_trans(t) for t in NLL_TRANS[1:6]] + [
        Projection.from_proj("aeqd", "WGS84", 40, -120, 10)
    ]:
        x, y = p.to_xy(lat, lon)
        lat2, lon2 = p.to_latlon(x, y)
        err = np.hypot(lat2 - lat, (lon2 - lon) * math.cos(math.radians(40)))
        assert np.max(err) < 1e-6, p


def test_rotation_turns_the_axes_counter_clockwise():
    """
    With ``SIMPLE 0 0 30`` north lies 30 degrees clockwise from y, so y points
    to azimuth 330 and x to 60 (conventions.qmd, Local Cartesian
    coordinates).
    """
    p = Projection.from_trans("SIMPLE 0.0 0.0 30.0")
    north = np.array(p.to_xy(0.05, 0.0))
    east = np.array(p.to_xy(0.0, 0.05))
    assert math.degrees(math.atan2(*north)) == pytest.approx(30.0)
    assert math.degrees(math.atan2(*east)) == pytest.approx(120.0)
