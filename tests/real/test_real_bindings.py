"""The Rust bindings ``seis._seis.real``: settings, tables, validation, zero
copy, fuzzing and thread-count determinism."""

from __future__ import annotations

import contextlib
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays as np_arrays
from real_helpers import FAST, VP, VS, arrays, picks, stations
from seis._seis import real as R
from shared import run_with_threads

from seis.test import assert_runs_on_seis_pool

F, INT = np.float64, np.int64


@pytest.fixture(scope="module")
def case():
    st_ = stations()
    pk, ev = picks(st_, 6, false_picks=30)
    return st_, pk, ev


def _run(case, **kw):
    st_, pk, _ = case
    return R.associate(**arrays(st_, pk), model=(VP, VS), **{**FAST, **kw})


def _table(**kw):
    """A straight-ray table (SI) to 1.2 degrees and 30 km."""
    x = np.arange(0.0, 133_000.0, 1_000.0)
    z = np.arange(0.0, 31_000.0, 1_000.0)
    zz, xx = np.meshgrid(z, x, indexing="ij")
    r = np.hypot(xx, zz)
    cx = np.divide(xx, r, out=np.zeros_like(r), where=r > 0)
    cz = np.divide(zz, r, out=np.zeros_like(r), where=r > 0)
    cols = [xx, zz, r / VP, r / VS, cx / VP, cx / VS, cz / VP, cz / VS]
    return R.TravelTimeTable(*(c.ravel() for c in cols), **kw)


class TestSettings:
    def test_defaults(self):
        d = R.DEFAULTS
        assert (d["min_p_picks"], d["min_s_picks"], d["min_picks"]) == (3, 0, 8)
        assert d["max_time_spread"] == 0.5 and d["drt"] == 0.0
        assert d["max_depth"] == 20_000.0 and d["depth_spacing"] == 2_000.0
        # what no option with a default or setting is
        assert not {"search_radius", "legacy_real"} & d.keys()
        assert R.M_PER_DEGREE == 111_190.0

    def test_check_params(self):
        R.check_params(search_radius=10_000.0, legacy_real=True)
        R.check_params(search_radius=0.1, _native=True)
        with pytest.raises(TypeError, match="unexpected keyword"):
            R.check_params(nonsense=1)
        with pytest.raises(ValueError, match="search_radius: must be given"):
            R.check_params()

    @pytest.mark.parametrize(
        "kw",
        [
            {"search_radius": -1.0},
            {"horizontal_spacing": 0.0},
            {"depth_spacing": np.nan},
            {"max_depth": -5.0},
            {"max_time_spread": -1.0},
            {"rsel": np.inf},
            {"SAcoef": 1.5},
            {"SAnum": 10**9},
            {"gap": -1.0},
            {"vp0": 0.0},
            {"latref0": 95.0, "lonref0": 0.0},
            {"latitude_center": 91.0},
            {"tint": -1.0},
            {"search_radius": "far"},
        ],
    )
    def test_bad_values(self, kw):
        with pytest.raises((ValueError, TypeError)):
            R.check_params(**{"search_radius": 1e4, **kw})


class TestTable:
    def test_properties(self):
        t = _table()
        assert len(t) == 133 * 31 and t.regular
        assert "TravelTimeTable(" in repr(t)
        g = t.g()
        assert g[0] == pytest.approx(132_000.0) and g[1] == pytest.approx(30_000.0)
        gn = t.g(_native=True)
        assert gn[1] == pytest.approx(30.0) and gn[0] == pytest.approx(132 / 111.19)

    def test_given_g(self):
        t = _table(g=(100_000.0, 20_000.0, 1_000.0, 1_000.0))
        assert t.g()[0] == pytest.approx(100_000.0)

    def test_rejects(self):
        n = 133 * 31
        cols = [np.zeros(n)] * 8
        with pytest.raises(ValueError):
            R.TravelTimeTable(*cols)
        with pytest.raises(ValueError, match="elements"):
            R.TravelTimeTable(*cols[:7], np.zeros(3))

    def test_irregular_only_native(self):
        x = np.array([0.01, 0.02, 0.05, 0.01, 0.02, 0.05])
        z = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        v = np.ones(6)
        with pytest.raises(ValueError):
            R.TravelTimeTable(x, z, v, v, v, v, v, v, _native=True)
        t = R.TravelTimeTable(
            x, z, v, v, v, v, v, v, g=(0.05, 1, 0.01, 1), _native=True, _irregular=True
        )
        assert not t.regular

    def test_table_model_matches_homogeneous(self, case):
        a = _run(case, SAnum=0)
        st_, pk, _ = case
        b = R.associate(
            **arrays(st_, pk), model=_table(), vp0=VP, vs0=VS, **{**FAST, "SAnum": 0}
        )
        assert len(a["time"]) == len(b["time"]) == 6
        np.testing.assert_allclose(a["latitude"], b["latitude"], atol=0.02)
        np.testing.assert_array_equal(a["n_picks"], b["n_picks"])

    def test_table_needs_window_velocities(self, case):
        st_, pk, _ = case
        with pytest.raises(ValueError, match="vp0"):
            R.associate(**arrays(st_, pk), model=_table(), **FAST)


class TestAssociate:
    def test_finds_the_events(self, case):
        _, _, ev = case
        out = _run(case)
        assert len(out["time"]) == len(ev)
        np.testing.assert_allclose(out["time"], ev["time"], atol=0.05)
        np.testing.assert_allclose(out["latitude"], ev["latitude"], atol=0.01)
        np.testing.assert_allclose(out["depth"], ev["depth"], atol=1_500.0)
        assert len(out["pick_event"]) == out["n_picks"].sum()
        assert out["resolved"]["grid_shape"] == (13, 12, 11)

    def test_legacy_finds_them_too(self, case):
        out = _run(case, legacy_real=True)
        assert len(out["time"]) == 6

    def test_outputs_are_moved(self, case):
        out = _run(case)
        for name, arr in out.items():
            if name != "resolved":
                assert arr.flags.owndata is False and arr.base is not None, name

    def test_inputs_are_not_copied(self, case):
        st_, pk, _ = case
        a = arrays(st_, pk)
        a["pick_weight"] = np.ones(len(pk))
        out = R.associate(**a, model=(VP, VS), **FAST, _debug_input_addresses=True)
        seen = out["_input_addresses"]
        for name, arr in a.items():
            assert seen[name] == arr.ctypes.data, name
        assert "_input_addresses" not in _run(case)

    def test_native_units(self, case):
        st_, pk, _ = case
        out = R.associate(
            **arrays(st_, pk),
            model=(VP / 1000, VS / 1000),
            search_radius=FAST["search_radius"] / 111_190.0,
            horizontal_spacing=FAST["horizontal_spacing"] / 111_190.0,
            SAnum=FAST["SAnum"],
            _native=True,
        )
        ref = _run(case)
        np.testing.assert_allclose(out["depth"] * 1000, ref["depth"], rtol=1e-9)
        assert out["resolved"]["vp0"] == pytest.approx(6.0)

    def test_station_codes(self, case):
        st_, pk, _ = case
        n = len(st_)
        out = R.associate(
            **arrays(st_, pk),
            model=(VP, VS),
            station_network=["XX"] * n,
            station_code=list(st_["code"]),
            **FAST,
        )
        assert len(out["time"]) == 6
        with pytest.raises(ValueError, match="station_code"):
            R.associate(**arrays(st_, pk), model=(VP, VS), station_code=["a"], **FAST)
        with pytest.raises(ValueError, match="station_network"):
            R.associate(**arrays(st_, pk), model=(VP, VS), station_network=3, **FAST)
        # text columns in any form, as in every binding; no missing code
        code = pa.array(list(st_["code"]), pa.large_string())
        for codes in (code, pd.Series(code, dtype="str"), code.to_numpy(False)):
            same = R.associate(
                **arrays(st_, pk), model=(VP, VS), station_code=codes, **FAST
            )
            np.testing.assert_array_equal(same["time"], out["time"])
        with pytest.raises(ValueError, match="station_code: must not hold missing"):
            R.associate(
                **arrays(st_, pk),
                model=(VP, VS),
                station_code=pa.nulls(n, pa.string()),
                **FAST,
            )

    def test_no_picks(self, case):
        st_, pk, _ = case
        out = R.associate(
            **arrays(st_, pk.iloc[:0]), model=(VP, VS), search_radius=35_000.0
        )
        assert all(len(v) == 0 for k, v in out.items() if k != "resolved")

    def test_no_stations(self):
        e = np.empty(0)
        out = R.associate(
            e,
            e,
            e,
            e,
            np.empty(0, INT),
            np.empty(0, INT),
            model=(VP, VS),
            search_radius=35_000.0,
        )
        assert len(out["time"]) == 0

    def test_seed_changes_only_the_relocation(self, case):
        a, b = _run(case, seed=1), _run(case, seed=2)
        np.testing.assert_array_equal(a["grid_time"], b["grid_time"])
        assert not np.array_equal(a["latitude"], b["latitude"])
        np.testing.assert_array_equal(a["latitude"], _run(case, seed=1)["latitude"])

    def test_no_annealing_keeps_the_grid_node(self, case):
        out = _run(case, SAnum=0)
        np.testing.assert_array_equal(out["latitude"], out["grid_latitude"])
        np.testing.assert_array_equal(out["time"], out["grid_time"])

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"pick_station": 99}, "station"),
            ({"pick_phase": 3}, "phase"),
            ({"pick_time": np.nan}, "finite"),
        ],
    )
    def test_rejects_bad_rows(self, case, change, match):
        st_, pk, _ = case
        a = arrays(st_, pk)
        ((name, value),) = change.items()
        a[name] = a[name].copy()
        a[name][3] = value
        with pytest.raises(ValueError, match=match):
            R.associate(**a, model=(VP, VS), **FAST)

    def test_rejects_mismatched_lengths(self, case):
        st_, pk, _ = case
        a = arrays(st_, pk)
        a["pick_phase"] = a["pick_phase"][:-1]
        with pytest.raises(ValueError, match="elements"):
            R.associate(**a, model=(VP, VS), search_radius=35_000.0)
        a = arrays(st_, pk)
        a["station_elevation"] = a["station_elevation"][:-1]
        with pytest.raises(ValueError, match="elements"):
            R.associate(**a, model=(VP, VS), search_radius=35_000.0)

    @pytest.mark.parametrize("model", [(VP,), (VP, "x"), "table", None])
    def test_rejects_bad_models(self, case, model):
        st_, pk, _ = case
        with pytest.raises(ValueError, match="model"):
            R.associate(**arrays(st_, pk), model=model, search_radius=35_000.0)

    def test_rejects_unknown_settings(self, case):
        with pytest.raises(TypeError, match="unexpected keyword"):
            _run(case, nonsense=1)


class TestParsers:
    def test_stations(self):
        d = R.parse_stations("13.1 42.5 IV ABC HHZ 0.5\n13.2 42.6 IV DEF HHZ -0.1\n")
        assert d["station"].to_pylist() == ["ABC", "DEF"]
        np.testing.assert_array_equal(d["elevation"], [0.5, -0.1])
        with pytest.raises(ValueError):
            R.parse_stations("13.1 42.5 IV ABC HHZ\n")

    def test_picks(self):
        d = R.parse_picks("1.5 0.9 0.1\n2.5 1.0 0.0\n")
        np.testing.assert_array_equal(d["time"], [1.5, 2.5])
        with pytest.raises(ValueError):
            R.parse_picks("1.5 0.9\n")

    def test_table(self):
        d = R.parse_table("0.01 0 1 2 3 4 5 6 P S\n")
        assert d["p_phase"].to_pylist() == ["P"] and d["s_vertical_slowness"][0] == 6.0
        with pytest.raises(ValueError):
            R.parse_table("0.01 0 1 2 3 4 5 P S\n")

    def test_outputs(self):
        line = (
            "    1   2016 10 14 00:00:09.048        9.048  0.2871 42.8176  13.2261"
            "   8.00  0.899 0.288  34  32  66  22  29.67\n"
        )
        pick = (
            "   IV    T1202     P      11.6100    2.5620 2.00e-01  0.0539  20.7071"
            "   0.4674\n"
        )
        c = R.parse_catalog(line)
        assert c["n_picks"][0] == 66 and c["second"][0] == pytest.approx(9.048)
        p = R.parse_phase_sel(line + pick)
        assert p["pick_station"].to_pylist() == ["T1202"] and p["pick_event"][0] == 0
        hypo = (
            "2016 10 14 00 00  9.067 42.8149  13.2131   8.500  0.90   66  29.675"
            "  0.243      1\n"
        )
        h = R.parse_hypoloc(hypo)
        assert h["rms"][0] == pytest.approx(0.243) and h["number"][0] == 1
        hp = R.parse_hypophase("# " + hypo.replace("   66  29.675  0.243", " 0 0 0"))
        assert len(hp["pick_event"]) == 0
        hp = R.parse_hypophase(
            "# 2016 10 14 00 00  9.067 42.8149  13.2131   8.500  0.90 0 0 0      1\n"
            "T1202   2.543 1 P\n"
        )
        assert hp["pick_travel_time"][0] == pytest.approx(2.543)
        for parse in (R.parse_catalog, R.parse_phase_sel, R.parse_hypoloc):
            with pytest.raises(ValueError):
                parse("1 2 3\n")
        with pytest.raises(ValueError):
            R.parse_hypophase("T1202 2.5 1 P\n")


@st.composite
def fuzz_case(draw):
    n_st = draw(st.integers(0, 6))
    n_pk = draw(st.integers(0, 30))
    floats = st.floats(allow_nan=True, allow_infinity=True, width=64)
    return dict(
        station_latitude=draw(
            np_arrays(F, n_st, elements=st.one_of(st.floats(41.5, 42.5), floats))
        ),
        station_longitude=draw(np_arrays(F, n_st, elements=st.floats(12.5, 13.5))),
        station_elevation=draw(np_arrays(F, n_st, elements=st.floats(-500, 3000))),
        pick_time=draw(
            np_arrays(F, n_pk, elements=st.one_of(st.floats(0, 200), floats))
        ),
        pick_station=draw(np_arrays(INT, n_pk, elements=st.integers(-1, n_st))),
        pick_phase=draw(np_arrays(INT, n_pk, elements=st.integers(-1, 2))),
        min_picks=draw(st.integers(0, 4)),
        min_p_picks=draw(st.integers(0, 2)),
        min_s_picks=draw(st.integers(0, 2)),
        min_p_and_s_picks=draw(st.integers(0, 2)),
        drt=draw(st.sampled_from([0.0, 0.5, np.nan])),
        legacy_real=draw(st.booleans()),
    )


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(fuzz_case())
def test_fuzz_never_crashes(kw):
    try:
        out = R.associate(**kw, model=(VP, VS), SAnum=20)
    except ValueError:
        return
    assert len(out["pick_event"]) == out["n_picks"].sum()


@settings(max_examples=150, deadline=None)
@given(text=st.text(max_size=300))
def test_fuzz_parsers(text):
    for parse in (
        R.parse_stations,
        R.parse_picks,
        R.parse_table,
        R.parse_catalog,
        R.parse_phase_sel,
        R.parse_hypoloc,
        R.parse_hypophase,
    ):
        with contextlib.suppress(ValueError):
            parse(text)


DETERMINISM = """
import pickle, sys
from real_helpers import FAST, VP, VS, arrays, picks, stations
from seis._seis import real as R
st = stations(6, 0.08)
pk, _ = picks(st, 30, gap=8.0, false_picks=80, noise=0.05)
out = {}
for legacy in (False, True):
    out[legacy] = dict(R.associate(**arrays(st, pk), model=(VP, VS), SAnum=300,
                                   search_radius=9000.0, legacy_real=legacy))
    out[legacy].pop("resolved")
pickle.dump(out, sys.stdout.buffer)
"""


def test_same_results_for_any_thread_count():
    runs = run_with_threads(
        DETERMINISM, threads=("1", "3", None), path=[os.path.dirname(__file__)]
    )
    assert all(len(r["time"]) > 20 for r in runs[0].values())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux /proc")
def test_runs_on_seis_pool():
    here = os.path.dirname(__file__)
    assert_runs_on_seis_pool(
        f"import sys; sys.path.insert(0, {here!r})\n"
        "from real_helpers import FAST, VP, VS, arrays, picks, stations\n"
        "from seis._seis import real as R\n"
        "st = stations()\n"
        "pk, _ = picks(st, 6)\n"
        "R.associate(**arrays(st, pk), model=(VP, VS), **FAST)\n"
    )
