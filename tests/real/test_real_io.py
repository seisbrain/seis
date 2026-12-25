"""REAL's files: :mod:`seis.associate.real.io` and
:mod:`seis.associate.real.compat`."""

from __future__ import annotations

import io as pyio
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from real_helpers import constant_table, picks, stations

from seis.associate.real import compat
from seis.associate.real import io as rio

VENDOR = Path(__file__).resolve().parents[2] / "vendor" / "real"
DATE = "2016-10-14"


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """REAL's inputs of a synthetic network: station list, pick directory and
    the events."""
    root = tmp_path_factory.mktemp("real")
    st = stations()
    pk, ev = picks(st, 6, false_picks=30)
    st = st.rename(columns={"code": "station"})
    rio.write_stations(st, root / "station.dat")
    table = st.set_index("id")
    day = np.datetime64(DATE, "ns")
    rows = table.loc[pk["station"]]
    pick_table = pd.DataFrame(
        {
            "network": rows["network"].to_numpy(),
            "station": rows["station"].to_numpy(),
            "phase_hint": pk["phase"].to_numpy(),
            "time": day
            + np.round(pk["time"].to_numpy() * 1e9).astype("timedelta64[ns]"),
            "probability": np.linspace(0.5, 1.0, len(pk)),
        }
    )
    rio.write_picks(pick_table, root / "picks", date=DATE)
    return root, st, pick_table, ev


class TestStations:
    def test_round_trip(self, files, tmp_path):
        root, st, _, _ = files
        back = rio.read_stations(root / "station.dat")
        assert list(back.columns) == [
            "network", "station", "channel", "latitude", "longitude", "elevation"
        ]  # fmt: skip
        np.testing.assert_array_equal(back["latitude"], st["latitude"])
        assert (back["channel"] == "HHZ").all()
        rio.write_stations(back.assign(elevation=1234.5), tmp_path / "s.dat")
        again = rio.read_stations(tmp_path / "s.dat")
        assert again["elevation"].iloc[0] == pytest.approx(1234.5)

    def test_text_and_vendored(self):
        st = rio.read_stations(VENDOR / "demo_real" / "Data" / "station.dat")
        assert len(st) == 60 and set(st["network"]) == {"IV", "XO", "YR"}
        one = rio.read_stations(text="13.1 42.5 IV ABC HHZ 0.25\n")
        assert one["elevation"].iloc[0] == 250.0

    def test_rejects(self, tmp_path):
        st = pd.DataFrame(
            {"network": ["X Y"], "station": ["A"], "latitude": [1.0],
             "longitude": [2.0], "elevation": [0.0]}
        )  # fmt: skip
        with pytest.raises(ValueError, match="words"):
            rio.write_stations(st, tmp_path / "s.dat")
        with pytest.raises(ValueError, match="elevation"):
            rio.write_stations(st.drop(columns="elevation"), tmp_path / "s.dat")
        with pytest.raises(ValueError):
            rio.read_stations(text="13.1 42.5 IV\n")


class TestPicks:
    def test_round_trip(self, files):
        root, st, pick_table, _ = files
        back = rio.read_picks(root / "picks", st, date=DATE)
        assert len(back) == len(pick_table)
        assert set(back["phase_hint"]) == {"P", "S"}
        a = back.sort_values("time", ignore_index=True)
        b = pick_table.sort_values("time", ignore_index=True)
        assert (np.abs(a["time"] - b["time"]) < pd.Timedelta("1us")).all()
        np.testing.assert_allclose(np.sort(a["probability"]), np.sort(b["probability"]))
        assert (back["amplitude"] == 0).all() and (back["location"] == "").all()

    def test_no_files(self, files, tmp_path):
        _, st, _, _ = files
        empty = rio.read_picks(tmp_path, st, date=DATE)
        assert len(empty) == 0 and "probability" in empty.columns
        assert empty["time"].dtype == "datetime64[ns]"

    def test_write_skips_other_phases(self, tmp_path):
        pk = pd.DataFrame(
            {"network": ["X", "X"], "station": ["A", "A"], "phase_hint": ["Pg", "AMP"],
             "time": pd.to_datetime(["2016-10-14T00:00:01", "2016-10-14T00:00:02"])}
        )  # fmt: skip
        pk = pd.concat([pk.assign(evaluation_status=s) for s in ("final", "rejected")])
        rio.write_picks(pk, tmp_path / "p", date=np.datetime64("2016-10-14"))
        assert sorted(p.name for p in (tmp_path / "p").iterdir()) == ["X.A.P.txt"]
        assert (tmp_path / "p" / "X.A.P.txt").read_text() == "1.0 1.0 0.0\n"

    def test_writes_whole_directories(self, files, tmp_path):
        _, _, pick_table, _ = files
        rio.write_picks(pick_table, tmp_path / "p", date=DATE)
        with pytest.raises(FileExistsError):
            rio.write_picks(pick_table.iloc[:1], tmp_path / "p", date=DATE)
        for code in ("a/b", "..", ""):
            with pytest.raises(ValueError, match="path separators"):
                rio.write_picks(
                    pick_table.assign(station=code), tmp_path / "q", date=DATE
                )
        assert not (tmp_path / "q").exists()

    def test_rejects(self, files, tmp_path):
        _, st, pick_table, _ = files
        with pytest.raises(ValueError, match="not a date"):
            rio.write_picks(pick_table, tmp_path, date=None)
        with pytest.raises(ValueError, match="time"):
            rio.write_picks(pick_table.drop(columns="time"), tmp_path, date=DATE)
        (tmp_path / "XX.S00.P.txt").write_text("1 2\n")
        with pytest.raises(ValueError):
            rio.read_picks(tmp_path, st, date=DATE)


class TestTravelTimeTable:
    def test_vendored(self):
        t = rio.read_travel_time_table(
            VENDOR / "demo_real" / "REAL" / "tt_db" / "ttdb.txt"
        )
        assert t.groupby("phase").size().to_dict() == {"P": 140 * 21, "S": 140 * 21}
        assert t["distance"].nunique() == 140 and t["depth"].nunique() == 21
        assert t["depth"][140] == 1_000.0
        assert t["distance"][0] == pytest.approx(1_111.9)
        assert t["phase_name"][0] in ("p", "P")

    def test_round_trip(self, tmp_path):
        t = constant_table(5_000.0, 2_000.0)
        rio.write_travel_time_table(t, tmp_path / "tt.txt")
        back = rio.read_travel_time_table(tmp_path / "tt.txt")
        for v in ("travel_time", "ray_parameter", "vertical_slowness"):
            np.testing.assert_allclose(back[v], t[v], rtol=1e-12, atol=1e-15)
        for v in ("distance", "depth"):
            np.testing.assert_allclose(back[v], t[v], rtol=1e-12)
        assert (back["phase"] == t["phase"]).all()
        buf = pyio.BytesIO()
        rio.write_travel_time_table(t, buf)
        assert buf.getvalue().decode().splitlines()[0].endswith(" P S")
        # the file's own phase names, and the same file from rows in any order
        named = back.assign(phase_name=back["phase"].str.lower())
        rio.write_travel_time_table(named, tmp_path / "again.txt")
        again = (tmp_path / "again.txt").read_text()
        assert again.splitlines()[-1].endswith(" p s")
        rio.write_travel_time_table(named[::-1], tmp_path / "again.txt")
        assert (tmp_path / "again.txt").read_text() == again

    @pytest.mark.parametrize(
        "text",
        [
            "0.01 0 1 2 3 4 5 6 P S\n0.02 0 1 2 3 4 5 6 P S\n0.01 1 1 2 3 4 5 6 P S\n",
            "0.01 0 1 2 3 4 5 6 P S\n0.02 0 1 2 3 4 5 6 P S\n"
            "0.03 1 1 2 3 4 5 6 P S\n0.04 1 1 2 3 4 5 6 P S\n",
            "0.02 0 1 2 3 4 5 6 P S\n0.01 0 1 2 3 4 5 6 P S\n"
            "0.02 1 1 2 3 4 5 6 P S\n0.01 1 1 2 3 4 5 6 P S\n",
            "",
        ],
    )
    def test_rejects_irregular(self, text):
        with pytest.raises(ValueError, match="grid"):
            rio.read_travel_time_table(text=text)

    def test_rejects_other_tables(self, tmp_path):
        t = constant_table(5_000.0, 2_000.0)
        with pytest.raises(ValueError, match="table has no column travel_time"):
            rio.write_travel_time_table(t.drop(columns="travel_time"), tmp_path / "x")
        with pytest.raises(TypeError, match=r"pandas\.DataFrame .* not dict"):
            rio.write_travel_time_table(t.to_dict(), tmp_path / "x")
        at = (t["phase"] == "S") & (t["distance"] == 2_000.0) & (t["depth"] == 1_000.0)
        node = r"S at distance 2000 m and depth 1000 m"
        slopes = t.drop(columns=["vertical_slowness", "takeoff_angle"], errors="ignore")
        for table, match in (
            (slopes, r"no column vertical_slowness \(or takeoff_angle\)"),
            (t[t["phase"] == "P"], r"no phase \['S'\]"),
            (t.assign(depth=t["depth"].mask(at)), "depth must be finite"),
            (t[~at], f"not a full grid: it has no row of {node}"),
            (pd.concat([t, t[at]]), f"it has more than one row of {node}"),
            (
                t.assign(travel_time=t["travel_time"].mask(at)),
                "S travel_time is nan .*without an arrival",
            ),
        ):
            with pytest.raises(ValueError, match=match):
                rio.write_travel_time_table(table, tmp_path / "x")


@pytest.fixture(scope="module")
def run(files, tmp_path_factory):
    root, _, _, _ = files
    out = tmp_path_factory.mktemp("out")
    compat.run(
        root / "station.dat",
        root / "picks",
        D="2016/10/14/42.0",
        R="0.15/20/0.02/2/5",
        V="6.0/3.5",
        S="3/2/8/2/0.5/0.1/1.2/0",
        directory=out,
    )
    return out


class TestCompat:
    def test_finds_the_events(self, run, files):
        _, _, _, ev = files
        cat = rio.read_catalog_sel(run / "catalog_sel.txt")
        assert len(cat) == 6
        seconds = (cat["time"] - pd.Timestamp(DATE)).dt.total_seconds()
        np.testing.assert_allclose(seconds, ev["time"], atol=0.5)
        assert cat["magnitude"].isna().all()
        events, picks_ = rio.read_phase_sel(run / "phase_sel.txt")
        pd.testing.assert_frame_equal(events, cat)
        assert len(picks_) == cat["n_picks"].sum()
        assert set(picks_["phase"]) == {"P", "S"}
        assert (picks_["time"] > events["time"].to_numpy()[picks_["event_idx"]]).all()
        hypo = rio.read_hypoloc_sa(run / "hypolocSA.dat")
        np.testing.assert_allclose(hypo["latitude"], ev["latitude"], atol=0.01)
        np.testing.assert_allclose(hypo["depth"], ev["depth"], atol=2_000.0)
        assert (hypo["rms"] < 0.1).all() and (hypo["magnitude"] == 0).all()
        hev, hpk = rio.read_hypophase(run / "hypophase.dat")
        np.testing.assert_array_equal(hev["latitude"], hypo["latitude"])
        assert len(hpk) == len(picks_)
        np.testing.assert_allclose(
            (hpk["time"] - picks_["time"]).dt.total_seconds(), 0.0, atol=0.0015
        )

    def test_table_and_options(self, files, tmp_path):
        root, _, _, ev = files
        tt = tmp_path / "tt.txt"
        rio.write_travel_time_table(
            constant_table(),
            tt,
        )
        compat.run(
            root / "station.dat",
            root / "picks",
            tt,
            D="2016/10/14",
            R="0.15/20/0.02/2/5/300/1.0/42.0/13.0",
            V="6.0/3.5/5.0/3.0/1",
            S="3/2/8/2/0.5/0.1/1.2/0/0.5/4/0",
            G=f"{150 / 111.19}/30/{1 / 111.19}/1",
            directory=tmp_path,
            seed=3,
        )
        assert len(rio.read_catalog_sel(tmp_path / "catalog_sel.txt")) == len(ev)

    def test_stations_without_picks_are_dropped(self, files, tmp_path):
        root, _, _, _ = files
        extra = (root / "station.dat").read_text() + "13.5 42.5 ZZ NONE HHZ 0.0\n"
        (tmp_path / "station.dat").write_text(extra)
        compat.run(
            tmp_path / "station.dat",
            root / "picks",
            D="2016/10/14/42.0",
            R="0.15/20/0.02/2/5",
            V="6.0/3.5",
            S="3/2/8/2/0.5/0.1/1.2/0",
            directory=tmp_path,
        )
        assert len(rio.read_catalog_sel(tmp_path / "catalog_sel.txt")) == 6

    def test_no_picks_writes_empty_files(self, files, tmp_path):
        root, _, _, _ = files
        compat.run(
            root / "station.dat",
            tmp_path,
            D="2016/10/14/42.0",
            R="0.15/20/0.02/2/5",
            V="6.0/3.5",
            S="3/2/8/2/0.5/0.1/1.2",
            directory=tmp_path / "out",
        )
        assert all((tmp_path / "out" / f).read_text() == "" for f in compat.FILES)

    def test_scan_reads_as_sscanf(self):
        assert compat._scan("R", "0.1/20/0.04/2/5") == [0.1, 20.0, 0.04, 2.0, 5.0]
        assert compat._scan("S", "3/2/8/2/0.5/0.1/1.2/9.5x/1") == [
            3, 2, 8, 2, 0.5, 0.1, 1.2, 9.5
        ]  # fmt: skip
        with pytest.raises(ValueError, match="read 3"):
            compat._scan("S", "3/2/8.5/2/0.5/0.1/1.2")
        assert compat._scan("V", " 6.2/ 3.3/x") == [6.2, 3.3]
        assert compat._scan("R", "1e-1/2E1/.5/2./5/inf") == [
            0.1,
            20.0,
            0.5,
            2.0,
            5.0,
            np.inf,
        ]

    @pytest.mark.parametrize(
        ("kw", "match"),
        [
            ({"S": "3/2/8/2/0.5/0.1/1.2"[:9]}, "fields"),
            ({"R": "0.1/20/0.04/2/5/360/1/42"}, "latref0"),
            ({"S": "3/2/8/2/0.5/0.1/1.2/0/0.5/4/1"}, "ires"),
            ({"G": "1/20/0.01/1"}, "together"),
        ],
    )
    def test_rejects(self, files, tmp_path, kw, match):
        root, _, _, _ = files
        args = {
            "D": "2016/10/14/42.0",
            "R": "0.15/20/0.02/2/5",
            "V": "6.0/3.5",
            "S": "3/2/8/2/0.5/0.1/1.2",
        }
        with pytest.raises(ValueError, match=match):
            compat.run(root / "station.dat", root / "picks", **{**args, **kw},
                       directory=tmp_path)  # fmt: skip

    def test_negative_counts_are_zero(self):
        s = compat._settings(
            [2016, 10, 14], [0.1, 20, 0.04, 2, 5], [-1, 2, 3, 4, 0.5, 0.1, 1.2], [6, 3]
        )
        assert s["min_p_picks"] == 0 and s["latitude_center"] == 0.0
        assert s["ielev"] is False and s["s_vp0"] == 1e6

    def test_centre_sentinels(self):
        """REAL's -10000/-10000 centre means the initiating station."""
        r = [0.1, 20, 0.04, 2, 5, 360, 1.0]
        args = ([2016, 10, 14], None, [3, 2, 8, 2, 0.5, 0.1, 1.2], [6, 3])
        auto = compat._settings(args[0], [*r, -10000, -10000], *args[2:])
        assert not {"latref0", "lonref0"} & auto.keys()
        fixed = compat._settings(args[0], [*r, 42.7, 13.2], *args[2:])
        assert (fixed["latref0"], fixed["lonref0"]) == (42.7, 13.2)

    @pytest.mark.parametrize(
        ("t", "expected"),
        [
            (-1.25, ("2016 10 13", 23, 59, 58.75)),
            (86400 * 18 + 3661.5, ("2016 11 01", 1, 1, 1.5)),
            (-86400 * 287 - 0.5, ("2015 12 31", 23, 59, 59.5)),
        ],
    )
    def test_clock_on_calendar_dates(self, t, expected):
        date, hh, mm, ss = compat._clock(np.datetime64("2016-10-14"), t)
        assert (date, hh, mm) == expected[:3] and ss == pytest.approx(expected[3])


class TestOutputReaders:
    def test_month_end(self):
        line = (
            "    1   2016 10 32 00:00:09.048        9.048  0.2871 42.8176  13.2261"
            "   8.00   -inf   nan  34  32  66  22  29.67\n"
        )
        cat = rio.read_catalog_sel(text=line)
        assert cat["time"].iloc[0] == pd.Timestamp("2016-11-01T00:00:09.048")
        assert cat["depth"].iloc[0] == 8_000.0 and cat["magnitude"].iloc[0] == -np.inf
