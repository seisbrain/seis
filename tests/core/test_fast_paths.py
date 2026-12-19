"""
Tests of the vectorized paths for large inputs: phase kinds, differential
time tables, event tables without picks, and exact time conversions. Each
checks the fast path against the general rule it replaces.
"""

from __future__ import annotations

import datetime as dt
import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from _timing import best_time
from hypothesis import given, settings
from hypothesis import strategies as st
from obspy import UTCDateTime
from obspy.core import event as ev
from shared import as_kind

from seis.core import _frozen, select, times
from seis.core import _objects as O
from seis.core import _obspy as B
from seis.core import _relative as relative
from seis.core import tables as T
from seis.warnings import DuplicateWarning, EventSkippedWarning, TimeOutOfRangeWarning


def _phase_rule(hints) -> np.ndarray:
    """The per-value rule, written out: once stripped, the bare letter P or
    S in either case, or the capital letter and a g, n, b or * suffix in
    either case, is that kind; everything else is ""."""
    out = []
    for h in hints:
        text = ("" if h is None or h is pd.NA else str(h)).strip()
        if len(text) == 1 and text.upper() in ("P", "S"):
            out.append(text.upper())
        elif len(text) == 2 and text[0] in "PS" and text[1].lower() in "gnb*":
            out.append(text[0])
        else:
            out.append("")
    return np.array(out, dtype=object)


#: Hints and their kinds, for both paths.
PHASE_TABLE = {
    **{h: "P" for h in ("P", "p", "Pg", "Pn", "Pb", "P*", "PG", "PN", "PB")},
    **{h: "S" for h in ("S", "s", "Sg", "Sn", "Sb", "S*", "SG", "SN", "SB")},
    **{h: "P" for h in (" P", "P ", "\tPn\n", "\u00a0Pg", "Pg\u3000")},
    **{h: "S" for h in (" s", "  Sn  ")},
    # Depth phases, lowercase-first.
    **dict.fromkeys(("pP", "sP", "sS", "pS", "pg", "pn", "sn", "p*", " pP"), ""),
    # Reflected, multiple, core and other phases; other text.
    **dict.fromkeys(("PP", "SS", "PcP", "ScS", "PKP", "PKiKP", "PKPdf"), ""),
    **dict.fromkeys(("Pdiff", "SKS", "Pgg", "Pnn", "P1", "S2", "Px", "Lg"), ""),
    **dict.fromkeys(("Rg", "L", "", "  ", "x", "Ś", "Pǵ", "PS", "SP", "P-"), ""),
}


_hints = st.lists(
    st.one_of(
        st.none(),
        st.sampled_from(list(PHASE_TABLE)),
        st.text(max_size=4),
        st.text(alphabet="PSpsgnbGNB* \t", max_size=4),
    ),
    max_size=30,
)


class TestPhaseKinds:
    @pytest.mark.parametrize("path", ["objects", "arrow", "python"])
    @pytest.mark.parametrize(("hint", "kind"), list(PHASE_TABLE.items()))
    def test_table(self, hint, kind, path):
        hints = [hint, hint, None]
        if path != "objects":
            dtype = "str" if path == "arrow" else pd.StringDtype("python")
            hints = pd.Series(hints, dtype=dtype)
            assert (select._arrow_strings(hints) is not None) == (path == "arrow")
        assert list(select.phase_kind(hints)) == [kind, kind, ""]
        assert _phase_rule([hint]).tolist() == [kind]

    def test_first_arrivals_table(self):
        assert select.FIRST_ARRIVALS["Pg"] == "P" and "pP" not in select.FIRST_ARRIVALS
        assert set(select.FIRST_ARRIVALS.values()) == {"P", "S"}

    @settings(max_examples=200, deadline=None)
    @given(_hints, st.integers(0, 3))
    def test_every_path_follows_the_rule(self, hints, cut):
        want = _phase_rule(hints)
        assert list(select.phase_kind(hints)) == list(want)  # (objects)
        for dtype in ("str", "string"):  # (Arrow storage, NaN or NA missing)
            series = pd.Series(hints, dtype=dtype)
            assert list(select.phase_kind(series)) == list(want)
            # A slice (an Arrow offset) and two chunks.
            assert list(select.phase_kind(series.iloc[cut:])) == list(want[cut:])
            both = pd.concat([series, series], ignore_index=True)
            assert list(select.phase_kind(both)) == list(want) * 2

    def test_arrow_path_reads_bytes(self):
        hints = pd.Series(
            ["P", "s", " Pg", None, "", "x", "Ś", "pP", "Sn", "PKP"], dtype="str"
        )
        arrow = select._arrow_strings(hints)
        codes, kinds = select._arrow_phase_codes(arrow)
        assert list(kinds[codes]) == ["P", "S", "P", "", "", "", "", "", "S", ""]
        assert select._arrow_strings(pd.Series(["P"], dtype=object)) is None
        python = pd.Series(["P"], dtype=pd.StringDtype("python"))
        assert select._arrow_strings(python) is None
        empty = pd.Series(["", None], dtype="str")
        codes, kinds = select._phase_kind_codes(empty)
        assert list(kinds[codes]) == ["", ""]
        chunked = pd.Series(
            pd.arrays.ArrowStringArray(
                pa.chunked_array([pa.array(["P"], pa.large_string())] * 2)
            )
        )
        assert list(select.phase_kind(chunked)) == ["P", "P"]


def _dt_frame(n, phases=("P", "S", "Pg", "s")):
    rng = np.random.default_rng(0)
    ids = np.array([f"e{i}" for i in range(50)], dtype=object)
    return pd.DataFrame(
        {
            "event_id_1": pd.array(ids[rng.integers(0, 50, n)], dtype="str"),
            "event_id_2": pd.array(ids[rng.integers(0, 50, n)], dtype="str"),
            "network": "XX",
            "station": "S1",
            "location": "",
            "channel": "HHZ",
            "phase": pd.array(
                np.array(phases, dtype=object)[rng.integers(0, len(phases), n)],
                dtype="str",
            ),
            "dt": rng.normal(size=n),
            "weight": 1.0,
            "cc": 0.5,
        }
    )


class TestCheckDifferentialTimes:
    def test_matches_the_rule_without_copying(self):
        dt_in = _dt_frame(1000)
        before = dt_in.copy()
        out = relative.check_differential_times(dt_in)
        assert list(out["phase"]) == list(_phase_rule(dt_in["phase"]))
        assert out["phase"].dtype == "str"
        # Unchanged columns are the input's (pandas copies them on write).
        assert np.shares_memory(out["dt"].to_numpy(), dt_in["dt"].to_numpy())
        out.loc[0, "dt"] = 99.0
        pd.testing.assert_frame_equal(dt_in, before)

    def test_speed(self):
        """
        At 1M rows, faster than one Python pass of the old per-row phase
        rule over the hints (measured 0.3 times; the per-row rule with a
        full copy took about 3 times): catches a return to per-row string
        work, not noise (same-process times, best of 5).
        """
        dt_in = _dt_frame(1_000_000)
        hints = dt_in["phase"].to_numpy(dtype=object)
        check = best_time(lambda: relative.check_differential_times(dt_in))
        per_row = best_time(lambda: [h.strip()[:1].upper() for h in hints])
        assert check < per_row, (check, per_row)


def _catalog(read_far=False):
    """Two events with picks, arrivals and amplitudes; the second's
    reference origin far out of range when ``read_far``."""
    events = []
    for i in range(2):
        pick = ev.Pick(
            time=UTCDateTime(2024, 1, 1) + i,
            waveform_id=ev.WaveformStreamID("XX", f"S{i}"),
            phase_hint="P",
        )
        origin = ev.Origin(
            time=UTCDateTime(1500 if read_far and i else 2024, 1, 1),
            latitude=1.0,
            longitude=2.0,
            arrivals=[ev.Arrival(pick_id=pick.resource_id, phase="P")],
        )
        events.append(
            ev.Event(
                resource_id=ev.ResourceIdentifier(f"smi:fp/{i}"),
                picks=[pick],
                origins=[origin],
                amplitudes=[ev.Amplitude(generic_amplitude=1.0)],
                magnitudes=[ev.Magnitude(mag=1.0 + i)],
            )
        )
    return ev.Catalog(events=events)


class TestReadPicks:
    @pytest.mark.parametrize("kind", ["obspy", "pydantic"])
    def test_same_tables_without_picks(self, kind):
        cat = as_kind(_catalog(), kind)
        full = T.to_tables(cat)
        part = T.to_tables(cat, read_picks=False)
        for name in T.TABLES:
            if name in T.PICK_TABLES:
                assert len(getattr(part, name)) == 0
                assert list(getattr(part, name).columns) == list(
                    getattr(full, name).columns
                )
            else:
                pd.testing.assert_frame_equal(getattr(part, name), getattr(full, name))
        # Outputs work with the partial tables.
        res = {
            "origins": T.new_rows(
                "origins", "fp", event_id=part.events["event_id"], time=[0.0, 1.0]
            )
        }
        out = T.output_results(cat, part, res)
        assert [len(e.picks) for e in out.events] == [1, 1]  # the source's
        assert [len(e.origins) for e in out.events] == [2, 2]
        assert len(T.attach(part, res).origins) == 4
        assert all(not e.picks for e in as_kind(part, kind).events)

    @pytest.mark.parametrize("kind", ["obspy", "pydantic"])
    def test_new_ids_checked_against_the_source(self, kind):
        # Unread pick tables are not empty ones: a new pick (amplitude,
        # arrival) repeating a source object's id raises, as with full tables.
        cat = as_kind(_catalog(), kind)
        part = T.to_tables(cat, read_picks=False)
        assert part.unread == set(T.PICK_TABLES) == part.copy().unread
        assert "unread=" in repr(part) and not T.to_tables(cat).unread
        first = T.to_tables(cat).picks.iloc[[0]]
        for full in (T.to_tables(cat), part):
            with pytest.raises(ValueError, match="new picks repeat resource ids"):
                T.output_results(cat, full, {"picks": first})
        amp = T.to_tables(cat).amplitudes.iloc[[1]]
        with pytest.raises(ValueError, match="new amplitudes repeat"):
            T.output_results(cat, part, {"amplitudes": amp})
        origins = T.to_tables(cat).origins.iloc[[0]]
        arrivals = T.to_tables(cat).arrivals.iloc[[0]]
        with pytest.raises(ValueError, match="new arrivals repeat"):
            T.output_results(
                cat,
                part,
                {
                    "origins": origins.assign(resource_id="smi:o"),
                    "arrivals": arrivals.assign(origin_id="smi:o"),
                },
            )
        # A new id is fine, and the output keeps the source's pick.
        fresh = first.assign(resource_id="smi:fp/new")
        out = T.output_results(cat, part, {"picks": fresh})
        assert [len(e.picks) for e in out.events] == [2, 1]
        # A tables source has no objects to repeat (its output is the tables').
        out = T.output_results(part, part, {"picks": first})
        assert len(out.picks) == 1 and out.unread == part.unread

    def test_checks_still_apply(self):
        cat = _catalog(read_far=True)
        cat.events[0].magnitudes.append(cat.events[0].magnitudes[0].copy())
        with (
            pytest.warns(EventSkippedWarning, match="smi:fp/1"),
            pytest.warns(DuplicateWarning, match="magnitudes"),
        ):
            t = T.to_tables(cat, read_picks=False)
        assert t.events["event_id"].tolist() == ["smi:fp/0"]
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            with pytest.warns(TimeOutOfRangeWarning):
                t = T.to_tables(cat, read_picks=False, need_origin=False)
        assert len(t.events) == 2

    def test_frames_skip_the_pick_tables(self):
        # The pick tables of frames are not read (nor checked) either.
        origins = pd.DataFrame({"event_id": ["a"], "time": [0.0]})
        bad = pd.DataFrame({"event_id": [""], "time": [0.0]})  # (an error)
        frames = {"origins": origins, "picks": bad, "arrivals": bad}
        with pytest.raises(ValueError):
            T.to_tables(frames)
        t = T.to_tables(frames, read_picks=False)
        assert t.events["event_id"].tolist() == ["a"] and len(t.picks) == 0

    def test_speed(self):
        """Without picks, reading 200 events x 100 picks costs about what
        reading the events and origins alone costs."""
        t = T.to_tables(
            {
                "origins": pd.DataFrame(
                    {"event_id": [f"e{i}" for i in range(200)], "time": 0.0}
                ),
                "picks": pd.DataFrame(
                    {
                        "event_id": np.repeat([f"e{i}" for i in range(200)], 100),
                        "time": 1.0,
                    }
                ),
            }
        )
        cat = T.to_obspy(t)

        part = best_time(lambda: T.to_tables(cat, read_picks=False))
        full = best_time(lambda: T.to_tables(cat))
        # Locally about 1/10; a shared macOS CI runner measured 0.22. Reading
        # the picks would make part about equal to full.
        assert part < full / 3, (part, full)


class TestDtEvents:
    def test_positions_and_unknown_ids(self):
        dt_in = pd.DataFrame(
            {"event_id_1": ["b", "a", "x", "b"], "event_id_2": ["a", "y", "a", "x"]}
        )
        found = relative.dt_events(dt_in, ["a", "b", "c"])
        assert found.event_1.tolist() == [1, 0, -1, 1]
        assert found.event_2.tolist() == [0, -1, 0, -1]
        assert found.known.tolist() == [True, False, False, False]
        assert found.unknown == ["x", "y"]
        assert found.event_1.dtype == np.int64
        empty = relative.dt_events(dt_in.iloc[:0], ["a"])
        assert len(empty.event_1) == 0 and empty.unknown == []
        with pytest.raises(ValueError, match="unique"):
            relative.dt_events(dt_in, ["a", "a"])

    def test_ids_compare_as_text(self):
        # Event numbers against the text ids check_differential_times gives.
        dt_in = relative.check_differential_times(
            pd.DataFrame(
                {"event_id_1": [1, 2], "event_id_2": [2, 3], "network": "XX"}
                | {"station": "A", "location": "", "channel": ""}
                | {"phase": "P", "dt": 0.1, "weight": 1.0}
            )
        )
        found = relative.dt_events(dt_in, np.array([1, 2]))
        assert found.event_1.tolist() == [0, 1] and found.event_2.tolist() == [1, -1]
        assert found.unknown == ["3"]
        raw = pd.DataFrame({"event_id_1": [1, 2], "event_id_2": [2, 1]})
        assert relative.dt_events(raw, ["1", "2"]).event_1.tolist() == [0, 1]
        with pytest.raises(ValueError, match="unique"):
            relative.dt_events(dt_in, [1, "1", 2])

    def test_columns_are_not_promoted_together(self):
        # An int column and a float column keep their own texts ("1" is not
        # "1.0"), and an object column does not merge 1 with 1.0.
        raw = pd.DataFrame({"event_id_1": [1], "event_id_2": [2.0]})
        found = relative.dt_events(raw, ["1", "2.0"])
        assert found.event_1.tolist() == [0] and found.event_2.tolist() == [1]
        mixed = pd.DataFrame(
            {"event_id_1": pd.Series([1, 1.0], dtype=object), "event_id_2": ["a"] * 2}
        )
        found = relative.dt_events(mixed, ["1.0", "a", "1"])
        assert found.event_1.tolist() == [2, 0] and found.known.all()

    @pytest.mark.parametrize("dtype", ["float64", "Float64"])
    def test_float_columns_keep_signed_zeros(self, dtype):
        # 0.0 and -0.0 are equal numbers but different texts.
        raw = pd.DataFrame(
            {"event_id_1": pd.array([0.0, -0.0], dtype=dtype), "event_id_2": ["a"] * 2}
        )
        found = relative.dt_events(raw, ["-0.0", "a", "0.0"])
        assert found.event_1.tolist() == [2, 0] and found.known.all()

    def test_matches_a_lookup(self):
        dt_in = _dt_frame(5000)
        ids = [f"e{i}" for i in range(0, 60, 2)]
        found = relative.dt_events(dt_in, ids)
        where = {e: i for i, e in enumerate(ids)}
        assert found.event_1.tolist() == [where.get(e, -1) for e in dt_in["event_id_1"]]
        assert found.event_2.tolist() == [where.get(e, -1) for e in dt_in["event_id_2"]]


class TestDtTable:
    @staticmethod
    def _picks():
        return pd.DataFrame(
            {
                "event_id": ["a", "b", "c", "a"],
                "resource_id": ["p1", "p2", "p3", "p4"],
                "network": "XX",
                "station": ["S1", "S1", "S1", "S2"],
                "location": ["00", "00", "10", ""],
                "channel": ["HHZ", "EHZ", "HHZ", "HHN"],
                "phase": ["P", "P", "P", "S"],
                "time_weight": [0.5, np.nan, 2.0, 1.0],
            }
        )

    def test_rows(self):
        picks = self._picks()
        travel = np.array([1.0, 1.5, 3.0, 4.0])
        out = relative.dt_table(picks, travel, [0, 0], [1, 2])
        assert list(out.columns) == [
            *relative.DT_COLUMNS,
            "cc",
            "kind",
            "pick_id_1",
            "pick_id_2",
        ]
        assert out["event_id_1"].tolist() == ["a", "a"]
        # The picks' location and channel where both have the same, else "".
        assert out["location"].tolist() == ["00", ""]
        assert out["channel"].tolist() == ["", "HHZ"]
        assert out["pick_id_1"].tolist() == ["p1", "p1"]
        assert out["pick_id_2"].tolist() == ["p2", "p3"]
        assert out["event_id_2"].tolist() == ["b", "c"]
        assert out["dt"].tolist() == [-0.5, -2.0]
        assert out["weight"].tolist() == [0.75, 1.25]  # (NaN weighs 1.0)
        assert out["cc"].isna().all() and out["kind"].tolist() == ["ct", "ct"]
        given = relative.dt_table(picks, travel, [0], [1], weight=[0.3])
        assert given["weight"].tolist() == [0.3]
        assert len(relative.dt_table(picks, travel, [], [])) == 0

    @pytest.mark.parametrize(
        ("args", "match"),
        [
            (([0], [1, 2]), "same length"),
            (([0], [9]), "positions"),
            (([0.0], [1.0]), "positions"),
            (([0], [3]), "same station"),
        ],
    )
    def test_errors(self, args, match):
        with pytest.raises(ValueError, match=match):
            relative.dt_table(self._picks(), np.zeros(4), *args)

    def test_negative_pick_weights_select(self):
        # ph2dt's pair weight (|w1| + |w2|) / 2: a negative pick weight is a
        # flag to select the reading, so dt weights are never negative.
        picks = self._picks().assign(time_weight=[-0.5, 1.0, -2.0, 1.0])
        out = relative.dt_table(picks, np.zeros(4), [0, 0, 2], [1, 2, 1])
        assert out["weight"].tolist() == [0.75, 1.25, 1.5]

    def test_other_errors(self):
        with pytest.raises(ValueError, match="one value per pick"):
            relative.dt_table(self._picks(), np.zeros(3), [0], [1])
        with pytest.raises(ValueError, match="one value per pair"):
            relative.dt_table(self._picks(), np.zeros(4), [0], [1], weight=[1, 2])


class TestDtKinds:
    @staticmethod
    def _table(**extra):
        n = len(next(iter(extra.values()))) if extra else 3
        return pd.DataFrame(
            {"event_id_1": ["a"] * n, "event_id_2": ["b"] * n, "network": "XX"}
            | {"station": "A", "location": "", "channel": ""}
            | {"phase": "P", "dt": 0.1, "weight": 1.0}
            | extra
        )

    def test_inferred_where_missing(self):
        # Tables without kind (made before it) read as before: cc rows where
        # cc is finite, catalog rows elsewhere.
        out = relative.check_differential_times(self._table(cc=[0.9, np.nan, -0.2]))
        assert out["kind"].tolist() == ["cc", "ct", "cc"]
        assert out["kind"].dtype == "str"
        out = relative.check_differential_times(self._table())
        # No cc is made up: a table without one stays without one.
        assert list(out.columns) == [*relative.DT_COLUMNS, "kind"]
        assert out["kind"].tolist() == ["ct"] * 3

    def test_given_kinds_are_kept(self):
        # A cross-correlation time without a coefficient (a dt.cc row) stays a
        # "cc" row, told apart from catalog ones.
        table = self._table(cc=[np.nan, np.nan, 0.5], kind=["cc", "ct", "cc"])
        out = relative.check_differential_times(table)
        assert out["kind"].tolist() == ["cc", "ct", "cc"]
        assert out["cc"].isna().tolist() == [True, True, False]

    def test_old_and_new_tables_concatenated(self):
        old = self._table(cc=[0.7, np.nan, np.nan])
        new = self._table(cc=[np.nan], kind=["cc"])
        both = pd.concat([old, new], ignore_index=True)
        out = relative.check_differential_times(both)
        assert out["kind"].tolist() == ["cc", "ct", "ct", "cc"]
        empty = self._table(kind=["", None, "ct"], cc=[0.5, 0.5, 0.5])
        out = relative.check_differential_times(empty)
        assert out["kind"].tolist() == ["cc", "cc", "ct"]

    @pytest.mark.parametrize("bad", ["CC", "catalog", 1])
    def test_unknown_kind(self, bad):
        with pytest.raises(ValueError, match="kind must be one of"):
            relative.check_differential_times(self._table(kind=["ct", bad, "cc"]))

    def test_catalog_tables_are_ct(self, small_synthetic):
        dt = relative.catalog_differential_times(small_synthetic.catalog)
        assert len(dt) and set(dt["kind"]) == {"ct"}
        columns = [*relative.DT_COLUMNS, "cc", "kind", "pick_id_1", "pick_id_2"]
        assert list(dt.columns) == columns
        empty = relative.catalog_differential_times(small_synthetic.catalog[:1])
        assert list(empty.columns) == columns and not len(empty)
        assert relative.check_differential_times(dt)["kind"].tolist() == list(
            dt["kind"]
        )


def test_phase_codes():
    # One read-only mapping, 0 P and 1 S, for every public array.
    assert dict(select.PHASE_CODES) == {"P": 0, "S": 1}
    with pytest.raises(TypeError):
        select.PHASE_CODES["P"] = 2  # type: ignore[index]
    for phases in (["P", "s", "S"], np.array([b"P", b"s", b"S"]), ("p", "S", "s")):
        assert select.phase_codes(phases).tolist() == [0, 1, 1]
    assert select.phase_codes(pd.Series(["S"], dtype="str")).dtype == np.int64
    for bad in (["P", "Pg"], [1, 0], ["P", None]):
        with pytest.raises(ValueError, match="phases must be 'P' or 'S'"):
            select.phase_codes(bad)


def test_pick_weights():
    weights = select.pick_weights([0.5, np.nan, np.inf, None, 0.0])
    assert weights.tolist() == [0.5, 1.0, 1.0, 1.0, 0.0]


def _exact(ns) -> list[float]:
    return [float(Fraction(int(n), 10**9)) for n in ns]


class TestExactSeconds:
    def test_epoch_seconds_is_the_nearest_float(self):
        # ns / 1e9 rounds ns first and lands one step off for about a
        # quarter of present-day times.
        rng = np.random.default_rng(0)
        for lo, hi in ((1_600_000_000, 1_800_000_000), (-2_000_000_000, -1), (1, 999)):
            ns = rng.integers(lo * 10**9, hi * 10**9, 3000, dtype=np.int64)
            got = times.epoch_seconds(ns.view("datetime64[ns]"))
            assert got.tolist() == _exact(ns)
        assert np.isnan(times.epoch_seconds(np.datetime64("NaT", "ns")))

    def test_seconds_since_beyond_104_days(self):
        rng = np.random.default_rng(1)
        ns = rng.integers(2**53, 2**62, 2000, dtype=np.int64)
        got = times.seconds_since(ns.view("datetime64[ns]"), np.datetime64(0, "ns"))
        assert got.tolist() == _exact(ns)

    def test_epoch_split(self):
        ns = np.array(
            [1_714_521_600_123_456_789, -1, 0, -1_500_000_000, np.iinfo(np.int64).min]
        )
        whole, fraction = times.epoch_split(ns.view("datetime64[ns]"))
        assert whole.dtype == np.int64 and fraction.dtype == np.float64
        assert whole[:4].tolist() == [1_714_521_600, -1, 0, -2]
        back = whole[:4] * 10**9 + np.round(fraction[:4] * 1e9).astype(np.int64)
        assert back.tolist() == ns[:4].tolist()
        assert ((fraction[:4] >= 0) & (fraction[:4] < 1)).all()
        assert whole[4] == np.iinfo(np.int64).min and np.isnan(fraction[4])


class TestNaiveDatetimes:
    @settings(max_examples=100, deadline=None)
    @given(
        st.lists(
            st.one_of(st.none(), st.datetimes(min_value=dt.datetime(1, 1, 1))),
            min_size=1,
            max_size=20,
        )
    )
    def test_at_once_as_one_by_one(self, values):
        ns, bad = times._checked_ns(values)
        one = [times._checked_ns([v]) for v in values]
        assert ns.tolist() == [n[0] for n, _ in one]
        assert bad.tolist() == [b[0] for _, b in one]
        ints = [times._scalar_ns(v) for v in values]
        for n, b, i in zip(ns, bad, ints, strict=True):
            if i is None or b:
                assert n == np.iinfo(np.int64).min
            else:
                assert n == i


class TestObsPyMakers:
    """seis makes ObsPy resource ids, errors and attribute dicts by giving
    them their state directly (`seis.core._objects`), checked once against
    ObsPy's own code, which is used otherwise."""

    def test_new_ids_are_random_uuids(self):
        import uuid

        calls, urandom = [], O.os.urandom

        def spy(n):
            calls.append(n)
            return urandom(n)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(O.os, "urandom", spy)
            ids = O.new_ids("pick", 500)
        assert calls == [16 * 500]  # (one call for all)
        assert len(set(ids)) == 500 and O.new_ids("pick", 0) == []
        # Any integer counts, as range(n) did.
        assert O.new_ids("pick", -3) == [] and len(O.new_ids("pick", True)) == 1
        for n in (np.int8(4), np.uint8(8), np.int16(1024)):
            assert len(set(O.new_ids("pick", n))) == int(n)
        with pytest.raises(TypeError):
            O.new_ids("pick", 2.0)
        for s in ids:
            head, text = s.rsplit("/", 1)
            u = uuid.UUID(text)
            assert head == "smi:local/seis/pick" and str(u) == text
            assert u.version == 4 and u.variant == uuid.RFC_4122

    def test_makers_agree_with_obspy_or_are_not_used(self):
        import obspy

        chosen = B._makers(B._agree())
        assert B.obspy_rid is chosen[0] and B.obspy_bind is chosen[2]
        assert B.obspy_error is chosen[3] and B.obspy_attribs is chosen[4]
        # (Checked on ObsPy 1.5: there seis's own makers are used.)
        assert B._agree() or not obspy.__version__.startswith("1.5.")
        assert B._makers(True)[0] is B._obspy_rid
        assert not B._agree(bind=lambda rid, obj: None)
        assert not B._agree(error=lambda *a: ev.QuantityError(1.0))

        def broken(_):
            raise AttributeError("another ObsPy")

        assert not B._agree(make=broken)
        slow = B._makers(False)
        assert slow[0] is ev.ResourceIdentifier and slow[3] is ev.QuantityError
        # The frozen makers on ObsPy's own: copies of its objects.
        error = B._frozen_maker(ev.QuantityError, "QuantityError")(uncertainty=1.0)
        assert type(error) is _frozen.QuantityError and error.uncertainty == 1.0
        assert error == ev.QuantityError(uncertainty=1.0)

    def test_slow_makers_build_the_same_catalog(self, monkeypatch):
        from seis.examples import make_synthetic

        cat = make_synthetic(n_events=2, seed=1).catalog
        tables = T.to_tables(cat)
        fast = T.to_obspy(tables)
        names = ("obspy_rid", "obspy_rids", "obspy_bind", "obspy_error")
        for name, maker in zip(
            (*names, "obspy_attribs"), B._makers(False), strict=True
        ):
            monkeypatch.setattr(B, name, maker)
        monkeypatch.setattr(O, "_KITS", {})  # (made with the fast ones)
        slow = T.to_obspy(tables)
        assert slow == fast == cat
        for out in (slow, fast):
            for event in out:
                picks = {id(p) for p in event.picks}
                for origin in event.origins:
                    for a in origin.arrivals:
                        assert id(a.pick_id.get_referred_object()) in picks

    def test_bind_of_scoped_and_prefixed_ids_is_obspys(self):
        class Thing:
            pass

        parent, obj, other = Thing(), Thing(), Thing()
        scoped = ev.ResourceIdentifier("smi:local/seis/test/scoped", parent=parent)
        prefixed = ev.ResourceIdentifier(prefix="smi:local/seis/test")
        for rid in (scoped, prefixed):
            B._obspy_bind(rid, obj)
            assert rid.get_referred_object() is obj
        # Anything but an id string is ObsPy's to check or make.
        with pytest.raises(TypeError, match="string"):
            B._obspy_rids(["smi:local/a", 7])
        with pytest.raises(TypeError, match="string"):
            B._obspy_rid(7)
        assert B._obspy_rid(None).id.startswith("smi:local/")
        made = B._obspy_rids([None, ev.ResourceIdentifier("smi:local/b")])
        assert made[0] is None and made[1] == ev.ResourceIdentifier("smi:local/b")
        plain = B._obspy_rid("smi:local/seis/test/plain")
        B._obspy_bind(plain, other)
        assert (
            ev.ResourceIdentifier("smi:local/seis/test/plain").get_referred_object()
            is other
        )

    @pytest.mark.parametrize("output", ["obspy", "pydantic"])
    def test_new_each_is_new_of_each_row(self, output):
        k = O.kit(output)
        names = ["smi:local/a/1", "smi:local/a/2"]
        rids = k.rids(names)
        columns = {
            "resource_id": rids,
            "pick_id": k.rids(["smi:local/p/1", None]),
            "phase": ["P", "S"],
            "takeoff_angle_errors": [None, k.new("QuantityError", uncertainty=2.0)],
            "time_residual": [0.1, None],
        }
        rows = [
            dict(zip(columns, r, strict=True))
            for r in zip(*columns.values(), strict=True)
        ]
        want = [
            k.new("Arrival", **{**row, "resource_id": k.rid(name)})
            for row, name in zip(rows, names, strict=True)
        ]
        got = k.new_each("Arrival", columns)  # (bound after want: the newest)
        assert got == want
        assert [a.resource_id.id for a in got] == names
        if output == "obspy":
            for rid, a, b in zip(rids, got, want, strict=True):
                assert rid.get_referred_object() is a and a is not b
                assert ev.ResourceIdentifier(rid.id).get_referred_object() is a
            assert got[0].takeoff_angle_errors == ev.QuantityError()
            assert got[1].takeoff_angle_errors.uncertainty == 2.0

    def test_nothing_is_by_identity(self):
        class Loud:
            def __eq__(self, other):
                raise AssertionError("compared")

            __hash__ = object.__hash__

        assert O._nothing([None, None]) and O._all_none([None], [])
        assert not O._nothing([None, Loud()])
        assert not O._all_none([None], [Loud()])
        assert O._has_values([[None, Loud(), None], [None, None, 1.0]]) == [
            False,
            True,
            True,
        ]
