"""
Tests of the core helpers of the programs' Python APIs: ObsPy pick tables
and result objects, differential times, velocity models, travel times.
"""

from __future__ import annotations

import copy
import itertools
import math
import re
import warnings
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest
from _timing import best_times
from obspy import UTCDateTime
from obspy.core import event as ev
from shared import PICK_WEIGHTS, env_flag, weighted_picks_catalog

import seis
import seis.locate.hypoinverse as hypo
from seis import examples, greens, source
from seis.core import _pydantic as sc
from seis.core import _relative as relative
from seis.core import select, to_obspy, traveltime, velocity
from seis.core import tables as T
from seis.core.velocity import (
    layer_nodes,
    layered_model,
    velocity_at,
)
from seis.surface import dispersion
from seis.test.reference import _events as events
from seis.warnings import (
    DuplicateWarning,
    EventSkippedWarning,
    MissingCorrelationWarning,
    TimeOutOfRangeWarning,
)


class TestEvents:
    def test_pick_table(self, small_synthetic):
        table = events.pick_table(small_synthetic.catalog)
        assert list(table.columns) == events.PICK_COLUMNS
        assert len(table) == sum(len(e.picks) for e in small_synthetic.catalog.events)
        assert set(table["phase"]) == {"P", "S"}
        assert (
            len(events.pick_table(small_synthetic.catalog.events[0], phases=("S",)))
            == 6
        )

    def test_pick_table_arrivals_and_errors(self):
        pick = ev.Pick(
            waveform_id=ev.WaveformStreamID("XX", "A", None, None),
            time=UTCDateTime(0),
            time_errors=ev.QuantityError(lower_uncertainty=0.1, upper_uncertainty=0.3),
        )
        skipped = [
            ev.Pick(),
            ev.Pick(waveform_id=ev.WaveformStreamID("XX", "B"), phase_hint="Lg"),
        ]
        arrival = ev.Arrival(pick_id=pick.resource_id, phase="Pn", time_weight=0.5)
        event = ev.Event(
            picks=[pick, *skipped], origins=[ev.Origin(arrivals=[arrival])]
        )
        table = events.pick_table(event)
        row = table.iloc[0]
        assert len(table) == 1 and row["phase"] == "P" and row["phase_hint"] == "Pn"
        assert row["uncertainty"] == pytest.approx(0.2) and row["time_weight"] == 0.5
        assert row["location"] == "" and row["channel"] == ""

    def test_pick_table_need_origin(self):
        pick = ev.Pick(
            waveform_id=ev.WaveformStreamID("XX", "A"),
            time=UTCDateTime(0),
            phase_hint="P",
        )
        event = ev.Event(
            picks=[pick], origins=[ev.Origin(time=UTCDateTime(1500, 1, 1))]
        )
        # The default: an unreadable reference origin leaves the event out.
        with pytest.warns(EventSkippedWarning):
            assert len(events.pick_table(event)) == 0
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            with pytest.warns(TimeOutOfRangeWarning):
                table = events.pick_table(event, need_origin=False)
        assert table["pick_id"].tolist() == [pick.resource_id.id]

    def test_reference_origin(self):
        assert events.reference_origin(ev.Event()) is None
        a, b = ev.Origin(), ev.Origin()
        assert events.reference_origin(ev.Event(origins=[a, b])) is b
        event = ev.Event(origins=[a, b], preferred_origin_id=a.resource_id)
        assert events.reference_origin(event) is a

    def test_results(self):
        origin = events.make_origin(
            "prog",
            time=UTCDateTime(0),
            latitude=1.0,
            longitude=2.0,
            depth=3000.0,
            comments=["hello"],
            depth_type="from location",
        )
        assert origin.depth == 3000.0 and origin.comments[0].text == "hello"
        two = events.make_origin(
            "prog",
            time=UTCDateTime(0),
            latitude=0,
            longitude=0,
            depth=0,
            comments=["a", "b"],
        )
        assert [c.text for c in two.comments] == ["a", "b"]
        assert two.creation_info.version == seis.__version__
        assert str(origin.method_id) == "smi:local/seis/method/prog"
        assert origin.creation_info.author == "seis/prog"
        assert events.creation_info("prog").author == "seis/prog"
        assert str(events.new_id("prog", "pick")).startswith(
            "smi:local/seis/prog/pick/"
        )
        assert str(origin.resource_id).startswith("smi:local/seis/prog/origin")
        arrival = events.make_arrival(
            "prog",
            "smi:local/p",
            "P",
            time_residual=math.nan,
            distance=None,
            azimuth=1.0,
        )
        assert arrival.time_residual is None and arrival.azimuth == 1.0
        assert str(arrival.pick_id) == "smi:local/p"
        origin.arrivals.append(arrival)
        unused = events.make_arrival("prog", "smi:local/q", "S", time_weight=0.0)
        origin.arrivals.append(unused)
        quality = events.origin_quality(
            origin,
            {"smi:local/p": ("XX", "A"), "smi:local/q": ("XX", "B")},
            standard_error=0.1,
        )
        assert (quality.used_phase_count, quality.associated_phase_count) == (1, 2)
        assert (quality.used_station_count, quality.associated_station_count) == (1, 2)
        event = ev.Event()
        events.attach_origin(event, origin)
        assert event.preferred_origin() is origin
        other = events.make_origin(
            "prog", time=UTCDateTime(0), latitude=0, longitude=0, depth=0
        )
        events.attach_origin(event, other, preferred=False)
        assert event.preferred_origin() is origin and len(event.origins) == 2


class TestRelative:
    def test_station_codes(self):
        keys = [("XX", "ABC"), ("YY", "ABC"), ("XX", "LONGNAME"), ("ZZ", "Q")]
        codes = relative.station_codes(keys, 5)
        assert codes[("ZZ", "Q")] == "Q"
        assert codes[("XX", "ABC")] == "XXABC" and codes[("YY", "ABC")] == "YYABC"
        assert codes[("XX", "LONGNAME")] == "Z0001"
        assert len(set(codes.values())) == len(codes)
        crowded = relative.station_codes([("A", "S"), ("B", "S"), ("CC", "S")], 2)
        assert sorted(crowded.values()) == ["AS", "BS", "Z1"]

    def test_check_differential_times(self):
        dt = pd.DataFrame(
            {
                "event_id_1": [1],
                "event_id_2": [2],
                "network": ["XX"],
                "station": ["A"],
                "location": [None],
                "channel": ["HHZ"],
                "phase": ["p"],
                "dt": [0.1],
                "weight": [1.0],
            }
        )
        out = relative.check_differential_times(dt)
        assert out["phase"].tolist() == ["P"] and out["event_id_1"].tolist() == ["1"]
        assert out["location"].tolist() == [""]  # (missing codes are "")
        # No cc is made up.
        assert list(out.columns) == [*relative.DT_COLUMNS, "kind"]
        # The optional and provenance columns are kept, in the schema's
        # order, and other columns left out.
        extra = {c: [0.5] for c in reversed(relative.DT_PROVENANCE)}
        full = relative.check_differential_times(
            dt.assign(other=[1], origin_time_correction=[0.01], **extra)
        )
        assert list(full.columns) == [c for c in relative.DT_ALL_COLUMNS if c != "cc"]
        # Pick ids are ids (a resource id gives its id, missing ""), and a
        # count of components int64, float64 where some are missing.
        picks = relative.check_differential_times(
            dt.assign(
                pick_id_1=[sc.ResourceIdentifier(id="smi:a/p1")],
                pick_id_2=[None],
                n_components=[2.0],
                weight=[1],
            )
        )
        assert picks["pick_id_1"].tolist() == ["smi:a/p1"]
        assert picks["pick_id_2"].tolist() == [""]
        assert picks["n_components"].dtype == np.int64
        assert picks["weight"].dtype == np.float64
        some = relative.check_differential_times(
            pd.concat([dt, dt.assign(n_components=pd.array([1], dtype="Int64"))])
        )
        assert some["n_components"].dtype == np.float64
        assert np.isnan(some["n_components"].iloc[0])
        with pytest.raises(ValueError, match="origin_time_correction: must be finite"):
            relative.check_differential_times(dt.assign(origin_time_correction=np.inf))
        for column in ("location", "channel", "weight"):
            with pytest.raises(ValueError, match=rf"missing columns \['{column}'\]"):
                relative.check_differential_times(dt.drop(columns=column))
        spaced = relative.check_differential_times(dt.assign(phase=" s"))
        assert spaced["phase"].tolist() == ["S"]  # the one P/S rule
        kept = relative.check_differential_times(dt.assign(cc=0.8))
        assert kept["cc"].tolist() == [0.8] and kept["weight"].tolist() == [1.0]
        with pytest.raises(ValueError, match="missing columns"):
            relative.check_differential_times(dt.drop(columns="dt"))
        for depth in ("pP", "PKP", "pg"):
            match = rf"must be P or S first arrivals.*'{depth}'"
            with pytest.raises(ValueError, match=match):
                relative.check_differential_times(dt.assign(phase=depth))
        with pytest.raises(ValueError, match="P or S"):
            relative.check_differential_times(dt.assign(phase="L"))

    def test_depth_phases_are_not_first_arrivals(self, small_synthetic):
        # A pP pick is left out wherever picks are read for the programs:
        # phase_picks (HASH, Hypoinverse, NonLinLoc, HypoDD), pick_table and
        # catalog differential times (GrowClust, HypoDD).
        cat = to_obspy(small_synthetic.catalog)
        pick = cat.events[0].picks[0]
        assert pick.phase_hint == "P"
        before = (
            len(select.phase_picks(T.to_tables(cat))),
            len(events.pick_table(cat)),
            relative.catalog_differential_times(cat, max_separation=1e6),
        )
        pick.phase_hint = "pP"
        picks = select.phase_picks(T.to_tables(cat))
        assert len(picks) == before[0] - 1
        assert pick.resource_id.id not in set(picks["resource_id"])
        assert len(events.pick_table(cat)) == before[1] - 1
        dt = relative.catalog_differential_times(cat, max_separation=1e6)
        station = pick.waveform_id.station_code
        lost = (
            (before[2]["event_id_1"] == cat.events[0].resource_id.id)
            & (before[2]["station"] == station)
            & (before[2]["phase"] == "P")
        )
        assert (
            lost.sum() == len(cat.events) - 1 and len(dt) == len(before[2]) - lost.sum()
        )

    def test_catalog_differential_times(self, small_synthetic):
        cat = small_synthetic.catalog
        dt = relative.catalog_differential_times(cat, max_separation=1e6)
        columns = [*relative.DT_COLUMNS, "cc", "kind", "pick_id_1", "pick_id_2"]
        assert list(dt.columns) == columns
        n_pairs = len(cat.events) * (len(cat.events) - 1) // 2
        assert len(dt) == n_pairs * 12
        row = dt.iloc[0]
        e1, e2 = cat.events[0], cat.events[1]
        t1 = next(p for p in e1.picks if p.waveform_id.station_code == row["station"])
        t2 = next(p for p in e2.picks if p.waveform_id.station_code == row["station"])
        expected = (t1.time - e1.preferred_origin().time) - (
            t2.time - e2.preferred_origin().time
        )
        assert row["dt"] == pytest.approx(expected, abs=1e-6)
        assert len(relative.catalog_differential_times(cat, max_separation=1.0)) == 0
        assert (
            len(
                relative.catalog_differential_times(
                    cat, max_separation=1e6, min_observations=100
                )
            )
            == 0
        )
        first = cat.events[0]
        no_origin = cat.substitute(
            first, first.replace(origins=[], preferred_origin_id=None)
        )
        fewer = relative.catalog_differential_times(no_origin, max_separation=1e6)
        assert len(fewer) == (n_pairs - (len(cat.events) - 1)) * 12
        one = relative.catalog_differential_times(cat.events[0], max_separation=1e6)
        assert list(one.columns) == columns and len(one) == 0

    def test_catalog_differential_times_options(self, small_synthetic):
        # Keyword-only, and checked before any early return (a catalog of
        # one event has no pairs to make).
        cat = small_synthetic.catalog
        with pytest.raises(TypeError, match="positional"):
            relative.catalog_differential_times(cat, 1e6)
        one = cat.events[0]
        bad = [
            ({"max_separation": -1.0}, ValueError, "max_separation: must be"),
            ({"max_separation": np.nan}, ValueError, "max_separation: must be"),
            ({"max_separation": "far"}, TypeError, "max_separation: must be"),
            ({"max_separation": True}, TypeError, "max_separation: must be"),
            (
                {"min_observations": 0},
                ValueError,
                "min_observations: must be at least 1",
            ),
            (
                {"min_observations": 1.5},
                TypeError,
                "min_observations: must be an integer",
            ),
        ]
        for kw, error, match in bad:
            with pytest.raises(error, match=match):
                relative.catalog_differential_times(one, **kw)
        ok = relative.catalog_differential_times(
            cat, max_separation=np.float32(1e6), min_observations=np.int64(1)
        )
        assert len(ok) == len(
            relative.catalog_differential_times(cat, max_separation=1e6)
        )

    def test_missing_depth_is_skipped(self, small_synthetic):
        # An origin without a depth is not a surface hypocentre: its event
        # is left out of the pairs, with one warning naming it.
        cat = to_obspy(small_synthetic.catalog)
        full = relative.catalog_differential_times(cat, max_separation=1e6)
        first = cat.events[0]
        first.preferred_origin().depth = None
        with pytest.warns(EventSkippedWarning, match="without an origin depth") as w:
            dt = relative.catalog_differential_times(cat, max_separation=1e6)
        assert len(w) == 1 and first.resource_id.id in str(w[0].message)
        gone = first.resource_id.id
        involved = (full["event_id_1"] == gone) | (full["event_id_2"] == gone)
        assert len(dt) == (~involved).sum() > 0
        assert gone not in set(dt["event_id_1"]) | set(dt["event_id_2"])

    @pytest.mark.parametrize("column", ["latitude", "longitude", "depth"])
    def test_infinite_coordinates_are_skipped(self, small_synthetic, column):
        """An infinite coordinate is none: its event is left out, as the
        relocation programs leave it out (before, SciPy's "data must be
        finite" stopped the call)."""
        t = T.to_tables(small_synthetic.catalog)
        full = relative.catalog_differential_times(t, max_separation=1e6)
        origins = t.origins
        origins.loc[0, column] = np.inf
        gone = origins["event_id"][0]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dt = relative.catalog_differential_times(
                t.replace(origins=origins), max_separation=1e6
            )
        assert len(w) == (column == "depth")
        keep = (full["event_id_1"] != gone) & (full["event_id_2"] != gone)
        pd.testing.assert_frame_equal(dt, full[keep].reset_index(drop=True))
        assert 0 < len(dt) < len(full)

    def test_catalog_differential_times_brute_force(self):
        from shared import make_synthetic

        cat = to_obspy(make_synthetic(n_events=8, n_stations=5, seed=7).catalog)
        e = cat.events
        # Arrival weights, a repeated pick (the first one counts) and an
        # event without a reference origin.
        e[1].origins[0].arrivals = [
            ev.Arrival(pick_id=p.resource_id, phase=p.phase_hint, time_weight=0.5)
            for p in e[1].picks
        ]
        e[1].preferred_origin_id = e[1].origins[0].resource_id
        dup = e[2].picks[0].copy()
        dup.resource_id = ev.ResourceIdentifier("smi:local/dup")
        dup.time += 5.0
        e[2].picks.append(dup)
        e[3].origins, e[3].preferred_origin_id = [], None
        got = relative.catalog_differential_times(cat, max_separation=15000.0)
        assert len(got) and got["cc"].isna().all()
        assert set(got["weight"]) == {1.0, 0.75}
        expected = _brute_force_dt(cat, 15000.0)
        assert len(got) == len(expected)
        cols = ["event_id_1", "event_id_2", "network", "station", "phase"]
        assert got[cols].values.tolist() == [list(r[:5]) for r in expected]
        np.testing.assert_allclose(got["dt"], [r[5] for r in expected], atol=1e-6)
        np.testing.assert_allclose(got["weight"], [r[6] for r in expected])

    def test_numbers_and_distance(self, small_synthetic):
        cat = small_synthetic.catalog
        numbers = relative.event_numbers(cat)
        assert list(numbers.values()) == list(range(1, len(cat.events) + 1))
        coords = {
            s.code: (s.latitude, s.longitude) for s in small_synthetic.inventory[0]
        }
        far = relative.max_station_distance(cat, coords)
        assert 0 < far < 200000
        empty = cat.replace(
            events=[e.replace(origins=[], preferred_origin_id=None) for e in cat]
        )
        assert relative.max_station_distance(empty, coords) == 0.0


class TestVelocity:
    def test_model(self):
        vp = np.array([5000.0, 6000.0])
        m = layered_model([0, 5000], vp, vp / 1.75, name="m")
        assert isinstance(m, pd.DataFrame) and m.attrs == {"name": "m"}
        assert len(m) == 2 and (m.vp / m.vs).tolist() == pytest.approx([1.75] * 2)
        assert list(m.columns) == ["depth", "vp", "vs"]
        assert all(t == np.float64 for t in m.dtypes)
        # a table's columns make the same model
        back = layered_model(m["depth"], m["vp"], m["vs"], name="m")
        pd.testing.assert_frame_equal(back, m)
        assert back.attrs == m.attrs
        depth, vel = layer_nodes(m, 10000.0, "S")
        assert depth.tolist() == [0, 5000, 5000, 10000]
        assert vel[0] == pytest.approx(5000 / 1.75)
        got = velocity_at(m, [-1000.0, 0.0, 4900.0, 5000.0, 100000.0])
        assert got.tolist() == [5000, 5000, 5000, 6000, 6000]
        assert layered_model([0.0], [5000.0], [3000.0]).attrs["name"] == "seis"
        with pytest.raises(ValueError, match="bottom"):
            layer_nodes(m, 5000.0)

    @pytest.mark.parametrize("wave", ["Pg", "compressional", "", "x", None, 1])
    def test_wave_must_be_p_or_s(self, wave):
        # finding 9: anything but P or S used to select the S velocities
        m = layered_model([0.0, 5000.0], [5000.0, 6000.0], [2900.0, 3500.0])
        for call in (
            lambda: velocity_at(m, 100.0, wave),
            lambda: layer_nodes(m, 9000.0, wave),
            lambda: traveltime.first_arrival(m, 1000.0, 100.0, wave),
        ):
            with pytest.raises(ValueError, match="wave: must be 'P' or 'S'"):
                call()
        assert velocity_at(m, 100.0, "p") == 5000.0
        assert velocity_at(m, 100.0, "s") == 2900.0

    @pytest.mark.parametrize("vp, refused", [(8.0, True), (49.9, True), (50.0, False)])
    def test_a_model_in_km_is_refused(self, vp, refused):
        """1D and 3D; a slow layer in a model in m/s is none."""
        got = re.escape(
            f"velocity_model.vp: must be in m/s, got at most {vp:g} (km/s?)"
        )
        x = np.array([0.0, 1.0])
        grids = np.full((2, 2, 2), vp)
        frame = "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
        for make in (
            lambda: layered_model([0.0, 4.0], [vp / 2, vp], [vp / 4, vp / 2]),
            lambda: velocity.velocity_grid(
                grids, grids / 2, x=x, y=x, depth=x, projection=frame
            ),
        ):
            with pytest.raises(ValueError, match=got) if refused else nullcontext():
                make()
        layered_model([0.0, 4.0], [20.0, 1500.0], [10.0, 500.0])
        # what takes the table without layered_model(), or Hypoinverse's own model
        table = pd.DataFrame({"depth": [0.0], "vp": vp, "vs": vp / 2, "density": 2e3})
        with pytest.raises(ValueError, match=got) if refused else nullcontext():
            dispersion(table, [1.0, 2.0])
        data = examples.make_synthetic(n_events=1)
        crust = hypo.CrustModel.layered(np.array([vp]), np.zeros(1))
        # (a CrustModel has no vp)
        got = got.replace(re.escape("velocity_model.vp"), "velocity_model")
        with pytest.raises(ValueError, match=got) if refused else nullcontext():
            hypo.locate(data.catalog, data.inventory, crust)

    @pytest.mark.parametrize(
        "density, refused", [(2.8, True), (49.9, True), (50.0, False)]
    )
    def test_a_density_in_g_cm3_is_refused(self, tmp_path, density, refused):
        """In whatever takes one, as the velocities in km/s are."""
        got = re.escape(
            f"density: must be in kg/m³ (2700, not 2.7), got at most {density:g}"
        )
        rho = np.array([density / 2, density])
        table = pd.DataFrame(
            {"depth": [0.0, 4e3], "vp": [5e3, 6e3], "vs": [2.9e3, 3.5e3]}
        ).assign(density=rho, qp=300.0, qs=150.0)
        table.to_csv(path := tmp_path / "model.csv", index=False)
        columns = {name: table[name].to_numpy() for name in table}
        grid = dict(source_depths=[2e3], distances=[1e4], sampling_rate=2.0)
        medium = dict(vp=5e3, vs=2.9e3, density=density)
        data = examples.make_source(n_events=1, n_stations=2)
        spectra = (data.catalog, data.inventory, data.model)
        spectra += (source.spectra(data.catalog, data.waveforms),)
        for make in (
            lambda: layered_model(
                table["depth"], table["vp"], table["vs"], density=rho
            ),
            lambda: greens.hspec96.compute(path, duration=20.0, **grid),
            lambda: dispersion(table, [1.0, 2.0]),
            lambda: greens.hspec96.compute(table, duration=20.0, **grid),
            lambda: greens.qseis.compute(table, duration=20.0, **grid),
            lambda: greens.qseis.compute_arrays(**columns, duration=20.0, **grid),
            lambda: greens.wholespace.compute(**medium, **grid),
            lambda: greens.wholespace.compute_arrays(**medium, **grid),
            lambda: source.fit_spectra(*spectra, density=density),
        ):
            with pytest.raises(ValueError, match=got) if refused else nullcontext():
                make()

    def test_a_checked_model_is_a_new_table(self):
        depth, vp = np.array([0.0, 4.0]), np.array([5000.0, 6000.0])
        m = layered_model(depth, vp, vp / 1.7)
        vp[0] = 1000.0
        assert m["vp"].tolist() == [5000.0, 6000.0]
        got = velocity.check_layered_model(m)
        got.loc[0, "vp"] = 5500.0
        assert m["vp"].tolist() == [5000.0, 6000.0] and got["vp"].tolist() == [
            5500.0,
            6000.0,
        ]
        # any table with the columns will do: other dtypes, order, rows and columns
        ints = pd.DataFrame(
            {
                "rock": ["a", "b"],
                "vs": [3000, 4000],
                "vp": [5000, 6000],
                "depth": [0, 4],
            },
            index=[7, 3],
        )
        got = velocity.check_layered_model(ints)
        want = layered_model([0.0, 4.0], [5000.0, 6000.0], [3000.0, 4000.0])
        pd.testing.assert_frame_equal(got, want)
        assert list(ints.columns) == ["rock", "vs", "vp", "depth"]
        # as are some of the rows of a model
        thin = layered_model(
            np.arange(6.0), np.arange(5000.0, 5006), np.arange(3000.0, 3006)
        )
        got = velocity.check_layered_model(thin[::2])
        assert got["depth"].tolist() == [0.0, 2.0, 4.0] and got.index.tolist() == [
            0,
            1,
            2,
        ]

    @pytest.mark.parametrize(
        "depth, vp, vs, match",
        [
            ([], [], [], "non-empty"),
            ([0, 1], [5], [3], "equally long"),
            ([[0, 1]], [[5, 6]], [[3, 3]], "one-dimensional"),
            ([1, 0], [5, 6], [3, 3], "increasing"),
            ([0], [-5], [3], "positive"),
            ([0], [5000], [6000], "smaller"),
            ([0, np.inf], [5, 6], [3, 3], "finite"),
        ],
    )
    def test_validation(self, depth, vp, vs, match):
        with pytest.raises(ValueError, match=match):
            layered_model(depth, vp, vs)

    def test_density_and_quality_factors(self):
        density, qp = np.array([2600.0, 2700.0]), [200.0, np.inf]
        m = layered_model(
            [0.0, 4.0],
            [5000.0, 6000.0],
            [3000.0, 3500.0],
            density=density,
            qp=qp,
            qs=[100, 200],
        )
        assert list(m) == ["depth", "vp", "vs", "density", "qp", "qs"]
        assert m["qp"].tolist() == qp and m["qs"].dtype == np.float64
        pd.testing.assert_frame_equal(velocity.check_layered_model(m), m)
        only = layered_model(
            [0.0, 4.0], [5000.0, 6000.0], [3000.0, 3500.0], density=density
        )
        assert list(only) == ["depth", "vp", "vs", "density"]

    @pytest.mark.parametrize(
        "columns, match",
        [
            (dict(density=[2600.0]), "density must be non-empty and equally long"),
            (dict(density=[2600.0, 0.0]), "density: must be positive"),
            (dict(density=[2600.0, np.inf]), "finite"),
            (dict(qp=[np.nan, 100.0]), "finite"),
            (dict(qs=[-np.inf, 100.0]), "qs: must be positive"),
            (dict(density=np.ma.array([2600.0, 2700.0], mask=[0, 1])), "finite"),
        ],
    )
    def test_bad_density_and_quality_factors(self, columns, match):
        with pytest.raises(ValueError, match=match):
            layered_model([0.0, 4.0], [5000.0, 6000.0], [3000.0, 3500.0], **columns)

    def test_check_layered_model(self):
        check = velocity.check_layered_model
        m = layered_model([0.0, 4.0], [5000.0, 6000.0], [3000.0, 3500.0])
        for other in (m.to_xarray(), m["vp"], [5.0], None):
            with pytest.raises(TypeError, match=r"seis\.core\.velocity\.layered_model"):
                check(other)
        with pytest.raises(ValueError, match="columns depth, vp and vs, and may have"):
            check(m.drop(columns="vs"))
        with pytest.raises(ValueError, match=r"this table has \['top', 'vp', 'vs'\]"):
            check(m.rename(columns={"depth": "top"}))
        with pytest.raises(ValueError, match="at least one layer"):
            check(m[:0])
        with pytest.raises(ValueError, match="vp must be real numbers, not"):
            check(m.assign(vp=["a", "b"]))
        for bad in ("x", 1j):
            with pytest.raises(ValueError, match="vs must be real numbers"):
                check(m.assign(vs=np.array([3000.0, bad], dtype=object)))
        with pytest.raises(ValueError, match="finite"):
            check(m.assign(vs=[3000.0, None]))
        with pytest.raises(ValueError, match="depth must be real numbers"):
            layered_model(np.array(["2020", "NaT"], "datetime64[ns]"), [5, 6], [3, 3])
        with pytest.raises(ValueError, match="vp must be real numbers"):
            layered_model([0.0], [5000.0 + 1j], [3000.0])
        objects = check(m.assign(vs=np.array([3000.0, 3500.0], dtype=object)))
        assert objects["vs"].dtype == np.float64
        # a model without a name gets the default
        unnamed = pd.DataFrame(dict(m))
        assert check(unnamed).attrs == {"name": "seis"} and unnamed.attrs == {}

    def test_a_taup_profile_is_no_layered_model(self):
        """Its velocities are linear between the rows."""
        profile = pd.DataFrame(
            {"depth": [0.0, 4.0], "vp": [5000.0, 6000.0], "vs": [3000.0, 3500.0]}
        ).assign(discontinuity="")
        for check in (velocity.check_layered_model, velocity.check_velocity_model):
            with pytest.raises(ValueError, match=r"TauP profile.*from_profile\(\)"):
                check(profile)

    def test_check_velocity_model(self):
        m = layered_model([0.0, 4.0], [5000.0, 6000.0], [3000.0, 3500.0])
        pd.testing.assert_frame_equal(velocity.check_velocity_model(m), m)
        grid = velocity.layered_to_grid(
            m, [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
        )
        assert velocity.check_velocity_model(grid, cubic=True) is grid
        assert velocity.is_layered(m) and not velocity.is_layered(grid)
        old = m.set_index("depth").to_xarray()
        assert not velocity.is_layered(old)
        # models were Datasets once, a grid of one is no model
        for other in ((5.0, 3.0), old, old.expand_dims(x=[0.0]), grid[0]):
            with pytest.raises(TypeError, match=r"layered_model\(\).*3D"):
                velocity.check_velocity_model(other)

    def test_require_1d(self):
        m = layered_model([0.0], [5000.0], [3000.0])
        grid = velocity.layered_to_grid(
            m, [0.0], [0.0], [0.0], "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0", spacing=1.0
        )
        velocity.require_1d(m, "P", "alt")
        velocity.require_1d("anything else", "P", "alt")
        with pytest.raises(
            ValueError, match=r"P supports 1D velocity models only; alt"
        ):
            velocity.require_1d(grid, "P", "alt")

    def test_checked_1d(self, tmp_path):
        """A table or a path of one, checked; a 3D model is refused."""
        m = layered_model([0.0, 4.0], [5000.0, 6000.0], [3000.0, 3500.0])
        m.to_csv(tmp_path / "model.csv", index=False)
        for given in (m, tmp_path / "model.csv"):
            got = velocity._checked_1d(given, "P", "alt")
            pd.testing.assert_frame_equal(got[list(m.columns)], m)
        with pytest.raises(ValueError, match="must be positive"):
            velocity._checked_1d(m.assign(vp=-1.0), "P", "alt")
        grid = velocity.layered_to_grid(
            m, [0.0], [0.0], [0.0], "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0", spacing=1.0
        )
        with pytest.raises(ValueError, match="P supports 1D velocity models only; alt"):
            velocity._checked_1d(grid, "P", "alt")


class TestTravelTime:
    model = layered_model([0.0, 10000.0], [5000.0, 8000.0], [3000.0, 4600.0])

    def test_direct_and_vertical(self):
        t, takeoff = traveltime.first_arrival(self.model, 5000.0, 0.0)
        assert t == pytest.approx(1.0) and takeoff == 180.0
        t, takeoff = traveltime.first_arrival(self.model, 5000.0, 5000.0)
        assert t == pytest.approx(math.hypot(5, 5) / 5.0, rel=1e-6)
        assert takeoff == pytest.approx(135.0, abs=1e-4)
        t, takeoff = traveltime.first_arrival(self.model, 0.0, 10000.0, "S")
        assert t == pytest.approx(10 / 3.0) and takeoff == 90.0

    def test_head_wave(self):
        t, takeoff = traveltime.first_arrival(self.model, 5000.0, 200000.0)
        # Head wave along the 8 km/s half-space: faster than the direct wave.
        assert t < 200.0 / 5.0
        assert takeoff == pytest.approx(math.degrees(math.asin(5.0 / 8.0)))

    def test_errors(self):
        with pytest.raises(ValueError, match=r"source_depth -1\.0 m is above"):
            traveltime.first_arrival(self.model, -1.0, 1.0)
        with pytest.raises(ValueError, match="above the receiver"):
            traveltime.first_arrival(self.model, 1.0, 1.0, receiver_depth=2.0)
        for bad in (-math.inf, math.nan):
            with pytest.raises(ValueError, match="receiver_depth: must be finite"):
                traveltime.first_arrival(self.model, 1.0, 1.0, receiver_depth=bad)
        with pytest.raises(ValueError, match="distance: must be finite"):
            traveltime.first_arrival(self.model, 1.0, math.nan)
        with pytest.raises(ValueError, match="source_depth: must be finite"):
            traveltime.first_arrival(self.model, math.inf, 1.0)

    def test_receiver_above_the_model(self):
        """A receiver above the model's first depth (a station above a
        datum-hung model) gets the first layer extended up to it, as the
        locators accept it (Green River case study)."""
        t, takeoff = traveltime.first_arrival(
            self.model, 5000.0, 0.0, receiver_depth=-3000.0
        )
        assert t == pytest.approx(8.0 / 5.0) and takeoff == 180.0
        moved = layered_model([-3000.0, 10000.0], [5000.0, 8000.0], [3000.0, 4600.0])
        for distance in (0.0, 7000.0, 200000.0):
            assert traveltime.first_arrival(
                self.model, 5000.0, distance, receiver_depth=-3000.0
            ) == pytest.approx(
                traveltime.first_arrival(
                    moved, 5000.0, distance, receiver_depth=-3000.0
                )
            )

    def test_slow_layer_below_has_no_head_wave(self):
        slow = layered_model([0.0, 10000.0], [6000.0, 5000.0], [3500.0, 3000.0])
        t, _ = traveltime.first_arrival(slow, 2000.0, 100000.0)
        assert t == pytest.approx(math.hypot(100.0, 2.0) / 6.0, rel=1e-6)


def _brute_force_time(model, source, distance, receiver=0.0, n=401) -> float:
    """
    The least time over paths of straight segments between points of a
    grid of ``n`` x positions on every interface and on the source and
    receiver depths (each segment within one layer), and along those
    depths at the faster neighbouring velocity (head waves): an upper
    bound of the first arrival, close to it for a fine grid.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    tops = model["depth"].values
    levels = np.unique([receiver, source, *tops])
    xs = np.linspace(0.0, distance, n)
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    rows, cols, cost = [], [], []
    for k in range(len(levels) - 1):
        v = float(velocity_at(model, 0.5 * (levels[k] + levels[k + 1])))
        t = (np.hypot(xs[ii] - xs[jj], levels[k + 1] - levels[k]) / v).ravel()
        a, b = (k * n + ii).ravel(), ((k + 1) * n + jj).ravel()
        rows += [a, b]
        cols += [b, a]
        cost += [t, t]
    i = np.arange(n - 1)
    for k, z in enumerate(levels):
        v = max(velocity_at(model, z), velocity_at(model, np.nextafter(z, -np.inf)))
        t = np.diff(xs) / v
        rows += [k * n + i, k * n + i + 1]
        cols += [k * n + i + 1, k * n + i]
        cost += [t, t]
    size = len(levels) * n
    graph = coo_matrix(
        (np.concatenate(cost), (np.concatenate(rows), np.concatenate(cols))),
        shape=(size, size),
    ).tocsr()
    start = int(np.flatnonzero(levels == source)[0]) * n
    end = int(np.flatnonzero(levels == receiver)[0]) * n + n - 1
    return float(dijkstra(graph, indices=start)[end])


class TestSourceOnInterface:
    """Finding 10: a source on an interface has the head wave along it."""

    model = layered_model(
        [0.0, 1000.0, 3000.0], [4000.0, 6000.0, 8000.0], [2300.0, 3400.0, 4600.0]
    )

    def test_audit_example(self):
        m = layered_model([0.0, 1000.0], [4000.0, 8000.0], [2300.0, 4600.0])
        t, takeoff = traveltime.first_arrival(m, 1000.0, 10000.0)
        head = 10000.0 / 8000.0 + 1000.0 * math.sqrt(1 - 0.25) / 4000.0
        assert t == pytest.approx(head, rel=1e-12) and takeoff == 90.0
        # just below, in the fast layer: the ray along it, not a bisection
        # that stops short of the distance
        assert traveltime.first_arrival(m, 1000.001, 10000.0)[0] == pytest.approx(
            head, rel=1e-9
        )

    @pytest.mark.parametrize("wave", ["P", "S"])
    @pytest.mark.parametrize("interface", [1000.0, 3000.0])
    def test_continuous_across_each_interface(self, interface, wave):
        dz = 1e-3
        for distance in (300.0, 5000.0, 20000.0, 60000.0):
            above, on, below = (
                traveltime.first_arrival(self.model, z, distance, wave)[0]
                for z in (interface - dz, interface, interface + dz)
            )
            # a source dz deeper changes the time by at most dz / v
            slowest = 1.0 / self.model["vs" if wave == "S" else "vp"].values.min()
            assert abs(on - above) <= dz * slowest + 1e-12
            assert abs(below - on) <= dz * slowest + 1e-12

    @pytest.mark.parametrize(
        "source", [500.0, 999.0, 1000.0, 1001.0, 2999.0, 3000.0, 3001.0, 5000.0]
    )
    def test_against_brute_force(self, source):
        for distance in (500.0, 5000.0, 20000.0):
            t = traveltime.first_arrival(self.model, source, distance)[0]
            bound = _brute_force_time(self.model, source, distance)
            # the grid's paths are slower than the exact one by under 0.5 ms
            assert t <= bound + 1e-9 and bound - t < 5e-4

    #: A fast lid over slower layers.
    lid = layered_model(
        [0.0, 1000.0, 3000.0], [8000.0, 4000.0, 6000.0], [4600.0, 2300.0, 3400.0]
    )

    @pytest.mark.parametrize(
        "source, receiver",
        [
            (s, r)
            for r in (1000.0, 1500.0, 3000.0)
            for s in (1500.0, 2999.0, 3000.0, 3001.0, 6000.0)
            if s >= r
        ],
    )
    def test_receivers_under_a_fast_lid(self, source, receiver):
        # the head wave along the lid's base, above the receiver
        for distance in (500.0, 5000.0, 20000.0):
            t = traveltime.first_arrival(self.lid, source, distance, "P", receiver)[0]
            bound = _brute_force_time(self.lid, source, distance, receiver)
            assert t <= bound + 1e-9 and bound - t < 5e-4

    def test_continuous_in_an_inversion(self):
        # Codex review: source on and just below an interface over a slower
        # layer, with the receiver on the interface
        m = layered_model([0.0, 1000.0], [6000.0, 4000.0], [3400.0, 2300.0])
        times = [
            traveltime.first_arrival(m, z, 6000.0, receiver_depth=1000.0)[0]
            for z in (1000.0, 1000.001)
        ]
        assert times[0] == pytest.approx(1.0)
        assert abs(times[1] - times[0]) < 1e-6
        # leaving upward, to travel along the base of the faster layer
        _, takeoff = traveltime.first_arrival(m, 1500.0, 9000.0, receiver_depth=1200.0)
        assert takeoff == pytest.approx(180.0 - math.degrees(math.asin(4 / 6)))

    def test_receiver_and_source_on_one_interface(self):
        # horizontal ray along the faster side of the interface
        slow_below = layered_model([0.0, 1000.0], [6000.0, 4000.0], [3400.0, 2300.0])
        t, takeoff = traveltime.first_arrival(
            slow_below, 1000.0, 6000.0, receiver_depth=1000.0
        )
        assert t == pytest.approx(1.0) and takeoff == 90.0
        t, _ = traveltime.first_arrival(
            self.model, 1000.0, 6000.0, receiver_depth=1000.0
        )
        assert t == pytest.approx(1.0)


def _brute_force_dt(cat, max_m):
    """The old pair loop, with the documented hypocentre distance."""
    from seis.core import geo

    located = []
    for e in cat.events:
        o = events.reference_origin(e)
        if o is not None and o.latitude is not None and o.time is not None:
            located.append((e, o))
    rows = []
    for (e1, o1), (e2, o2) in itertools.combinations(located, 2):
        a, b = geo.ecef(
            [o1.latitude, o2.latitude],
            [o1.longitude, o2.longitude],
            [o1.depth or 0, o2.depth or 0],
        )
        if np.linalg.norm(a - b) > max_m:
            continue
        t1, t2 = _travel(e1, o1), _travel(e2, o2)
        for key in sorted(t1.keys() & t2.keys()):
            (s1, w1), (s2, w2) = t1[key], t2[key]
            rows.append(
                (str(e1.resource_id), str(e2.resource_id), *key, s1 - s2, (w1 + w2) / 2)
            )
    return rows


def _travel(event, origin):
    weights = {str(a.pick_id): a.time_weight for a in origin.arrivals}
    out = {}
    for p in event.picks:
        key = (
            p.waveform_id.network_code,
            p.waveform_id.station_code,
            p.phase_hint[0].upper(),
        )
        w = weights.get(str(p.resource_id))
        out.setdefault(key, (p.time - origin.time, 1.0 if w is None else w))
    return out


class TestPickTableGuarantees:
    def test_rows_in_catalog_order(self, small_synthetic):
        # Hypoinverse relies on it: event_index never decreases and is never
        # -1, also with repeated event ids and an event left out.
        cat = to_obspy(small_synthetic.catalog)
        bad = cat.events[1]
        # A reference origin time out of range: the event is left out.
        bad.origins[0].time = UTCDateTime(2500, 1, 1)
        doubled = cat + cat.copy()
        with pytest.warns(EventSkippedWarning):
            table = events.pick_table(doubled)
        index = table["event_index"].to_numpy()
        assert (index >= 0).all() and (np.diff(index) >= 0).all()
        assert set(index) == set(range(len(doubled))) - {1, 5}
        for i, rows in table.groupby("event_index"):
            ids = [p.resource_id.id for p in doubled[i].picks]
            assert rows["pick_id"].tolist() == [
                p for p in ids if p in set(rows["pick_id"])
            ]

    def test_repeated_pick_keeps_the_event(self, small_synthetic):
        cat = to_obspy(small_synthetic.catalog)
        bad = cat.events[1]
        bad.picks.append(copy.deepcopy(bad.picks[0]))  # the same id again
        with pytest.warns(DuplicateWarning, match=re.escape(bad.resource_id.id)):
            table = events.pick_table(cat)
        assert set(table["event_index"]) == set(range(len(cat)))
        rows = table[table["event_index"] == 1]
        assert rows["pick_id"].tolist() == [p.resource_id.id for p in bad.picks[:-1]]

    def test_copied_origin_uses_preferred_arrivals(self):
        # A relocated origin made with Origin.copy() repeats every arrival id
        # of the first origin; the preferred origin's arrivals count.
        t0 = UTCDateTime(2024, 1, 1)
        picks = [
            ev.Pick(time=t0 + i, waveform_id=ev.WaveformStreamID("XX", f"S{i}"))
            for i in range(3)
        ]
        first = ev.Origin(
            time=t0,
            arrivals=[
                ev.Arrival(pick_id=p.resource_id, phase="P", time_weight=0.25)
                for p in picks
            ],
        )
        second = first.copy()
        second.resource_id = ev.ResourceIdentifier("smi:local/relocated")
        for arrival in second.arrivals:
            arrival.phase, arrival.time_weight = "S", 0.75
        for preferred, phase, weight in ((second, "S", 0.75), (first, "P", 0.25)):
            event = ev.Event(
                picks=picks,
                origins=[first, second],
                preferred_origin_id=preferred.resource_id,
            )
            table = events.pick_table(event)
            assert table["phase"].tolist() == [phase] * 3
            assert table["time_weight"].tolist() == [weight] * 3


class TestMakeObjects:
    def test_obspy_arguments(self):
        quality = ev.OriginQuality(standard_error=0.1)
        origin = events.make_origin(
            "p",
            time=UTCDateTime(0),
            latitude=1.0,
            longitude=2.0,
            depth=3000.0,
            quality=quality,
            depth_type="from location",
        )
        assert origin.quality is quality and origin.depth_type == "from location"
        assert origin.method_id.id == "smi:local/seis/method/p"
        rid = ev.ResourceIdentifier("smi:x/o")
        assert (
            events.make_origin(
                "p",
                time=UTCDateTime(0),
                latitude=0,
                longitude=0,
                depth=0,
                resource_id=rid,
            ).resource_id
            is rid
        )
        arrival = events.make_arrival(
            "p",
            "smi:x/pick",
            "P",
            time_weight=0.5,
            time_residual=math.nan,
            azimuth=None,
        )
        assert arrival.time_weight == 0.5 and arrival.time_residual is None
        assert arrival.azimuth is None and arrival.pick_id.id == "smi:x/pick"

    def test_speed(self):
        """
        Time per call (best of 7, the rounds of the four interleaved)
        against building the same ObsPy object directly, in the same process
        (so machine speed and load cancel): measured 1.0 times (41 and
        60 us); building through the tables took 4 to 5 times.
        """

        def info():
            return ev.CreationInfo(author="a", creation_time=UTCDateTime(), version="0")

        arrival, bare_arrival, origin, bare_origin = best_times(
            lambda: events.make_arrival("p", "smi:x/pick", "P", time_weight=1.0),
            lambda: ev.Arrival(
                resource_id=ev.ResourceIdentifier(),
                pick_id=ev.ResourceIdentifier("smi:x/pick"),
                phase="P",
                time_weight=1.0,
                creation_info=info(),
            ),
            lambda: events.make_origin(
                "p", time=UTCDateTime(0), latitude=1.0, longitude=2.0, depth=3000.0
            ),
            lambda: ev.Origin(
                resource_id=ev.ResourceIdentifier(),
                time=UTCDateTime(0),
                latitude=1.0,
                longitude=2.0,
                depth=3000.0,
                method_id=ev.ResourceIdentifier("smi:x"),
                creation_info=info(),
            ),
        )
        assert arrival < 2 * bare_arrival, (arrival, bare_arrival)
        assert origin < 2 * bare_origin, (origin, bare_origin)

    def test_timing_rounds_are_interleaved(self):
        """The rounds of `best_times()` alternate between the functions, so
        a slow stretch of a shared machine slows one round of each (the
        flake of `test_speed` on macOS x86_64)."""
        order = []
        best = best_times(
            lambda: order.append("a"),
            lambda: order.append("b"),
            rounds=3,
            min_seconds=0,
        )
        assert order == ["a", "b"] * 3 and len(best) == 2


class TestDifferentialTimeWeights:
    WEIGHTS = PICK_WEIGHTS

    def _catalog(self):
        return weighted_picks_catalog(self.WEIGHTS)

    def test_mean_of_pick_weights(self):
        dt = relative.catalog_differential_times(self._catalog())
        pairs = zip(*self.WEIGHTS, strict=True)
        # (a pick of weight 0 is not used)
        expected = [0.5 * (a + b) for a, b in pairs if a and b]
        assert dt["weight"].tolist() == pytest.approx(expected)
        assert dt["cc"].isna().all()

    def test_pick_weight_rule(self):
        # A pick's weight is its arrival's time_weight where set and finite,
        # else 1.0; a row's weight is the mean of its two picks' weights.
        cat = self._catalog()
        given = [np.nan, np.inf, -np.inf, 0.0, 0.25, None]
        for arrival, w in zip(cat[1].origins[0].arrivals, given, strict=True):
            arrival.__dict__["time_weight"] = w  # (ObsPy's setter refuses NaN)
        dt = relative.catalog_differential_times(cat)
        first = self.WEIGHTS[0]
        second = [1.0, 1.0, 1.0, 0.0, 0.25, 1.0]
        pairs = zip(first, second, strict=True)
        expected = [0.5 * (a + b) for a, b in pairs if a and b]
        assert dt["weight"].tolist() == pytest.approx(expected)
        # A pick without an arrival weighs 1.0.
        del cat[1].origins[0].arrivals[:]
        dt = relative.catalog_differential_times(cat)
        expected = [0.5 * (a + 1.0) for a in first if a]
        assert dt["weight"].tolist() == pytest.approx(expected)


class TestGrowClustInputs:
    def test_rxcor(self):
        dt = pd.DataFrame(
            {"cc": [0.9, np.nan, 0.4, -1.0], "weight": [0.1, 0.2, 0.3, 0.4]}
        )
        assert relative.growclust_rxcor(dt).tolist() == [0.9, 1.0, 0.4, -1.0]
        for bad in (np.inf, -np.inf, 1.5):
            with pytest.raises(ValueError, match=r"cc: must lie in \[-1, 1\]"):
                relative.growclust_rxcor(dt.assign(cc=[0.9, np.nan, bad, 0.0]))

    @staticmethod
    def _table(**extra):
        return pd.DataFrame(
            {"event_id_1": ["a", "a"], "event_id_2": ["b", "b"]}
            | {"network": ["XX", "XX"], "station": ["A", "B"], "phase": ["P", "S"]}
            | {"location": ["", ""], "channel": ["", ""]}
            | {"dt": [0.5, 0.7], "weight": [0.6, 0.9]}
            | extra
        )

    def test_origin_time_correction_is_applied_once(self):
        # DT - OTC, as hypoDD applies dt.cc's OTC; NaN or no column is none.
        table = self._table(origin_time_correction=[0.02, np.nan])
        assert relative.travel_time_differences(table).tolist() == [0.48, 0.7]
        assert relative.travel_time_differences(self._table()).tolist() == [0.5, 0.7]
        # The checked table keeps dt as measured.
        out = relative.check_differential_times(table)
        assert out["dt"].tolist() == [0.5, 0.7]

    def test_growclust_reference_warns(self, small_synthetic, tmp_path):
        from seis.test.reference.growclust.core import write_inputs

        dt = relative.catalog_differential_times(small_synthetic.catalog).drop(
            columns="cc"
        )
        with pytest.warns(MissingCorrelationWarning, match="no cc column"):
            write_inputs(
                tmp_path,
                small_synthetic.catalog,
                small_synthetic.inventory,
                dt,
                small_synthetic.model,
            )

    def test_ids_as_text(self):
        # astype(str) of a pydantic id is its repr; the ids must come back.
        table = self._table(cc=[0.8, 0.9]).astype({"event_id_1": object})
        table["event_id_1"] = [sc.ResourceIdentifier(id="smi:a")] * 2
        table["event_id_2"] = [ev.ResourceIdentifier("smi:b"), "smi:b"]
        out = relative.check_differential_times(table)
        assert out["event_id_1"].tolist() == ["smi:a", "smi:a"]
        assert out["event_id_2"].tolist() == ["smi:b", "smi:b"]

    def test_cc_is_optional(self):
        dt = pd.DataFrame(
            {"event_id_1": ["a"], "event_id_2": ["b"], "network": ["XX"]}
            | {"station": ["A"], "location": [""], "channel": [""]}
            | {"phase": ["P"], "dt": [0.5], "weight": [1.0]}
        )
        out = relative.check_differential_times(dt)
        assert list(out.columns) == [*relative.DT_COLUMNS, "kind"]

    def test_event_numbers_name_copies(self, small_synthetic):
        cat = small_synthetic.catalog + to_obspy(small_synthetic.catalog)
        numbers = relative.event_numbers(cat)
        first = cat[0].resource_id.id
        n = len(small_synthetic.catalog)
        assert numbers[first] == 1 and numbers[f"{first}#2"] == n + 1
        dt = relative.catalog_differential_times(cat)
        assert set(dt["event_id_1"]) | set(dt["event_id_2"]) <= set(numbers)


@pytest.mark.parametrize(
    ("value", "on"),
    [
        (None, False),
        ("", False),
        (" ", False),
        ("0", False),
        ("false", False),
        ("No", False),
        ("OFF", False),
        ("1", True),
        ("true", True),
        ("TRUE", True),
        (" yes\n", True),
        ("on", True),
    ],
)
def test_env_flag_rule(monkeypatch, value, on):
    """The one rule of every environment switch (the same table as
    ``seis_testsupport::env``'s test)."""
    if value is None:
        monkeypatch.delenv("SEIS_TEST_SWITCH", raising=False)
    else:
        monkeypatch.setenv("SEIS_TEST_SWITCH", value)
    assert env_flag("SEIS_TEST_SWITCH") is on


@pytest.mark.parametrize(
    "value", ["2", "y", "enabled", "-1", "0.0", "\x1cyes", "\u00a01"]
)
def test_env_flag_rejects_other_values(monkeypatch, value):
    monkeypatch.setenv("SEIS_TEST_SWITCH", value)
    with pytest.raises(ValueError, match="SEIS_TEST_SWITCH="):
        env_flag("SEIS_TEST_SWITCH")
