"""What `octo.associate` and `real.associate` say of doubtful events: S picks at
the time of a P, events at the ends of the depths searched, candidates left out,
and lengths in another unit; and that they are quiet otherwise."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import pytest

import seis.associate.octo as octo
import seis.associate.real as real
from seis.associate import _picks
from seis.core.stations import channel_table
from seis.core.velocity import layered_model
from seis.examples import make_synthetic
from seis.warnings import EventSkippedWarning, SearchEdgeWarning, SuspectPickWarning

V = (6000.0, 3500.0)
MODEL = layered_model([0.0], [V[0]], [V[1]])


def synthetic(**options):
    """Stations and unassociated picks of events in constant velocities."""
    ds = make_synthetic(**{"n_events": 5, "n_stations": 12, "model": MODEL} | options)
    return ds, ds.catalog.picks.drop(columns="event_id")


def run(program, *args, **options):
    """The events and the messages of the warnings by category."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = program(*args, **options)
    return out, {w.category: str(w.message) for w in caught}


def associate(picks, inventory, **options):
    """REAL's events, on a grid for stations some 20 km apart."""
    return real.associate(picks, inventory, V, **{"search_radius": 40e3} | options)


def with_s_at_p(picks, share=1.0):
    """The picks of ``share`` of the stations with an S pick 30 ms after each P."""
    stations = sorted(picks["station"].unique())
    some = picks["station"].isin(stations[: round(share * len(stations))])
    p = picks[(picks["phase_hint"] == "P") & some]
    s = p.assign(
        phase_hint="S",
        time=p["time"] + pd.Timedelta("30ms"),
        resource_id=p["resource_id"] + "/s",
    )
    return pd.concat([picks, s], ignore_index=True)


class TestOcto:
    @pytest.mark.parametrize("radius", [1000.0, 5000.0, 40000.0])
    def test_quiet_on_good_picks(self, radius):
        """Also under a network so small that S comes 0.1 to 0.3 s after P."""
        deep = (0.5 * radius, 0.9 * radius) if radius < 1e4 else (6000.0, 14000.0)
        ds, picks = synthetic(
            station_radius=radius, event_radius=radius / 5, depth_range=deep
        )
        out, said = run(octo.associate, picks, ds.inventory, V)
        assert len(out.events) == 5 and said == {}

    def test_s_picks_at_the_time_of_a_p(self):
        ds, picks = synthetic(station_radius=15000.0, event_radius=3000.0)
        out, said = run(octo.associate, with_s_at_p(picks), ds.inventory, V)
        a = out.picks.pivot_table(
            index=["event_id", "station"], columns="phase_hint", values="time"
        )
        at_p = int(((a["S"] - a["P"]) < pd.Timedelta("0.15s")).sum())
        assert at_p > 10
        message = said.pop(SuspectPickWarning)
        assert message.startswith(f"{at_p} of 60 S picks of the events are within 0.15")
        assert said == {}

    def test_few_s_picks_at_the_time_of_a_p_are_left_to_chance(self):
        ds, picks = synthetic(n_stations=30, station_radius=15000.0)
        out, said = run(octo.associate, with_s_at_p(picks, 0.03), ds.inventory, V)
        assert len(out.events) == 5 and said == {}

    def test_events_below_the_depths_searched(self):
        ds, picks = synthetic(depth_range=(20000.0, 30000.0))
        _, said = run(octo.associate, picks, ds.inventory, V, depth_range=(0, 15e3))
        assert said.pop(SearchEdgeWarning).startswith(
            "5 of 5 events are at the bottom of the depths searched (15000 m below "
            "sea level): they may be deeper"
        )
        assert said == {}

    def test_events_above_the_depths_searched(self):
        """Events above sea level, under stations 2 km up."""
        ds, picks = synthetic(
            station_radius=8000.0, event_radius=2000.0, depth_range=(200.0, 900.0)
        )
        up = channel_table(ds.inventory).assign(elevation=2000.0)
        _, said = run(octo.associate, picks, up, V)
        assert "5 of 5 events are at the top" in said.pop(SearchEdgeWarning)
        assert said == {}
        _, said = run(octo.associate, picks, up, V, depth_range=(-2000.0, 50e3))
        assert said == {}

    def test_depths_in_km(self):
        ds, picks = synthetic()
        with pytest.warns(SearchEdgeWarning, match="^depth_range spans only 30 m; dep"):
            octo.associate(picks, ds.inventory, V, depth_range=(0, 30))


class TestReal:
    def test_quiet_on_good_picks(self):
        ds, picks = synthetic()
        out, said = run(associate, picks, ds.inventory)
        assert len(out.events) == 5 and said == {}

    def test_events_below_the_depths_searched(self):
        ds, picks = synthetic(depth_range=(14000.0, 18000.0))
        out, said = run(associate, picks, ds.inventory, max_depth=12e3)
        np.testing.assert_allclose(out.origins["depth"], 12e3, atol=0.1)
        message = said.pop(SearchEdgeWarning)
        assert message.startswith("5 of 5 events are at the bottom")
        assert message.endswith("Give a larger max_depth")

    def test_events_below_the_deepest_node(self):
        """Without the relocation the search ends there, not at ``max_depth``."""
        ds, picks = synthetic(depth_range=(14000.0, 18000.0))
        options = {"max_depth": 11e3, "sanum": 0}
        out, said = run(associate, picks, ds.inventory, **options)
        assert (out.origins["depth"] == 10e3).all()
        message = "5 of 5 events are at the bottom of the depths searched (10000 m"
        assert said[SearchEdgeWarning].startswith(message)

    def test_events_lost_to_the_spread_after_the_pick_selection(self):
        """And one that another rule leaves out too isn't said to be lost to it."""
        ds, picks = synthetic(n_events=1, seed=8, pick_noise=0.35)
        out, said = run(associate, picks, ds.inventory)
        assert len(out.events) == 0
        message = "1 of 1 candidate events left out: spread of the origin times"
        assert said[EventSkippedWarning].startswith(message)
        assert len(associate(picks, ds.inventory, std0=0.55).events) == 1
        ds, picks = synthetic(n_events=1)
        for std0 in (0.4, 2.0):
            options = {"std0": std0, "max_azimuthal_gap": 10}
            out, said = run(associate, picks, ds.inventory, **options)
            assert len(out.events) == 0 and said == {}

    def test_depths_in_km(self):
        ds, picks = synthetic()
        with pytest.warns(SearchEdgeWarning, match="max_depth spans only 20 m"):
            associate(picks, ds.inventory, max_depth=20, depth_spacing=2)

    def test_events_under_a_small_network(self):
        """Events deeper than half the network's extent, which REAL's ``nxd`` drops."""
        ds, picks = synthetic(
            station_radius=1000.0, event_radius=200.0, depth_range=(2500.0, 3500.0)
        )
        out, said = run(associate, picks, ds.inventory, search_radius=1e3)
        assert len(out.events) == 5 and said == {}
        for options in ({"nxd": 0.5}, {"legacy_real": True}):
            out, said = run(
                associate, picks, ds.inventory, search_radius=1e3, **options
            )
            assert len(out.events) == 0
            assert said == {
                EventSkippedWarning: "5 of 5 candidate events left out: nearest "
                "station beyond nxd times the stations' extent: 5"
            }

    def test_events_of_a_wide_network(self):
        """A grid too coarse for ``std0``."""
        ds, picks = synthetic(
            n_events=10, n_stations=24, station_radius=300e3, event_radius=150e3
        )
        out, said = run(associate, picks, ds.inventory, search_radius=200e3)
        n = len(out.events)
        assert n < 9
        message = said.pop(EventSkippedWarning)
        assert f"of {n + int(message.split()[0])} candidate events" in message
        assert "spread of the origin times above std0" in message
        assert "nxd" not in message
        out, said = run(associate, picks, ds.inventory, search_radius=200e3, std0=2.0)
        assert len(out.events) == 10 and EventSkippedWarning not in said
        tables = real.associate_tables(
            picks.assign(phase=picks["phase_hint"]),
            channel_table(ds.inventory)
            .drop_duplicates("station")
            .assign(id=lambda t: t["station"]),
            V,
            std0=2.0,
            search_radius=200e3,
        )
        assert len(tables[0]) == 10

    @pytest.mark.parametrize(
        "radius",
        [0.4, 99, np.float32(1), np.float64(0.4), np.int64(1), np.array(0.4)],
        ids=lambda x: type(x).__name__,
    )
    def test_a_radius_in_degrees(self, radius):
        ds, picks = synthetic(n_events=1)
        rule = "search_radius: must be in metres and at least 100"
        match = re.escape(f"{rule}, got {float(radius):g} ")
        with pytest.raises(ValueError, match=match):
            associate(picks, ds.inventory, search_radius=radius)
        with pytest.raises(ValueError, match=r"0\.4 degrees are 44476 m"):
            associate(picks, ds.inventory, search_radius=0.4)
        places = [40.0, 40.1], [12.0, 12.1], [0.0, 0.0]
        with pytest.raises(ValueError, match=match):
            real.associate_arrays(
                *places,
                [1.0, 2.0],
                [0, 1],
                [0, 0],
                velocity_model=V,
                search_radius=radius,
            )


def test_depth_edges():
    """Both ends in one warning, the top only where stations are above it."""

    def message(depth, *args, **options):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _picks.warn_depth_edges(np.array(depth), "limits", *args, **options)
        return [str(w.message) for w in caught]

    depth = [100.0, 5000.0, 9700.0, 9800.0]
    [both] = message(depth, 0.0, 10e3, 400.0, True)
    assert "2 of 4 events are at the bottom" in both and "1 of 4 events are at" in both
    [bottom] = message(depth, 0.0, 10e3, 400.0)
    assert "top" not in bottom
    assert message(depth, 0.0, 10e3, 50.0, True) == []
    assert message([], 0.0, 10e3, 50.0, True) == []
    assert message(depth, 0.0, 0.0, 1.0)[0].startswith("4 of 4")
