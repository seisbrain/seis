"""What `octo.associate` and `real.associate` say of doubtful events: at the ends
of the depths or the edge of the area searched, and lengths in another unit; and
that they are quiet otherwise."""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pandas as pd
import pytest

import seis.associate.octo as octo
import seis.associate.real as real
from seis import LayeredModel
from seis.associate import _picks
from seis.core.stations import channel_table
from seis.examples import make_synthetic
from seis.warnings import EventSkippedWarning, SearchEdgeWarning

V = {"velocity_p": 6000.0, "velocity_s": 3500.0}
MODEL = LayeredModel(depth_min=[0.0], vp=6000.0, vs=3500.0)


def synthetic(**options):
    """Stations and unassociated picks of events in constant velocities."""
    ds = make_synthetic(
        **{"n_events": 5, "n_stations": 12, "velocity_model": MODEL} | options
    )
    return ds, ds.catalog.picks.drop(columns="event_id")


def run(program, *args, **options):
    """The events and the messages of the warnings by category."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = program(*args, **options).catalog
    return out, {w.category: str(w.message) for w in caught}


def associate_at_40_km(picks, inventory, **options):
    """REAL's events, on a grid for stations some 20 km apart."""
    options = {"search_radius": 40e3} | options
    return real.associate(picks, inventory, **options)


def associate(picks, inventory, **options):
    """Those with constant velocities."""
    return associate_at_40_km(picks, inventory, **V, **options)


class TestOcto:
    @pytest.mark.parametrize("radius", [1000.0, 5000.0, 40000.0])
    def test_quiet_on_good_picks(self, radius):
        """Also under a network so small that S comes 0.1 to 0.3 s after P."""
        low, high = (0.5 * radius, 0.9 * radius) if radius < 1e4 else (6e3, 14e3)
        ds, picks = synthetic(
            station_radius=radius,
            event_radius=radius / 5,
            depth_min=low,
            depth_max=high,
        )
        out, said = run(octo.associate, picks, ds.inventory, **V)
        assert len(out.events) == 5 and said == {}

    def test_events_below_the_depths_searched(self):
        ds, picks = synthetic(depth_min=20000.0, depth_max=30000.0)
        _, said = run(octo.associate, picks, ds.inventory, **V, depth_max=15e3)
        assert said.pop(SearchEdgeWarning).startswith(
            "5 of 5 events are at the bottom of the depths searched (15000 m below "
            "sea level): they may be deeper, with wrong epicentres too, or false"
        )
        assert said == {}

    def test_events_above_the_depths_searched(self):
        """Events above sea level, under stations 2 km up."""
        ds, picks = synthetic(
            station_radius=8000.0, event_radius=2000.0, depth_min=200.0, depth_max=900.0
        )
        up = channel_table(ds.inventory).assign(elevation=2000.0)
        _, said = run(octo.associate, picks, up, **V)
        assert "5 of 5 events are at the top" in said.pop(SearchEdgeWarning)
        assert said == {}
        _, said = run(octo.associate, picks, up, **V, depth_min=-2000.0)
        assert said == {}

    def test_events_outside_the_area_searched(self):
        """Events some 37 km east of the stations that saw them."""
        ds, picks = synthetic(n_stations=60, station_radius=80e3, event_radius=5e3)
        channels = channel_table(ds.inventory)
        west = channels[channels["longitude"] < -120.4]
        given = picks[picks["station"].isin(west["station"])], west
        octo_there = functools.partial(octo.associate, **V)
        _, said = run(octo_there, *given, depth_max=50e3)
        message = "5 of 5 events are at the edge of the area searched"
        assert said.pop(SearchEdgeWarning).startswith(message) and said == {}
        _, said = run(octo_there, *given, depth_max=400.0)
        assert said[SearchEdgeWarning].count(" of 5 events") == 1
        assert message in said[SearchEdgeWarning]
        out, said = run(octo_there, *given, margin=60e3)
        assert len(out.events) == 5 and said == {}

    def test_depths_in_km(self):
        ds, picks = synthetic()
        _, said = run(octo.associate, picks, ds.inventory, **V, depth_max=30)
        message = (
            "the depths searched span only 30 m, less than the search tells apart "
            "(1500 m); depths are in metres"
        )
        assert said == {SearchEdgeWarning: message}

    def test_a_short_range_of_depths(self):
        """Events are at its end if the search has more than one depth for them."""
        ds, picks = synthetic(
            station_radius=8000.0,
            event_radius=2000.0,
            depth_min=200.0,
            depth_max=1300.0,
        )
        given = functools.partial(octo.associate, **V), picks, ds.inventory
        out, said = run(*given, depth_max=1499.0)
        assert (out.origins["depth"] == 749.5).all()
        assert said.pop(SearchEdgeWarning).startswith(
            "the depths searched span only 1499 m, less than the search tells apart"
        )
        assert said == {}
        finer = {"min_node_size_location": 50.0}
        for options, bottom in (({}, 1500), ({"settings": finer}, 400)):
            out, said = run(*given, depth_max=bottom, **options)
            assert out.origins["depth"].nunique() > 1
            message = (
                f"2 of 5 events are at the bottom of the depths searched ({bottom} m"
            )
            assert message in said[SearchEdgeWarning]
        _, said = run(*given, depth_min=600.0, depth_max=600.0)
        assert said[SearchEdgeWarning].startswith("the depths searched span only 0 m")


class TestReal:
    def test_quiet_on_good_picks(self):
        ds, picks = synthetic()
        out, said = run(associate, picks, ds.inventory)
        assert len(out.events) == 5 and said == {}

    def test_events_below_the_depths_searched(self):
        ds, picks = synthetic(depth_min=14000.0, depth_max=18000.0)
        out, said = run(associate, picks, ds.inventory, depth_max=12e3)
        np.testing.assert_allclose(out.origins["depth"], 12e3, atol=0.1)
        message = said.pop(SearchEdgeWarning)
        assert message.startswith("5 of 5 events are at the bottom")
        assert message.endswith("Try a larger depth_max")

    def test_events_below_the_deepest_node(self):
        """Without the relocation the search ends there, not at ``depth_max``."""
        ds, picks = synthetic(depth_min=14000.0, depth_max=18000.0)
        options = {"depth_max": 11e3, "settings": {"SAnum": 0}}
        out, said = run(associate, picks, ds.inventory, **options)
        assert (out.origins["depth"] == 10e3).all()
        message = "5 of 5 events are at the bottom of the depths searched (10000 m"
        assert said[SearchEdgeWarning].startswith(message)
        out, said = run(associate, picks, ds.inventory, **options | {"depth_max": 1500})
        assert (out.origins["depth"] == 0.0).all()
        assert said[SearchEdgeWarning].startswith("the depths searched span only 0 m")

    def test_the_spread_after_the_pick_selection(self):
        """An event that the search finds and `max_rms` then leaves out."""
        ds, picks = synthetic(n_events=1, seed=8, pick_noise=0.35)
        for spread, n in ((0.5, 0), (0.55, 1)):
            options = {"max_rms": spread, "horizontal_spacing": 8e3}
            out, said = run(associate, picks, ds.inventory, **options)
            assert len(out.events) == n and said == {}

    def test_quiet_where_a_threshold_leaves_no_event(self):
        ds, picks = synthetic(n_events=1)
        for spread in (0.4, 2.0):
            options = {"max_rms": spread, "settings": {"gap": 10}}
            out, said = run(associate, picks, ds.inventory, **options)
            assert len(out.events) == 0 and said == {}

    def test_one_event_lost_of_many(self):
        ds, picks = synthetic(n_events=12, n_stations=16, seed=0, pick_noise=0.3)
        out, said = run(associate, picks, ds.inventory, horizontal_spacing=8e3)
        assert len(out.events) == 11 and said == {}

    def test_depths_in_km(self):
        ds, picks = synthetic()
        with pytest.warns(SearchEdgeWarning, match="searched span only 20 m"):
            associate(picks, ds.inventory, depth_max=20, depth_spacing=2)

    def test_events_under_a_small_network(self):
        """Events deeper than half the network's extent, which REAL's ``nxd`` drops."""
        ds, picks = synthetic(
            station_radius=1000.0,
            event_radius=200.0,
            depth_min=2500.0,
            depth_max=3500.0,
        )
        out, said = run(associate, picks, ds.inventory, search_radius=1e3)
        assert len(out.events) == 5 and said == {}
        given = picks, ds.inventory
        for program, options in (
            (real.associate, {"settings": {"nxd": 0.5}}),
            (real.legacy.associate, {}),
        ):
            out, said = run(program, *given, **V, search_radius=1e3, **options)
            assert len(out.events) == 0 and said == {}

    def test_events_of_a_wide_network(self):
        """A grid too coarse for the default `max_rms`."""
        ds, picks = synthetic(
            n_events=10, n_stations=24, station_radius=300e3, event_radius=150e3
        )
        options = {"search_radius": 200e3, "horizontal_spacing": 40e3}
        out, said = run(associate, picks, ds.inventory, **options)
        assert len(out.events) < 9 and said == {}
        out, said = run(associate, picks, ds.inventory, max_rms=2.0, **options)
        assert len(out.events) == 10 and EventSkippedWarning not in said

    @pytest.mark.parametrize(
        "radius",
        [0.4, 99, np.float32(1), np.float64(0.4), np.int64(1), np.array(0.4)],
        ids=lambda x: type(x).__name__,
    )
    def test_a_radius_in_degrees(self, radius):
        ds, picks = synthetic(n_events=1)
        rule = "search_radius: must be in metres and at least 100"
        with pytest.raises(ValueError, match=f"{rule}, got {float(radius):g}$"):
            associate(picks, ds.inventory, search_radius=radius)


@pytest.mark.parametrize("program", [octo.associate, associate_at_40_km])
def test_constant_velocities(program):
    """They are refused as those of a layer are: swapped, in km/s, negative."""
    ds, picks = synthetic(n_events=1)
    for vp, vs, message in (
        (3500.0, 6000.0, "vs.*: must be .* below vp, got 6000"),
        (6.0, 3.5, r"vp: must be in m/s, got at most 6 \(km/s\?\)"),
        (6000.0, -1.0, "velocity_s: must be finite and positive"),
    ):
        with pytest.raises(ValueError, match=message):
            program(picks, ds.inventory, velocity_p=vp, velocity_s=vs)
    out, said = run(program, picks, ds.inventory, velocity_p=6000, velocity_s=3500)
    assert len(out.events) == 1 and said == {}


@pytest.mark.parametrize("program", [octo.associate, associate_at_40_km])
def test_either_a_model_or_both_velocities(program):
    ds, picks = synthetic(n_events=1)
    one, model = {"velocity_p": 6000.0}, {"velocity_model": MODEL}
    for options in ({}, one, model | one, model | V):
        with pytest.raises(ValueError, match="give either a velocity_model or veloci"):
            program(picks, ds.inventory, **options)


@pytest.mark.parametrize("program", [octo.associate, associate_at_40_km])
def test_picks_that_can_make_no_event(program):
    """Four stations have at most 8 picks of an event."""
    ds, picks = synthetic(n_stations=4)
    program = functools.partial(program, **V)
    given = picks, ds.inventory
    out, said = run(program, *given, min_picks=9)
    assert len(out.events) == 0
    message = (
        "no event: with one P and one S pick of each station there are 8 picks, "
        "min_picks is 9"
    )
    assert said == {EventSkippedWarning: message}
    _, said = run(program, *given, min_picks=4, min_s_picks=5)
    assert "4 S picks, min_s_picks is 5" in said[EventSkippedWarning]
    _, said = run(program, picks[picks["phase_hint"] == "S"], *given[1:], min_picks=4)
    assert "0 P picks, min_p_picks is 3" in said[EventSkippedWarning]
    out, said = run(program, *given, min_picks=8)
    assert len(out.events) == 5 and said == {}
    # P picks at all four stations, S picks at two of them
    both = picks["station"].isin(picks["station"].unique()[:2])
    given = picks[both | (picks["phase_hint"] == "P")], ds.inventory
    _, said = run(program, *given, min_picks=4, min_p_and_s_picks=3)
    assert "2 stations with both, min_p_and_s_picks is 3" in said[EventSkippedWarning]
    out, said = run(program, *given, min_picks=4, min_p_and_s_picks=2)
    assert len(out.events) == 5 and said == {}


@pytest.mark.parametrize("program", [octo.associate, associate_at_40_km])
def test_quiet_where_there_is_no_event(program):
    """Picks of enough stations, but at times that fit no event."""
    ds, picks = synthetic(n_events=1)
    apart = pd.to_timedelta(np.arange(len(picks)) * 10, unit="min")
    picks = picks.assign(time=picks["time"] + apart)
    out, said = run(program, picks, ds.inventory, **V)
    assert len(out.events) == 0 and said == {}


def test_depth_edges():
    """Both ends in one warning, the top only where stations are above it."""

    def message(depth, *args, **options):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _picks.warn_depth_edges(np.array(depth), *args, **options)
        return [str(w.message) for w in caught]

    depth = [100.0, 5000.0, 9700.0, 9800.0]
    [both] = message(depth, 0.0, 10e3, 400.0, True)
    assert "2 of 4 events are at the bottom" in both and "1 of 4 events are at" in both
    [bottom] = message(depth, 0.0, 10e3, 400.0)
    assert "top" not in bottom
    assert message(depth, 0.0, 10e3, 50.0, True) == []
    assert message([], 0.0, 10e3, 50.0, True) == []
    assert message(depth, 0.0, 0.0, 1.0) == [
        "the depths searched span only 0 m, less than the search tells apart (2 m); "
        "depths are in metres"
    ]
