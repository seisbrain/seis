"""
What the relocation programs say of data that give a wrong result which looks
good: differential times of the wrong sign, groups that nothing links, events
that are left where they were.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.warnings as sw
from seis import examples, locate
from seis.core import _relative as relative
from seis.core.proj import Projection
from seis.core.stations import channel_table

PROGRAMS = [hdd, grow]
#: GrowClust's limits for starting locations some 2 km off.
WIDE = {"hshiftmax": 10e3, "vshiftmax": 10e3, "distmax": 20e3, "distmax2": 20e3}


@pytest.fixture(scope="module")
def dataset():
    return examples.make_synthetic(n_events=12, seed=3)


@pytest.fixture(scope="module")
def cc_times(dataset):
    """Differential times as measured on waveforms (3 ms of noise)."""
    dt = locate.catalog_differential_times(dataset.catalog, max_separation=50e3)
    noise = np.random.default_rng(0).normal(0, 0.003, len(dt))
    return dt.assign(dt=dt["dt"] + noise, kind="cc", cc=0.9)


def run(program, dataset, dt, catalog=None, **kw):
    """The relocated catalog, and the warnings by class."""
    catalog = dataset.catalog if catalog is None else catalog
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = program.relocate(
            catalog, dataset.inventory, dataset.model, differential_times=dt, **kw
        )
    return out, {w.category: str(w.message) for w in caught}


@pytest.mark.parametrize("program", PROGRAMS)
class TestSign:
    def test_reversed_times_are_told(self, program, dataset, cc_times):
        reverse = cc_times.assign(dt=-cc_times["dt"])
        catalog = locate.catalog_differential_times(dataset.catalog)
        for dt in (reverse, pd.concat([catalog, reverse], ignore_index=True)):
            _, told = run(program, dataset, dt)
            message = told[sw.DifferentialTimeSignWarning]
            assert message.startswith(f"the {len(reverse)} cross-correlation")

    def test_times_that_are_not_used_say_nothing(self, program, dataset, cc_times):
        """Neither the S times of a run with P only, nor, in HypoDD, times
        without a weight, which may be NaN."""
        is_p = cc_times["phase"] == "P"
        sign = np.where(is_p, -1.0, 1.0)
        dt = cc_times.assign(dt=cc_times["dt"] * sign)
        only_p = {"phases": "P"} if program is hdd else {"p_only": True}
        _, told = run(program, dataset, dt, **only_p)
        count = f"the {is_p.sum()} cross-correlation"
        assert told[sw.DifferentialTimeSignWarning].startswith(count)
        if program is hdd:
            dt = cc_times.assign(dt=-cc_times["dt"])
            none = dt.iloc[:1].assign(dt=np.nan, weight=0.0)
            _, told = run(program, dataset, pd.concat([dt, none], ignore_index=True))
            count = f"the {len(dt)} cross-correlation"
            assert told[sw.DifferentialTimeSignWarning].startswith(count)

    def test_only_times_that_count_are_judged(self, program, dataset, cc_times):
        """GrowClust drops an rxcor below min_cc_keep, HypoDD a weight below
        1e-5: such times neither warn nor hide those that count."""
        out = {"weight": 5e-6} if program is hdd else {"cc": 0.3}
        kw = {} if program is hdd else {"min_cc_keep": 0.5}
        reverse = cc_times.assign(dt=-cc_times["dt"])
        few = np.arange(len(cc_times)) % 4 == 0
        for used, dropped, warns in (
            (cc_times[few], reverse[~few].assign(**out), False),
            (reverse[few], cc_times[~few].assign(**out), True),
        ):
            dt = pd.concat([used, dropped], ignore_index=True)
            _, told = run(program, dataset, dt, **kw)
            assert (sw.DifferentialTimeSignWarning in told) == warns
            if warns:
                message = told[sw.DifferentialTimeSignWarning]
                assert message.startswith(f"the {few.sum()} cross-correlation")

    def test_good_times_are_quiet(self, program, dataset, cc_times):
        """Origin times that are off by seconds change no sign, nor does a
        program say so of the catalog's own times."""
        ids = dataset.truth["event_id"]
        late = pd.Series(np.linspace(-3.0, 3.0, len(ids)), index=ids)
        shift = cc_times["event_id_1"].map(late) - cc_times["event_id_2"].map(late)
        shifted = cc_times.assign(dt=cc_times["dt"] + shift.to_numpy())
        reversed_ct = cc_times.assign(dt=-cc_times["dt"], kind="ct")
        for dt in (cc_times, shifted, reversed_ct):
            _, told = run(program, dataset, dt)
            assert sw.DifferentialTimeSignWarning not in told

    def test_locations_that_predict_nothing_are_quiet(self, program, dataset, cc_times):
        """Starting locations as wrong as the cluster is large."""
        rng = np.random.default_rng(1)
        origins = dataset.catalog.origins
        for column in ("latitude", "longitude", "depth"):
            origins[column] = rng.permutation(origins[column].to_numpy())
        catalog = dataset.catalog.replace(origins=origins)
        _, told = run(program, dataset, cc_times, catalog)
        assert sw.DifferentialTimeSignWarning not in told


@pytest.mark.parametrize("rule", ["min_good", "min_pair_cc"])
def test_pairs_that_growclust_drops_are_not_judged(dataset, cc_times, rule):
    """Pairs with too few good times, or a mean rxcor that is too low."""
    pair = cc_times["event_id_1"] + cc_times["event_id_2"]
    dropped = pair.isin(pair.unique()[::2])
    if rule == "min_good":  # (6 of the 12 stations, both phases)
        first = cc_times.groupby(pair).cumcount() < 8
        dt, kw = cc_times[~dropped | first], {"min_good": 9}
    else:
        dt, kw = cc_times.assign(cc=np.where(dropped, 0.7, 0.9)), {"min_pair_cc": 0.8}
    dropped = dropped[dt.index]
    n = f"the {(~dropped).sum()} cross-correlation"
    for wrong, warns in ((dropped, False), (~dropped, True)):
        told = run(
            grow, dataset, dt.assign(dt=np.where(wrong, -dt["dt"], dt["dt"])), **kw
        )[1]
        assert (sw.DifferentialTimeSignWarning in told) == warns
        assert not warns or told[sw.DifferentialTimeSignWarning].startswith(n)


def test_growclust_measures_on_the_plane_of_a_projection():
    """The station distance that makes a time a good one, across the
    antimeridian too."""
    arrays = {
        "latitude": np.zeros(2),
        "longitude": np.array([179.99, -179.99]),
        "station_latitude": np.zeros(2),
        "station_longitude": np.array([179.98, 179.0]),
        "event_1": np.zeros(2, int),
        "event_2": np.ones(2, int),
        "station": np.arange(2),
        "phase": np.ones(2, int),
        "cc": np.ones(2),
    }
    kw = dict(min_cc_keep=0.0, min_cc=0.6, min_pair_cc=0.0, p_only=False)
    kw["max_pair_station_distance"] = 5000.0
    plane = Projection.from_trans("SIMPLE 0 180 0")
    for projection, n, takes in ((plane, 1, True), (plane, 2, False), (None, 1, False)):
        used = grow.core._counting(arrays, projection, kw | {"min_good": n})
        assert used.tolist() == [takes] * 2


def test_a_projection_given_as_text(dataset, cc_times):
    """As `relocate` takes it, with a 1D velocity model."""
    text = "SIMPLE 35 -118 0"
    _, told = run(grow, dataset, cc_times, projection=text)
    assert sw.DifferentialTimeSignWarning not in told
    reverse = cc_times.assign(dt=-cc_times["dt"])
    assert (
        sw.DifferentialTimeSignWarning
        in run(grow, dataset, reverse, projection=text)[1]
    )


@pytest.mark.parametrize(
    "rule", ["max_centroid_distance", "max_pair_station_distance", "iterations"]
)
def test_times_that_hypodd_leaves_out_are_not_judged(dataset, cc_times, rule):
    """Those of far stations, and of a phase without a weight in every set."""
    if rule == "iterations":
        dropped = (cc_times["phase"] == "S").to_numpy()
        kw = {rule: hdd.DEFAULTS["iterations_cc"].copy()}
        kw[rule][:, 2] = 0.0
    else:
        position = ["latitude", "longitude"]
        events = locate.events_table(dataset.catalog).set_index("event_id")[position]
        table = channel_table(dataset.inventory).drop_duplicates("station")
        middle = events.mean().to_numpy()
        if rule == "max_pair_station_distance":
            pair = (events.loc[cc_times[f"event_id_{k}"]].to_numpy() for k in (1, 2))
            middle = sum(pair) / 2
        table = table.set_index("station")[position]
        north, east = (table.loc[cc_times["station"]].to_numpy() - middle).T
        cosine = np.cos(np.radians(events["latitude"].mean()))
        away = np.hypot(north, east * cosine) * relative.METRES_PER_DEGREE
        steps = np.unique(away)
        steps = steps[len(steps) // 4 : -len(steps) // 4]
        at = np.argmax(np.diff(steps))  # (the widest gap, whatever the earth's shape)
        kw = {rule: steps[at : at + 2].mean()}
        dropped = away > kw[rule]
    assert 0.2 < dropped.mean() < 0.8
    for wrong, warns in ((dropped, False), (~dropped, True)):
        dt = cc_times.assign(dt=np.where(wrong, -1.0, 1.0) * cc_times["dt"])
        told = run(hdd, dataset, dt, **kw)[1]
        assert (sw.DifferentialTimeSignWarning in told) == warns
        if warns:
            message = told[sw.DifferentialTimeSignWarning]
            assert message.startswith(f"the {(~dropped).sum()} cross-correlation")


class TestCheckSign:
    """The check on made-up arrivals, without a relocation."""

    @staticmethod
    def told(east, depth, sign=1.0, head=True, near=True):
        """Whether the times of events ``east`` (m) of a point at ``depth``
        (m) warn: first arrivals of 5000 over 8000 m/s from 10 km on, or
        direct waves alone. Four stations are 100 km to the west, and with
        ``near`` four 4 km around."""
        n = 4 if near else 0
        x = np.r_[np.full(4, -1e5), [0.0, 4e3, 0.0, -4e3][:n]]
        y = np.r_[[-3e4, -1e4, 1e4, 3e4], [4e3, 0.0, -4e3, 0.0][:n]]
        h = np.hypot(x - np.asarray(east)[:, None], y)
        z = np.asarray(depth, float)[:, None]
        t = np.hypot(h, z) / 5000.0
        if head:
            down = np.sqrt(1 / 5000.0**2 - 1 / 8000.0**2)
            t = np.minimum(t, h / 8000.0 + (20e3 - z) * down)
        i, j = np.triu_indices(len(z), 1)
        a, b, k = (
            v.ravel()
            for v in np.broadcast_arrays(i[:, None], j[:, None], np.arange(len(x)))
        )
        degree = relative.METRES_PER_DEGREE
        events = np.zeros(len(z)), np.asarray(east) / degree, z[:, 0]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            relative.check_sign(
                events,
                (y / degree, x / degree),
                a,
                b,
                k,
                np.zeros(len(a), bool),
                sign * (t[a, k] - t[b, k]),
            )
        return [w.category for w in caught] == [sw.DifferentialTimeSignWarning]

    def test_deeper_events_arrive_earlier_by_head_waves(self):
        """Events at one epicentre, 1000 to 1300 m deep, 100 km away: right
        times, of which the straight ray says the opposite."""
        depth = np.linspace(1000.0, 1300.0, 4)
        for near in (True, False):
            assert not self.told(np.zeros(4), depth, near=near)
        # faults of all dips: the deeper events are farther from the stations in the
        # west, where they arrive earlier
        depth = np.linspace(1000.0, 8000.0, 40)
        wobble = 100.0 * np.sin(np.arange(40.0) ** 2)
        for east in (0.05, 0.4, 1.05, 3.0, -0.4, -1.05):
            for off in (0.0, wobble):
                assert not self.told(east * depth + off, depth)

    def test_events_side_by_side_are_judged(self):
        east = np.linspace(0.0, 3000.0, 12)
        depth = 2000.0 + 0.3 * east
        for head in (True, False):
            assert self.told(east, depth, -1.0, head=head)
            assert not self.told(east, depth, head=head)

    def test_the_speed_at_a_station_may_be_anything(self):
        """Right direct times of events 8 km deep, with stations in the east,
        nearly above, and farther away in the northeast: the times grow the
        faster the flatter the ray, which only a velocity model tells."""
        rng = np.random.default_rng(1)
        x, y, z = (rng.uniform(-w, w, 20) for w in (500.0, 50.0, 100.0))
        sx = np.r_[np.linspace(1.5e3, 3e3, 4), np.linspace(1e4, 1.3e4, 4)]
        sy = np.r_[np.zeros(4), np.linspace(1e4, 1.3e4, 4)]
        i, j = np.triu_indices(20, 1)
        a, b, k = np.repeat(i, 8), np.repeat(j, 8), np.tile(np.arange(8), len(i))
        t = np.sqrt((sx - x[:, None]) ** 2 + (sy - y[:, None]) ** 2 + 8000.0**2)
        t = np.sqrt(t**2 + z[:, None] * 16000.0) / 6000.0
        degree = relative.METRES_PER_DEGREE
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            relative.check_sign(
                (y / degree, x / degree, 8000.0 + z),
                (sy / degree, sx / degree),
                a,
                b,
                k,
                np.zeros(len(a), bool),
                t[a, k] - t[b, k],
            )

    def test_rounding_is_no_prediction(self):
        """Epicentres that differ by rounding alone, at one depth."""
        east = np.arange(40) * 1e-9
        for sign in (1.0, -1.0):
            assert not self.told(east, np.full(40, 2000.0), sign)


class TestUnlinkedGroups:
    @pytest.fixture(scope="class")
    def apart(self, dataset, cc_times):
        """The times within the first five events and within the others."""
        first = set(dataset.truth["event_id"][:5])
        a, b = (cc_times[f"event_id_{k}"].isin(first) for k in (1, 2))
        return cc_times[a == b]

    def test_groups_relocated_as_one_are_told(self, dataset, apart):
        out, told = run(hdd, dataset, apart)
        assert out.origins.query("preferred")["cluster"].nunique() == 1
        message = told[sw.UnlinkedGroupsWarning]
        assert message.startswith("1 cluster(s) with groups of events")
        assert message.endswith("1 (groups of 7, 5 events)")

    def test_times_without_a_weight_link_nothing(self, dataset, apart, cc_times):
        """Catalog times between the groups that the iterations give no weight."""
        between = cc_times.drop(apart.index).assign(kind="ct", cc=np.nan)
        dt = pd.concat([apart, between], ignore_index=True)
        rows = [[5, 1, 1, -9, -9, ct, ct, -9, -9, 1] for ct in (0, 1)]
        _, told = run(hdd, dataset, dt, min_obs_ct=0, iterations=rows[:1])
        message = told[sw.UnlinkedGroupsWarning]
        assert message.endswith("1 (groups of 7, 5 events)")
        _, told = run(hdd, dataset, dt, min_obs_ct=0, iterations=rows[1:])
        assert sw.UnlinkedGroupsWarning not in told

    def test_many_groups_are_counted_in_short(self, dataset, cc_times):
        """Pairs of events: the message names five groups."""
        rank = pd.Series(range(12), index=dataset.truth["event_id"])
        a, b = (cc_times[f"event_id_{k}"].map(rank) // 2 for k in (1, 2))
        _, told = run(hdd, dataset, cc_times[a == b])
        assert "(groups of 2, 2, 2, 2, 2, ... events)" in told[sw.UnlinkedGroupsWarning]

    def test_groups_kept_apart_are_quiet(self, dataset, apart, cc_times):
        for dt, kw in ((cc_times, {}), (apart, {"min_obs_cc": 4})):
            _, told = run(hdd, dataset, dt, **kw)
            assert sw.UnlinkedGroupsWarning not in told
        out, told = run(grow, dataset, apart, **WIDE)
        assert out.origins.query("preferred")["cluster"].nunique() == 2


class TestNotRelocated:
    """GrowClust's report; HypoDD's is in tests/hypodd."""

    def test_events_left_where_they_were(self, dataset, cc_times):
        ids = list(dataset.truth["event_id"])
        unlinked, wrong = ids[0], ids[1]
        a, b = cc_times["event_id_1"], cc_times["event_id_2"]
        dt = cc_times[(a != unlinked) & (b != unlinked)].copy()
        bad = (dt["event_id_1"] == wrong) | (dt["event_id_2"] == wrong)
        dt.loc[bad, "dt"] += np.random.default_rng(2).uniform(-3.0, 3.0, bad.sum())
        origins = dataset.catalog.origins
        origins.loc[origins["event_id"] == ids[2], "depth"] = np.nan
        catalog = dataset.catalog.replace(origins=origins)
        out, told = run(grow, dataset, dt, catalog, **WIDE)
        reasons = {
            unlinked: "no usable differential times",
            wrong: "no link to another event within the limits",
        }
        message = told[sw.LocationFailedWarning]
        assert message.startswith("2 event(s) of 12 not relocated (")
        assert all(f"1 with {reason}" in message for reason in reasons.values())
        comments = out.events.set_index("event_id")["comments"]
        for event, reason in reasons.items():
            assert comments[event][-1] == f"GrowClust: not relocated ({reason})"
        assert not any("GrowClust" in str(c) for c in comments.drop(list(reasons)))
        table = grow.relocate_tables(
            locate.events_table(catalog),
            dataset.inventory,
            dataset.model,
            differential_times=dt,
            **WIDE,
        ).set_index("event_id")
        assert table["reason"][ids[2]] == "no usable origin"
        assert ((table["reason"] == "") == table["relocated"]).all()

    def test_all_relocated_is_quiet(self, dataset, cc_times):
        out, told = run(grow, dataset, cc_times, **WIDE)
        assert told == {} and out.events["comments"].map(len).eq(0).all()
