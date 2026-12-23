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
