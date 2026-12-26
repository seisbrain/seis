"""
What the relocation programs say of data that give a wrong result which looks
good: groups that nothing links, events that are left where they were.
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

#: GrowClust's limits for starting locations some 2 km off.
WIDE = dict(settings=dict(hshiftmax=10e3, vshiftmax=10e3, distmax=20e3, distmax2=20e3))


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
    """The relocated catalog, and the warnings by class (one of each)."""
    catalog = dataset.catalog if catalog is None else catalog
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = program.relocate(
            catalog, dataset.inventory, dataset.model, differential_times=dt, **kw
        ).catalog
    told = {w.category: str(w.message) for w in caught}
    assert len(told) == len(caught)
    return out, told


def schedule(cc: float, ct: float) -> pd.DataFrame:
    """One set of iterations without cutoffs, with a weight for each kind."""
    return hdd.SCHEDULE.iloc[:1].assign(
        weight_cc_p=cc, weight_cc_s=cc, weight_ct_p=ct, weight_ct_s=ct
    )


class TestUnlinkedGroups:
    @pytest.fixture(scope="class")
    def apart(self, dataset, cc_times):
        """The times within the first five events and within the others."""
        first = set(dataset.truth["event_id"][:5])
        a, b = (cc_times[f"event_id_{k}"].isin(first) for k in (1, 2))
        return cc_times[a == b]

    def test_groups_relocated_as_one_are_told(self, dataset, apart, cc_times):
        """Catalog times between the groups link them, and count in the last
        iteration only where the schedule gives them a weight."""
        between = cc_times.drop(apart.index).assign(kind="ct", cc=np.nan)
        dt = pd.concat([apart, between], ignore_index=True)
        out, told = run(hdd, dataset, dt, schedule=schedule(cc=1, ct=0))
        assert out.origins.query("preferred")["cluster"].nunique() == 1
        message = told[sw.PoorFitWarning]
        assert message.startswith("5 event(s) that no differential time links")
        assert message.endswith(": " + ", ".join(dataset.truth["event_id"][:5]))
        _, told = run(hdd, dataset, dt, schedule=schedule(cc=1, ct=1))
        assert sw.PoorFitWarning not in told

    def test_a_negative_type_weight_links(self, dataset, cc_times):
        """Sets without a cutoff use it with its size, as with 1."""
        out, told = zip(
            *(
                run(hdd, dataset, cc_times, schedule=schedule(cc=w, ct=0))
                for w in (1, -1)
            ),
            strict=True,
        )
        assert sw.PoorFitWarning not in told[0] | told[1]
        depth = [o.origins.query("preferred")["depth"].to_numpy() for o in out]
        np.testing.assert_allclose(*depth, rtol=1e-12)  # (rounding)

    def test_the_only_link_of_a_group_leaves(self):
        """A pick 1 s early puts a shallow event above the surface at once, and it is
        left out. The three events that it alone linked to the others are named; in a
        run without it they are a cluster of their own."""
        ds = examples.make_synthetic(
            n_events=12, depth_min=300.0, depth_max=12000.0, seed=3
        )
        ids = list(ds.truth["event_id"])
        link, hanging = ids[8], ids[:3]
        dt = locate.catalog_differential_times(ds.catalog, max_separation=50e3)
        side = (dt["event_id_2"] == link).astype(int) - (dt["event_id_1"] == link)
        dt["dt"] += np.random.default_rng(0).normal(0, 0.01, len(dt))
        dt["dt"] += side.where(dt["station"] == "S012", 0)
        a, b = (dt[f"event_id_{k}"].isin(hanging) for k in (1, 2))
        out, told = run(hdd, ds, dt[(a == b) | (side != 0)])
        assert out.origins.query("preferred")["cluster"].nunique() == 1
        gone = f"1 event(s) not relocated: {link} (relocated above the surface)"
        assert told[sw.LocationFailedWarning].endswith(gone)
        message = told[sw.PoorFitWarning]
        assert message.startswith("3 event(s) that no differential time links")
        assert message.endswith(": " + ", ".join(hanging))
        out, told = run(hdd, ds, dt[(a == b) & (side == 0)])
        assert out.origins.query("preferred")["cluster"].nunique() == 2
        assert sw.PoorFitWarning not in told

    def test_many_groups_have_one_warning(self, dataset, cc_times):
        """Pairs of events: all but one pair hang loose."""
        rank = pd.Series(range(12), index=dataset.truth["event_id"])
        a, b = (cc_times[f"event_id_{k}"].map(rank) // 2 for k in (1, 2))
        kind = np.where(a == b, "cc", "ct")
        dt = cc_times.assign(kind=kind)
        _, told = run(hdd, dataset, dt, schedule=schedule(cc=1, ct=0))
        message = told[sw.PoorFitWarning]
        assert message.startswith("10 event(s)")
        named = rank[message.rsplit(": ", 1)[1].split(", ")]  # (five whole pairs)
        assert (named // 2).value_counts().tolist() == [2] * 5

    def test_groups_kept_apart_are_quiet(self, dataset, apart, cc_times):
        for dt, clusters in ((cc_times, 1), (apart, 2)):
            out, told = run(hdd, dataset, dt)
            assert sw.PoorFitWarning not in told
            assert out.origins.query("preferred")["cluster"].nunique() == clusters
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
            wrong: "no link to another event within the limits distmax=20000 m, "
            "hshiftmax=10000 m, vshiftmax=10000 m, max_rms=0.2 s and min_obs=0",
        }
        message = told[sw.LocationFailedWarning]
        assert message.startswith("2 event(s) of 12 not relocated (")
        assert all(f"1 with {reason}" in message for reason in reasons.values())
        comments = out.events.set_index("event_id")["comments"]
        for event, reason in reasons.items():
            assert comments[event][-1] == f"GrowClust: not relocated ({reason})"
        assert not any("GrowClust" in str(c) for c in comments.drop(list(reasons)))

    def test_all_relocated_is_quiet(self, dataset, cc_times):
        out, told = run(grow, dataset, cc_times, **WIDE)
        assert told == {} and out.events["comments"].map(len).eq(0).all()
