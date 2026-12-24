"""`seis.source.satsi.stress_field`: the groups and cells, the damping, the
uncertainties against known stresses, and its binding."""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import pytest
from satsi_helpers import (
    SatsiDraws,
    apart,
    chain,
    directions,
    field,
    labels,
    mechanisms,
    tables,
    turned,
)
from satsi_helpers import stress as stress_of
from seis._seis import satsi as _satsi
from shared import run_fuzz, run_with_threads

import seis.source.satsi as satsi
from seis import core
from seis.warnings import EventSkippedWarning, PoorFitWarning

NAMES = ("s1", "s2", "s3")
VALUES = [
    "n_mechanisms",
    *(f"tensor_{k}" for k in ("rr", "tt", "pp", "rt", "rp", "tp")),
    *(f"{s}_{k}" for s in NAMES for k in ("azimuth", "plunge", "uncertainty")),
    "shmax_azimuth",
    "shmax_uncertainty",
    "phi",
    "phi_uncertainty",
    "misfit_angle",
    "condition_number",
    "plane_spread",
]
#: metres of a degree of latitude
DEGREE = np.radians(6_371_000.0)


def located(planes, *, latitude=0.0, longitude=0.0, depth=5e3, time="2024-01-01"):
    """`tables()` with an origin for each event."""
    given = tables(*planes)
    ids = given.events["event_id"]
    origins = pd.DataFrame(
        {
            "event_id": ids,
            "resource_id": [f"origin/{i}" for i in range(len(ids))],
            "time": pd.to_datetime(time),
            "latitude": latitude,
            "longitude": longitude,
            "depth": depth,
        }
    )
    return core.EventTables(
        events=given.events, origins=origins, focal_mechanisms=given.focal_mechanisms
    )


def axes_of(stress) -> np.ndarray:
    """S1, S2 and S3 of each row, as unit vectors."""
    return np.stack(
        [directions(stress[f"{s}_azimuth"], stress[f"{s}_plunge"]) for s in NAMES], 1
    )


def cones(stress) -> np.ndarray:
    return stress[[f"{s}_uncertainty" for s in NAMES]].to_numpy()


def test_groups_of_ones_own():
    """Labels of any kind; the tables, and each group as it is alone."""
    _, planes, group = field([30, 40, 50], 20)
    names = np.array(["north", "middle", "south"], dtype=object)
    given = pd.Series(names[group], index=[f"event/{i}" for i in range(120)])
    catalog = tables(*planes)
    out = satsi.stress_field(catalog, groups=given, n_bootstrap=0)
    stress, chosen, trade_off = out
    assert list(stress) == ["group", *VALUES]
    assert stress["group"].tolist() == names.tolist()
    assert stress["n_mechanisms"].tolist() == [30, 40, 50]
    assert np.isnan(stress.attrs["damping"]) and trade_off.empty
    assert stress.attrs["confidence_level"] == 95
    _, alone = satsi.stress_tensor(catalog)
    assert list(chosen) == [*list(alone)[:2], "group", *list(alone)[2:]]
    assert chosen["group"].tolist() == given.tolist()
    for g, row in stress.iterrows():
        *mine, _ = (x[group == g] for x in (*planes, group))
        want = stress_of(*mine, n_bootstrap=0)
        for name in ("s1_azimuth", "s3_plunge", "phi", "misfit_angle"):
            assert row[name] == want[name]
        np.testing.assert_array_equal(row[VALUES[1:7]].to_numpy(float), want["tensor"])
    # numbers and tuples are labels too, in the order in which they come
    pairs = {k: (int(g), "x") for k, g in labels(group).items()}
    again, _, _ = satsi.stress_field(catalog, groups=pairs, n_bootstrap=0)
    assert again["group"].tolist() == [(0, "x"), (1, "x"), (2, "x")]
    pd.testing.assert_frame_equal(again[VALUES], stress[VALUES])


def test_event_ids_that_are_numbers():
    """The event tables have them as text, so ``groups`` may name them as in
    the DataFrame that the tables come from."""
    _, (strike, dip, rake), group = field([20, 20], 10)
    ids = np.arange(100, 140)
    planes = {"event_id": ids, "strike_1": strike, "dip_1": dip, "rake_1": rake}
    given = {"focal_mechanisms": pd.DataFrame(planes)}
    for groups in (pd.Series(group, ids), dict(zip(ids, group, strict=True))):
        stress, _, _ = satsi.stress_field(given, groups=groups, n_bootstrap=0)
        assert stress["n_mechanisms"].tolist() == [20, 20]


def test_columns_of_other_names():
    """The message has the names that the columns must have."""
    planes = pd.DataFrame(field([20], 0)[1], ["strike", "dip", "rake"]).T
    given = {"focal_mechanisms": planes.assign(event_id=np.arange(20).astype(str))}
    wanted = "strike_1, dip_1 and rake_1 in the table focal_mechanisms"
    for call in (satsi.stress_tensor, lambda x: satsi.stress_field(x, groups={"0": 1})):
        with (
            pytest.warns(EventSkippedWarning, match=wanted),
            pytest.raises(ValueError, match=f"no event has the nodal .*{wanted}"),
        ):
            call(given)


def test_labels_keep_their_kind():
    """Large integers beside a float stay apart, which as floats they would
    not; integers alone are a column of integers."""
    _, planes, group = field([30, 30, 30], 0)
    options = dict(n_bootstrap=0)
    names = np.array([2**60 + 1, 2**60 + 2, 0.5], dtype=object)
    stress, chosen, _ = satsi.stress_field(
        tables(*planes), groups=labels(names[group]), **options
    )
    assert stress["group"].tolist() == names.tolist()
    assert chosen["group"].tolist() == names[group].tolist()
    stress, _, _ = satsi.stress_field(tables(*planes), groups=labels(group), **options)
    assert stress["group"].dtype == np.int64


def test_the_order_of_the_events_changes_nothing():
    """The stresses of a catalog and of the same one backwards, with one
    damping; in a grid that goes around the globe the cells too."""

    def both(catalog, **options):
        back = catalog.replace(events=catalog.events[::-1])
        for given in (catalog, back):
            stress, _, _ = satsi.stress_field(given, n_bootstrap=0, **options)
            yield stress.set_index("group").sort_index()

    _, planes, group = field([15] * 8, 10)
    options = dict(groups=labels(group), neighbors=chain(8), damping=1.0)
    one, other = both(tables(*planes), **options)
    pd.testing.assert_frame_equal(one, other, rtol=1e-6)
    _, planes, group = field([10] * 3, 30)
    catalog = located(planes, longitude=np.array([0.0, 120.0, -120.0])[group])
    one, other = both(catalog, horizontal_spacing=1e7, damping=1.0)
    pd.testing.assert_frame_equal(one, other, rtol=1e-6)


def test_neighbours_and_the_damping():
    truth, planes, group = field([15] * 8, 10)
    catalog, given = tables(*planes), labels(group)
    options = dict(groups=given, neighbors=chain(8), n_bootstrap=100)
    stress, _, trade_off = satsi.stress_field(catalog, **options)
    names = ["damping", "misfit", "roughness", "prediction_misfit", "is_chosen"]
    assert list(trade_off) == names
    best = trade_off["prediction_misfit"].idxmin()
    assert trade_off["is_chosen"].tolist() == [k == best for k in trade_off.index]
    assert stress.attrs["damping"] == trade_off["damping"][best]
    assert trade_off["roughness"].is_monotonic_decreasing
    assert trade_off["misfit"].is_monotonic_increasing
    alone, _, none = satsi.stress_field(catalog, **options, damping=0.0)
    assert none.empty and alone.attrs["damping"] == 0
    errors = [apart(axes_of(x), truth)[:, 0].mean() for x in (stress, alone)]
    assert errors[0] < 0.8 * errors[1]
    # the damping that was chosen, given: the same, and one row
    same, _, one = satsi.stress_field(
        catalog, **options, damping=stress.attrs["damping"]
    )
    pd.testing.assert_frame_equal(same, stress)
    assert len(one) == 1 and one["is_chosen"].all()
    np.testing.assert_array_equal(one[names[1:4]], trade_off.loc[[best], names[1:4]])
    # another seed draws other samples
    other, _, _ = satsi.stress_field(catalog, **options, damping=4.0, seed=1)
    first, _, _ = satsi.stress_field(catalog, **options, damping=4.0)
    assert (other["s1_uncertainty"] != first["s1_uncertainty"]).all()


def test_the_cells_of_a_grid():
    """Events at known places: each is in the cell that it is written beside,
    and the empty cells of the grid have no row."""
    n = 60
    _, planes, _ = field([n], 0)
    rng = np.random.default_rng(3)
    # 25 km from north to south and 9 km from west to east, at 60 degrees
    north, east = rng.uniform(-12.5e3, 12.5e3, n), rng.uniform(-4.5e3, 4.5e3, n)
    north[:2], east[:2] = [-12.5e3, 12.5e3], [-4.5e3, 4.5e3]
    depth, day = rng.uniform(0, 20e3, n), rng.uniform(0, 10, n)
    time = pd.Timestamp("2024-01-01") + pd.to_timedelta(day, "D")
    catalog = located(
        planes,
        latitude=60 + north / DEGREE,
        longitude=179.99 + 2 * east / DEGREE,  # (across 180 degrees)
        depth=depth,
        time=time,
    )
    stress, chosen, _ = satsi.stress_field(
        catalog,
        horizontal_spacing=10e3,
        depth_breaks=[8e3, 15e3],
        time_breaks=["2024-01-04"],
        n_bootstrap=0,
    )
    places = ["latitude", "longitude", "min_depth", "max_depth"]
    assert list(stress) == ["group", *places, "start_time", "end_time", *VALUES]
    assert 6 < len(stress) <= 3 * 3 * 2 and stress["group"].is_monotonic_increasing
    assert stress["n_mechanisms"].sum() == n
    row = stress.set_index("group").loc[chosen["group"]].reset_index()
    middle = (row["latitude"] - 60) * DEGREE
    np.testing.assert_allclose(np.unique(middle), [-10e3, 0, 10e3], atol=1)
    assert (np.abs(middle - north) <= 5e3 + 1).all()
    np.testing.assert_allclose(row["longitude"], 179.99, atol=1e-6)
    assert row["min_depth"].isin([-np.inf, 8e3, 15e3]).all()
    assert ((row["min_depth"] <= depth) & (depth < row["max_depth"])).all()
    early = (time < pd.Timestamp("2024-01-04")).tolist()
    assert row["start_time"].isna().tolist() == early
    assert row["end_time"].notna().tolist() == early
    assert (row["end_time"].dropna() == pd.Timestamp("2024-01-04")).all()


def test_a_grid_is_groups_with_its_neighbours():
    """A square of four cells with one of them empty, and the same groups by
    their labels."""
    _, planes, group = field([20, 20, 0, 20], 15)
    north, east = np.array([0, 0, 1, 1])[group], np.array([0, 1, 0, 1])[group]
    place = dict(latitude=10e3 * north / DEGREE, longitude=10e3 * east / DEGREE)
    catalog = located(planes, **place)
    options = dict(damping=3.0, n_bootstrap=0)
    # (cells of 7 km: two of them hold 10 km)
    grid, chosen, _ = satsi.stress_field(catalog, horizontal_spacing=7e3, **options)
    assert grid["group"].tolist() == [0, 1, 3]
    assert chosen["group"].tolist() == group.tolist()
    pairs = [(0, 1), (2, 3), (0, 2), (1, 3)]
    own, _, _ = satsi.stress_field(
        catalog, groups=labels(group), neighbors=pairs, **options
    )
    pd.testing.assert_frame_equal(grid[VALUES], own[VALUES])
    # without the empty cell the ties are others
    own, _, _ = satsi.stress_field(
        catalog, groups=labels(group), neighbors=[(0, 1), (1, 3)], **options
    )
    assert (grid["phi"] - own["phi"]).abs().max() > 1e-4


@pytest.mark.parametrize("turn", [0.0, 20.0])
def test_a_change_with_time(turn):
    """SHmax turns everywhere at a time between two periods of 100 mechanisms:
    the change and its uncertainty."""
    rng = np.random.default_rng(4)
    axes = turned(directions([0.0, 0.0, 90.0], [0.0, 90.0, 0.0]), 20.0)
    periods = [mechanisms(rng, turned(axes, a), 0.5, 100)[:3] for a in (0.0, turn)]
    planes = np.concatenate(periods, axis=1)
    north, east = rng.uniform(-20e3, 20e3, (2, 200)) / DEGREE
    time = np.repeat(pd.to_datetime(["2024-01-01", "2024-03-01"]), 100)
    catalog = located(planes, latitude=north, longitude=east, time=time)

    def changes(**kwargs):
        stress, _, _ = satsi.stress_field(
            catalog, time_breaks=["2024-02-01"], n_bootstrap=200, **kwargs
        )
        stress["late"] = stress["start_time"].notna()
        places = [k for k in ("latitude", "longitude") if k in stress]
        stress["place"] = stress.groupby(places).ngroup() if places else 0
        shmax = ["shmax_azimuth", "shmax_uncertainty"]
        both = stress.pivot(index="place", columns="late", values=shmax).dropna()
        azimuth, uncertainty = (both[name] for name in shmax)
        change = (azimuth[True] - azimuth[False] + 90) % 180 - 90
        return change, np.hypot(uncertainty[True], uncertainty[False])

    grid = dict(horizontal_spacing=10e3)
    for kwargs in (grid, {}):  # cells, and the region as a whole
        change, uncertainty = changes(**kwargs)
        assert (np.abs(change - turn) <= uncertainty).mean() >= 0.95
        assert (np.abs(change) > uncertainty).mean() == (turn > 0)


def test_events_that_are_left_out():
    _, planes, group = field([20, 20], 10)
    given = labels(group)
    del given["event/3"]
    given["event/5"] = None
    given["event/none"] = 7
    with pytest.warns(EventSkippedWarning, match="2 event.*a label.*event/3, event/5"):
        stress, chosen, _ = satsi.stress_field(
            tables(*planes), groups=given, neighbors=[(0, 1)], n_bootstrap=0
        )
    assert stress["group"].tolist() == [0, 1] and len(chosen) == 38
    latitude = np.where(np.arange(40) == 4, np.nan, 0.0)
    catalog = located(planes, latitude=latitude)
    with pytest.warns(EventSkippedWarning, match="1 event.*latitude, longitude.*/4"):
        stress, _, _ = satsi.stress_field(catalog, horizontal_spacing=1e3)
    assert stress["n_mechanisms"].tolist() == [39]


@pytest.mark.parametrize("kind", ["obspy", "pydantic"])
def test_catalogs_give_the_same(kind):
    _, planes, group = field([20, 20], 10)
    given = located(planes, latitude=0.1 * group)
    convert = {"obspy": core.to_catalog, "pydantic": core.to_pydantic}[kind]
    options = dict(horizontal_spacing=9e3, n_bootstrap=0)
    want = satsi.stress_field(given, **options)
    got = satsi.stress_field(convert(given), **options)
    pd.testing.assert_frame_equal(got[0], want[0], rtol=1e-6)
    pd.testing.assert_frame_equal(got[2], want[2], rtol=1e-6)


def test_groups_without_a_stress():
    """Two mechanisms determine none alone, but do beside a neighbour."""
    _, planes, group = field([40, 2, 2], 0)
    given = np.array(["many", "beside", "alone"], dtype=object)[group]
    stress, chosen, _ = satsi.stress_field(
        tables(*planes), groups=labels(given), neighbors=[("many", "beside")]
    )
    values = stress[VALUES[1:-2]].isna()
    assert values.all(axis=1).tolist() == [False, False, True]
    assert values.any(axis=1).tolist() == [False, False, True]
    assert chosen["misfit_angle"].isna().tolist() == [False] * 42 + [True] * 2
    assert cones(stress)[1, 0] > cones(stress)[0, 0]
    _, planes, group = field([2, 2], 0)
    with pytest.warns(PoorFitWarning, match="2 group.*no stress, and none with one: "):
        satsi.stress_field(tables(*planes), groups=labels(group))


def test_groups_that_are_too_alike():
    """Two groups on one fault and a varied one. A warning names a group on the
    fault, but not where neighbours with other faults hold it."""
    fault = np.array([0.6, 0.48, 0.64])
    _, planes, group = field([40] * 3, 0, noise=5.0, normals={0: fault, 1: fault})
    names = np.array(["fault", "beside", "varied"], dtype=object)

    def run(*neighbors, **options):
        satsi.stress_field(
            tables(*planes),
            groups=labels(names[group]),
            neighbors=neighbors,
            n_bootstrap=0,
            **options,
        )

    beside, varied = ("fault", "beside"), ("beside", "varied")
    both = r"^2 group.* need events on other faults.* above 2.8\): fault, beside$"
    for pairs, options in (
        ([], {}),
        ([beside], {}),
        ([beside, varied], {"damping": 0.0}),
    ):
        with pytest.warns(PoorFitWarning, match=both):
            run(*pairs, **options)
    with pytest.warns(PoorFitWarning, match="^1 group.*: fault$"):
        run(varied)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(beside, varied)


def test_too_many_mechanisms_on_one_plane():
    """Mechanisms whose rounding would decide the stress are an error with the
    label of their group."""
    planes = [(90.0, 22.5, 30.0), (120.0, 67.5, 150.0), (330.0, 45.0, 150.0)] * 5
    planes += [(80.0, 70.0, -60.0)] * 30_000
    strike, dip, rake = np.array(planes).T
    ids = [f"event {i}" for i in range(len(planes))]
    catalog = {
        "events": pd.DataFrame({"event_id": ids}),
        "focal_mechanisms": pd.DataFrame(
            {"event_id": ids, "strike_1": strike, "dip_1": dip, "rake_1": rake}
        ),
    }
    groups = dict(zip(ids, ["varied"] * 15 + ["fault"] * 30_000, strict=True))
    with pytest.raises(ValueError, match=r"^group fault: too many of its mechanisms"):
        satsi.stress_field(
            catalog,
            groups=groups,
            neighbors=[("varied", "fault")],
            fault_plane_probability=1.0,
            n_bootstrap=0,
        )


def test_mechanisms_that_are_alike():
    """One orientation of the faults in one of three groups. Beside groups with
    varied faults, the cones are wide in that group, and hold."""
    held, wider = [], []
    options = dict(n_bootstrap=200)
    for seed in range(30):
        normal = np.random.default_rng(100 + seed).normal(size=3)
        truth, planes, group = field(
            [40] * 3, 15, seed=seed, normals={1: normal / np.linalg.norm(normal)}
        )
        stress, _, _ = satsi.stress_field(
            tables(*planes), groups=labels(group), neighbors=chain(3), **options
        )
        held.append(apart(axes_of(stress), truth) <= cones(stress))
        wider.append(cones(stress)[1] / cones(stress)[[0, 2]].mean(axis=0))
    assert np.mean(held, axis=0)[1].min() >= 0.9
    assert np.median(wider) > 1.3


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "give either a grid"),
        (dict(depth_breaks=[1.0], groups={}), "give either a grid"),
        (dict(depth_breaks=[1.0], neighbors=[]), "give either a grid"),
        (dict(horizontal_spacing=0.0), "horizontal_spacing: must be finite"),
        (dict(horizontal_spacing=1e-3), "at most 100000 can be"),
        (dict(horizontal_spacing=150.0, depth_breaks=range(99)), "at most 100000"),
        (dict(depth_breaks=[2.0, 1.0]), "depth_breaks: must be increasing"),
        (dict(depth_breaks=[np.nan]), "depth_breaks: must be increasing"),
        (dict(depth_breaks=5.0), "depth_breaks: must be increasing"),
        (dict(time_breaks=["2024-01-02", "2024-01-01"]), "time_breaks: must be"),
        (dict(groups=labels([1, 1, 2]), damping=1.0), "damping: has no effect"),
        (dict(time_breaks=["2024-01-02"], damping=1.0), "damping: has no effect"),
        (dict(groups={"event/9": 1}), "no event with a focal mechanism has a label"),
        (dict(groups=pd.Series([1, 2], index=["a", "a"])), "more than once"),
        (dict(groups=labels([1, 1, 2]), neighbors=[(1, 2, 3)]), "pairs of labels"),
        (dict(groups=labels([1, 1, 2]), neighbors=[("1", "2")]), "no label is one"),
        (dict(groups=labels([1, 1, 2]), neighbors=[(1, "2")]), "'2' is no label in"),
        (dict(groups=labels([1, 1, 2]), neighbors=[], damping=2.0), "damping: has no"),
        (dict(horizontal_spacing=1e7, damping=2.0), "damping: has no effect"),
        (dict(groups=labels([1, 1, 2]), neighbors=[(1, 1)]), "two different groups"),
        (dict(depth_breaks=[], damping=-1.0), "damping"),
        (dict(depth_breaks=[], confidence_level=0.0), "confidence_level"),
    ],
)
def test_bad_parameters(kwargs, match):
    _, planes, _ = field([3], 0)
    catalog = located(planes, latitude=[0.0, 0.1, 0.2], longitude=[0.0, 0.2, 0.1])
    with pytest.raises(ValueError, match=match):
        satsi.stress_field(catalog, **kwargs)


def test_a_neighbour_that_lost_its_mechanisms():
    """A label of ``groups`` whose events have no mechanism is no wrong one."""
    _, planes, _ = field([3, 3], 0)
    catalog = tables(*planes)
    given = labels([1, 1, 1, 2, 2, 2])
    given["event/other"] = 3
    pairs = [(1, 2), (2, 3)]
    stress, _, _ = satsi.stress_field(
        catalog, groups=given, neighbors=pairs, n_bootstrap=0
    )
    assert stress["group"].tolist() == [1, 2]


def test_an_event_needs_an_origin():
    _, planes, _ = field([3], 0)
    with pytest.raises(ValueError, match=r"no event with .* an origin with depth"):
        satsi.stress_field(tables(*planes), depth_breaks=[1e3])


# the binding


def arrays(sizes=(20, 20, 20), **kwargs):
    _, planes, group = field(sizes, 10, **kwargs)
    pairs = np.array(chain(len(sizes)), dtype=np.int64).reshape(-1, 2)
    return [*planes, group.astype(np.int64), len(sizes), pairs]


def test_inputs_reach_rust_without_copies():
    given = arrays()
    out = _satsi.stress_field(*given, n_bootstrap=5, _debug_input_addresses=True)
    names = ("strike", "dip", "rake", "group", None, "neighbors")
    want = {k: v.ctypes.data for k, v in zip(names, given, strict=True) if k}
    assert out["_input_addresses"] == want
    columns = [*out["stress"].values(), *out["planes"].values()]
    columns += out["trade_off"].values()
    assert all(a.flags.owndata is False and a.base is not None for a in columns)


class FieldDraws(SatsiDraws):
    def groups(self, shape, n_groups):
        n = int(np.prod(shape))
        values = [self.integer(0, max(n_groups - 1, 0)) for _ in range(n)]
        if n and self.integer(0, 9) == 0:
            values[0] = self.choice([-1, n_groups, 2**62])
        return np.array(values, dtype=np.int64).reshape(shape)


def build(d: FieldDraws):
    n, n_groups = d.integer(0, 12), d.integer(0, 5)
    planes = [d.column(n, -360, 360), d.column(n, 0, 90), d.column(n, -180, 180)]
    pairs = d.groups((d.integer(0, 4), 2), n_groups)
    # (an error where no two groups are connected)
    values = [0.0, 5e-324, 1e-3, 1.0, 1e6, 1.7e308]
    damping = d.choice(values) if len(pairs) and d.integer(0, 1) else None
    given = [*planes, d.groups((n,), n_groups), n_groups, pairs, damping]
    return given, dict(n_bootstrap=d.integer(0, 8), choose_planes=d.integer(0, 1) == 1)


def check(case):
    given, kwargs = case
    out = _satsi.stress_field(*given, **kwargs)
    stress = pd.DataFrame(out["stress"])
    assert stress["group"].tolist() == sorted(set(given[3].tolist()))
    found = stress["phi"].notna()
    assert (stress.loc[found, "phi"].between(0, 1)).all()
    assert np.isfinite(stress.loc[found, "tensor_rr"]).all()
    assert stress.loc[~found, "tensor_rr"].isna().all()
    return True


@pytest.mark.parametrize("sampled", [False, True])
def test_fuzz_never_crashes(sampled):
    """Any mechanisms, groups and neighbours give a result or a ValueError."""
    run_fuzz(
        build, check, (0.2, 0.8), sampled=sampled, max_examples=200, draws=FieldDraws
    )


SCRIPT = """
import pickle, sys
from seis._seis import satsi
from test_satsi_field import arrays
out = satsi.stress_field(*arrays((30, 0, 10, 25)), choose_planes=True, seed=3)
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    one, _ = run_with_threads(SCRIPT, path=[here, os.path.dirname(here)])
    assert one["stress"]["group"].tolist() == [0, 2, 3]
