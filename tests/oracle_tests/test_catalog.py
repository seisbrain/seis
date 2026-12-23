"""
`seis.catalog` against other programs, which run in environments of their own
(``tests/catalog/catalog_helpers.py``).

**Completeness and b-values** against SeismoStats 1.0.1
(``SEIS_SEISMOSTATS_PYTHON``). The b-values and the numbers of events agree to
rounding (1e-12). Three results differ by design, each by a known amount (the
reasons are in ``crates/seis-catalog/PORTING.md``), and agree to rounding once
it is taken off:

* the uncertainty: SeismoStats uses Shi and Bolt's formula for continuous
  magnitudes on binned ones too, which is smaller by ``(u / sinh u)^2``,
  ``u = b ln 10 magnitude_bin / 2``;
* the a-value: SeismoStats counts from the centre of the lowest bin, which
  is ``b magnitude_bin / 2`` larger;
* the mean b-value at the few cutoffs where rounding makes SeismoStats sum
  one cutoff more than it divides by: that one is added to seis's mean.

**Declustering** against CLUSTER2000 (links), which
``scripts/build_reference.sh`` builds, and bruces 0.5.0 (windows and nearest
neighbours) with scikit-learn (the threshold) (``SEIS_BRUCES_PYTHON``). Both
take distances on the ellipsoid, up to 0.7 % off those of seis's sphere, and
CLUSTER2000 adds 11 m to the reach of an event that is in no cluster, up to
2.5 % of it at a radius factor of 10. Clusters are compared in the catalogs
where seis finds the same ones with all distances changed by as much.

**The planes of events** against hypo_fault_imaging 0.1.1
(``SEIS_FAULT_IMAGING_PYTHON``), the program of the paper, on its catalog of the
sequence at St. Léonard. Without location errors both give the same planes, to
the 0.02 degrees by which the vertical turns across the sequence, as that
program takes the Earth to be flat. With errors, the random numbers differ, and
results agree within their scatter.

**The planes that events lie on** against FaultNVC 0.2.0
(``SEIS_FAULTNVC_PYTHON``), the program of the paper, on its first example and
on made-up faults. seis returns only planes that are found again in trials, so
each of these is compared with the program's plane with most of its events.
``as_original`` leaves out what seis does otherwise by design with the events
that are far from the others of a group. The program has these on its planes,
which makes them too large; without it, seis's are a part of the program's.

**The ETAS model** against etas 4.1.0 (``SEIS_ETAS_PYTHON``) on its catalog of
California. ``as_original`` leaves out what seis does otherwise by design: the
aftershocks that fall outside the region, a least distance of unrelated events
and wide priors. The original's times of aftershocks are too short, as it takes
their density over all time and not over that of the catalog
(``crates/seis-catalog/PORTING.md``); with that corrected both find the same
parameters, to a small part of their uncertainties. Simulated catalogs have the
same numbers of events, times and distances.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from catalog_helpers import (
    LN10,
    angle,
    bruces,
    cluster2000,
    etas,
    etas_example,
    fault_imaging,
    fault_imaging_release,
    faultnvc,
    faultnvc_release,
    located,
    normal,
    on_fault,
    rounded,
    sample,
    seismostats,
    sequences,
)
from scipy.stats import ks_2samp
from seis._seis import catalog as binding
from shared import (
    BRUCES,
    ETAS,
    FAULT_IMAGING,
    FAULTNVC,
    SEISMOSTATS,
    requires_reference,
)

from seis import catalog
from seis.core.times import epoch_seconds

DAY = 86400.0
#: What is built into CLUSTER2000, but for its radius factor.
CLUSTER2000 = {"taumin": 2 * DAY, "taumax": 10 * DAY, "p1": 0.99, "xk": 0.5}


def cases():
    rng = np.random.default_rng(1)
    # Each bin with a completeness magnitude and a smallest difference that
    # are multiples of it, as SeismoStats expects them.
    bins = {0.0: (1.5, 0.3), 0.01: (1.5, 0.05), 0.1: (1.5, 0.3)}
    bins |= {0.2: (1.6, 0.4), 0.5: (1.5, 0.5)}
    for magnitude_bin, (mc, dmc) in bins.items():
        for b in (0.7, 1.0, 1.4):
            for n in (100, 400, 5000):
                magnitudes = sample(rng, n, b, 1.0 - magnitude_bin / 2)
                if n > 100:  # incomplete below 1.5
                    kept = (magnitudes > 1.5) | (rng.random(n) < 0.5)
                    magnitudes = magnitudes[kept]
                yield {
                    "magnitudes": rounded(magnitudes, magnitude_bin),
                    "magnitude_bin": magnitude_bin,
                    "mc": mc if n > 100 else 1.0,
                    "dmc": dmc,
                }


@pytest.fixture(scope="module")
def results():
    both = list(cases())
    return list(zip(both, seismostats(both), strict=True))


@requires_reference(SEISMOSTATS)
def test_b_value(results):
    for case, other in results:
        m, bin_, b = case["magnitudes"], case["magnitude_bin"], other["b"]
        fit = binding.b_value(m, case["mc"], magnitude_bin=bin_)
        assert fit["n_events"] == other["n"]
        assert fit["b_value"] == pytest.approx(b, rel=1e-12)
        u = b * LN10 * bin_ / 2
        wider = (np.sinh(u) / u) ** 2 if u else 1.0
        assert fit["b_value_uncertainty"] == pytest.approx(
            other["b_std"] * wider, rel=1e-9
        )
        assert fit["a_value"] == pytest.approx(other["a"] - b * bin_ / 2, abs=1e-9)


@requires_reference(SEISMOSTATS)
def test_b_positive(results):
    for case, other in results:
        m, bin_, b = case["magnitudes"], case["magnitude_bin"], other["plus"]
        keywords = {"magnitude_bin": bin_, "min_difference": case["dmc"]}
        if np.isinf(b):  # all differences in one bin: seis refuses
            with pytest.raises(ValueError, match="equal ones"):
                binding.b_positive(m, **keywords)
            continue
        fit = binding.b_positive(m, **keywords)
        assert fit["n_differences"] == other["plus_n"]
        assert fit["b_value"] == pytest.approx(b, rel=1e-9)
        u = b * LN10 * bin_ / 2
        wider = (np.sinh(u) / u) ** 2 if u else 1.0
        assert fit["b_value_uncertainty"] == pytest.approx(
            other["plus_std"] * wider, rel=1e-9
        )


@requires_reference(SEISMOSTATS)
def test_completeness_magnitude(results):
    compared = dict.fromkeys((0.01, 0.1, 0.2), 0)
    for case, other in results:
        m, bin_ = case["magnitudes"], case["magnitude_bin"]
        if not bin_:
            continue
        method = "maximum_curvature"
        result = binding.completeness_magnitude(m, method, magnitude_bin=bin_)
        assert result["completeness_magnitude"] == pytest.approx(other["maxc"])
        if bin_ not in compared:
            continue
        cutoffs, b, mean = (result[k] for k in ("cutoff", "b_value", "mean_b_value"))
        u = b * LN10 * bin_ / 2
        error = result["b_value_uncertainty"] * (u / np.sinh(u)) ** 2
        rows = np.rint((np.array(other["cutoffs"]) - cutoffs[0]) / bin_).astype(int)
        wanted = int(np.ceil(0.5 / bin_ - 1e-9))
        for row, instability in zip(rows, other["instability"], strict=True):
            taken = len(np.arange(cutoffs[row], cutoffs[row] + 0.5, bin_))
            surplus = b[row + wanted : row + taken].sum() / wanted
            if np.isnan(mean[row] + surplus):
                continue  # (the range has the highest bin, which has no b-value)
            theirs = abs(mean[row] + surplus - b[row]) / error[row]
            assert theirs == pytest.approx(instability, rel=1e-6, abs=1e-9)
            compared[bin_] += 1
    assert compared == {0.01: 2002, 0.1: 190, 0.2: 102}


def small_catalog(seed: int) -> pd.DataFrame:
    """Sequences within 60 km and 300 days of 1987, in the units that
    CLUSTER2000 reads, with no two magnitudes the same."""
    rng = np.random.default_rng(seed)
    n, n_main = 60, 25
    of = np.concatenate([np.arange(n_main), rng.integers(0, n_main, n - n_main)])
    after = np.arange(n) >= n_main
    magnitude = 1.5 + rng.permutation(400)[:n] / 100
    # Aftershocks (and foreshocks, one in five) within 5 minutes to 20 days
    # and 14 source radii.
    wait = 5 * 6000 ** rng.random(n) * np.where(rng.random(n) < 0.8, 1, -1)
    size = 0.011 * 10 ** (0.4 * magnitude[of]) * rng.uniform(0, 14, n)
    angle = rng.uniform(0, 2 * np.pi, n)
    minute = rng.uniform(30, 330, n_main)[of] * 1440 + after * wait
    north = rng.uniform(0, 60, n_main)[of] + after * size * np.cos(angle)
    east = rng.uniform(0, 60, n_main)[of] + after * size * np.sin(angle)
    depth = rng.uniform(4, 12, n_main)[of] + after * size * rng.uniform(-0.3, 0.3, n)
    events = pd.DataFrame(
        {
            "event_id": [f"event {i}" for i in range(n)],
            "time": pd.Timestamp("1987-01-01") + pd.to_timedelta(minute.round(), "min"),
            "latitude": ((35 + north / 111) * 6000).round() / 6000,
            "longitude": ((-118 + east / 90) * 6000).round() / 6000,
            "depth": 10 * (100 * np.abs(depth)).round(),
            "magnitude": magnitude.round(2),
        }
    )
    return events.sort_values("time", kind="stable", ignore_index=True)


def stretched(events: pd.DataFrame, factor: float) -> pd.DataFrame:
    """The events with every distance between them ``factor`` times as long."""
    space = ["latitude", "longitude", "depth"]
    middle = events[space].mean()
    return events.assign(**(middle + factor * (events[space] - middle)))


def together(cluster) -> np.ndarray:
    """Whether each two events are of one cluster."""
    cluster = np.asarray(cluster)
    return cluster[:, None] == cluster


@requires_reference("cluster2000x")
@pytest.mark.parametrize("rfact", (3, 10, 20))
def test_links(rfact):
    def links(events):
        found = catalog.decluster(
            {"events": events},
            method="links",
            completeness_magnitude=1.5,
            settings={"rfact": rfact, **CLUSTER2000},
        )
        return together(found["cluster_id"])

    least = 0.99 - 0.25 / rfact
    n_compared = n_linked = 0
    for seed in range(200):
        events = small_catalog(seed)
        ours = links(events)
        if any((links(stretched(events, f)) != ours).any() for f in (least, 1.01)):
            continue
        reference = cluster2000(events, rfact)
        # An event in no cluster has the number 0: a cluster of its own here.
        alone = reference == 0
        reference = np.where(alone, -1 - np.arange(len(events)), reference)
        np.testing.assert_array_equal(together(reference), ours, err_msg=f"{seed}")
        n_compared += 1
        n_linked += np.count_nonzero(~alone)
    assert n_compared >= 60 and n_linked >= 1000


def in_a_window_of(table, larger, j: int) -> bool:
    """Whether event ``j`` is in the window of one of the events ``larger``."""
    i = table.loc[larger]
    days = (table["time"][j] - i["time"]).dt.total_seconds() / DAY
    north = (table["latitude"][j] - i["latitude"]) * 111.19
    east = (table["longitude"][j] - i["longitude"]) * 111.19
    away = np.hypot(north, east * np.cos(np.radians(i["latitude"])))
    m = i["magnitude"]
    near = away <= 10 ** (0.1238 * m + 0.983)
    long = np.where(m < 6.5, 10 ** (0.5409 * m - 0.547), 10 ** (0.032 * m + 2.7389))
    return bool(
        (near & (days >= 0) & (days <= long) & (m > table["magnitude"][j])).any()
    )


@requires_reference(BRUCES)
def test_windows_and_nearest_neighbors():
    n_compared = n_others = 0
    for seed in range(12):
        table, _ = sequences(seed, 200)
        # bruces takes one hemisphere, and not the antimeridian.
        table["latitude"] += 35.0
        table["longitude"] = (table["longitude"] + 60.0) % 360 - 180
        d, b = ((1.6, 1.0), (1.4, 0.8), (2.0, 1.2))[seed % 3]
        reference = bruces(table, d, b)

        def mainshocks(events):
            found = catalog.decluster({"events": events}, method="windows")
            return np.flatnonzero(found["is_mainshock"]).tolist()

        ours = mainshocks(table)
        if all(mainshocks(stretched(table, f)) == ours for f in (0.99, 1.01)):
            theirs = reference["mainshocks"]
            assert set(theirs) <= set(ours), seed
            # bruces gives aftershocks windows too.
            aftershocks = table.index.difference(ours)
            for j in set(ours) - set(theirs):
                assert in_a_window_of(table, aftershocks, j), (seed, j)
                n_others += 1
            n_compared += 1

        settings = {"fractal_dimension": d, "b_value": b}
        found = catalog.decluster({"events": table}, settings=settings)
        assert found.attrs["threshold"] == pytest.approx(
            reference["threshold"], rel=0.02
        )
        time, distance = (
            np.array(reference[k])[1:] for k in ("rescaled_time", "rescaled_distance")
        )
        # Its years are those of the calendar: of 365 or 366 days, not 365.25.
        eta = found["nearest_neighbor_distance"].to_numpy()[1:]
        np.testing.assert_allclose(eta, time * distance, rtol=0.007 * d + 0.003)
        # Few parents differ, where two are at nearly the same distance.
        same = np.abs(found["rescaled_time"].to_numpy()[1:] / time - 1) < 0.003
        assert np.mean(same) > 0.99
        near = found["rescaled_distance"].to_numpy()[1:][same]
        np.testing.assert_allclose(near, distance[same], rtol=0.007 * d)
    assert n_compared >= 6 and n_others <= 3


def flat(latitude, longitude, depth) -> np.ndarray:
    """Metres to the east, to the north and down at the middle of positions on
    WGS84, of shape ``(3, n)``."""
    lat, lon = np.radians(latitude), np.radians(longitude)
    radius = 6378137.0 / np.sqrt(1 - 0.00669437999014 * np.sin(lat) ** 2)
    r = radius - depth
    z = (r - 0.00669437999014 * radius) * np.sin(lat)
    xyz = np.stack([r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), z])
    xyz -= xyz.mean(axis=1, keepdims=True)
    (s, c), (sl, cl) = ((np.sin(x.mean()), np.cos(x.mean())) for x in (lat, lon))
    down = [-c * cl, -c * sl, -s]
    return np.array([[-sl, cl, 0.0], [-s * cl, -s * sl, c], down]) @ xyz


def st_leonard(scale: float) -> tuple[pd.DataFrame, dict]:
    """The paper's catalog with ``scale`` times its location errors, with the
    columns of its program, and as seis reads it."""
    folder = fault_imaging_release() / "data_examples" / "StLeonard"
    events = pd.read_csv(folder / "hypoDD_StLeonard.txt", sep="\t")
    errors = ["EX", "EY", "EZ"]
    # The program rounds the mean error to whole metres.
    mean = events[errors].to_numpy().mean()
    events[errors] *= scale * np.round(mean) / mean
    # The same positions for both, not those of X, Y and Z, which differ by
    # some decimetres.
    events["X"], events["Y"], events["Z"] = flat(
        events["LAT"], events["LON"], 1000.0 * events["DEPTH"]
    )
    table = {
        "event_id": events["ID"].astype(str),
        "time": pd.Timestamp("2015-01-01"),
        "latitude": events["LAT"],
        "longitude": events["LON"],
        "depth": 1000.0 * events["DEPTH"],
        "max_horizontal_uncertainty": events["EY"],
        "min_horizontal_uncertainty": events["EX"],
        "azimuth_max_horizontal_uncertainty": 0.0,
        "depth_uncertainty": events["EZ"],
    }
    return events, {"events": pd.DataFrame(table)}


def both(scale: float, n_samples: int, **keywords):
    """seis's table and the program's normals and fractions."""
    events, source = st_leonard(scale)
    reference = fault_imaging(events, n_mc=n_samples, r_nn=100.0, dt_nn=1e7)
    planes = catalog.event_planes(
        source,
        max_separation=100.0,
        min_events=5,
        n_trials=max(n_samples, 3),
        **keywords,
    )
    return planes, *reference


@requires_reference(FAULT_IMAGING)
def test_planes_of_exact_events():
    exact = {"horizontal_uncertainty": 1e-3, "depth_uncertainty": 1e-3}
    planes, normals, fractions = both(0.0, 1, **exact)
    np.testing.assert_array_equal(planes["plane_fraction"], fractions)
    assert fractions.sum() > 250
    away = angle(normal(planes["strike"].to_numpy(), planes["dip"].to_numpy()), normals)
    assert np.nanmax(away) < 0.02


@requires_reference(FAULT_IMAGING)
def test_planes_within_location_errors():
    planes, normals, fractions = both(1.0, 300)
    difference = np.abs(planes["plane_fraction"] - fractions)
    # (Of 300 samples the fraction has a standard deviation of up to 0.029.)
    assert difference.max() < 5 * 0.029 * np.sqrt(2) and difference.mean() < 0.025
    away = angle(normal(planes["strike"].to_numpy(), planes["dip"].to_numpy()), normals)
    assert np.isfinite(away).sum() > 200
    # The means of two sets of 300 samples: apart by a small part of the cone,
    # which holds 95 % of the samples (0.033 of it is one standard deviation).
    assert np.nanmax(away / planes["normal_uncertainty"]) < 0.2


def compare_with_faultnvc(events: pd.DataFrame, **parameters) -> tuple[int, int]:
    """Compare the planes of seis with those of FaultNVC, and return how many
    seis has, and how many of these have the same events in both."""
    columns = {name: events[name].to_numpy() for name in ("latitude", "longitude")}
    columns["depth"] = events["depth"].to_numpy(dtype=float)
    columns["time"] = epoch_seconds(events["time"])
    errors = "major_error", "minor_error", "error_azimuth", "depth_error"
    columns |= dict.fromkeys(errors, np.zeros(len(events)))
    planes = binding.fault_planes(columns, as_original=True, **parameters)
    own = binding.fault_planes(columns, **parameters)
    plane_of = planes.pop("plane_id")
    del planes["membership"]
    planes = pd.DataFrame(planes)
    distance = parameters["max_separation"]
    metres = flat(*(events[name] for name in ("latitude", "longitude", "depth")))
    places = pd.DataFrame(dict(zip("END", metres / 1000.0, strict=True)))
    parameters |= {"max_separation": distance / 1000.0}
    reference, cluster = faultnvc(places, **parameters)
    reference = reference.set_index("index_cluster")
    same = 0
    for plane in planes.itertuples():
        on = plane_of == plane.Index
        of = np.bincount(cluster[on & (cluster >= 0)]).argmax()
        # An event with links of the same length to two groups is in one of
        # them for the program, by the order of the links, and here in neither.
        more = np.sum(cluster == of) - np.sum(on)
        assert (cluster[on] == of).all() and more <= 1
        if more:
            continue
        same += 1
        other = reference.loc[of]
        away = angle(
            normal(np.array(plane.strike), np.array(plane.dip)),
            np.array([other["n_N"], other["n_E"], -other["n_D"]]),
        )
        # (The vertical turns across the catalog, and the program rounds.)
        assert away < 0.2
        for side in ("length", "width"):
            assert abs(getattr(plane, side) / 1000 - other[side]) < 0.02
    for k in range(len(own["strike"])):
        on = cluster[own["plane_id"] == k]
        assert (on == on[0]).all() and on[0] >= 0
    assert len(reference) >= len(planes)
    return len(planes), same


@requires_reference(FAULTNVC, FAULT_IMAGING)
def test_faults_of_st_leonard():
    """Its two faults, which fewer than 80 % of the trials find."""
    events = st_leonard(1.0)[1]["events"]
    parameters = {"min_events": 10, "max_separation": 1e6, "min_plane_fraction": 0.2}
    # (With 15 the program has the second in two parts, one of just 10 events:
    # two of these have links of the same length as the one between the parts.)
    for n in (20, 30, 50):
        counts = compare_with_faultnvc(events, max_neighbors=n, **parameters)
        assert counts == (2, 1)


@requires_reference(FAULTNVC)
def test_planes_that_events_lie_on():
    points = np.loadtxt(faultnvc_release() / "examples" / "sample1" / "points.txt")
    east, north, down = 1000.0 * points.T
    example = located(np.stack([north, east, -down], axis=1), depth=0.0)
    counts = []
    for parameters, n in (
        ({"max_neighbors": 150, "min_events": 50, "max_separation": 2000.0}, 2),
        ({"max_neighbors": 50, "min_events": 10, "max_separation": 1e6}, 2),
        ({"max_neighbors": 100, "min_events": 10, "max_separation": 2000.0}, 3),
    ):
        counts.append(compare_with_faultnvc(example, **parameters))
        assert counts[-1][0] >= n
    rng = np.random.default_rng(1)
    for _ in range(5):
        faults = [
            on_fault(rng, 150, rng.uniform(0, 360), rng.uniform(20, 90), 500.0)
            + rng.uniform(-800, 800, 3)
            for _ in range(3)
        ]
        noise = rng.uniform(-1500, 1500, (40, 3))
        points = np.concatenate([*faults, noise]) + rng.normal(size=(490, 3)) * 10.0
        counts.append(
            compare_with_faultnvc(
                located(points), max_neighbors=30, min_events=10, max_separation=1e6
            )
        )
    planes, same = np.sum(counts, axis=0)
    assert planes > 15 and same > 0.7 * planes


#: The times that the example of etas explains, and a first guess close to
#: its result: from the example's own, the corrected one ends at the limits of
#: its parameters.
ETAS_WINDOW = "1981-01-01", "2007-01-01"
ETAS_START = {
    "log10_mu": -7.4,
    "log10_k0": -2.5,
    "a": 1.7,
    "log10_c": -3.1,
    "omega": -0.04,
    "log10_tau": 3.7,
    "log10_d": -0.3,
    "gamma": 1.2,
    "rho": 0.55,
}


def in_units_of_seis(fit: dict, days: float) -> dict:
    """The parameters of a fit of etas, which are in days and km."""
    theta = fit["theta"]
    return {
        "background_rate": fit["n_background"] / days,
        "k": fit["k"],
        "alpha": theta["a"] - theta["rho"] * theta["gamma"],
        "c": 10 ** theta["log10_c"] * DAY,
        "p": 1 + theta["omega"],
        "tau": 10 ** theta["log10_tau"] * DAY,
        "d": 10 ** theta["log10_d"] * 1e6,
        "gamma": theta["gamma"],
        "q": 1 + theta["rho"],
        "b_value": fit["beta"] / LN10,
    }


@requires_reference(ETAS)
def test_etas_fit():
    events, region = etas_example()
    start, end = pd.to_datetime(ETAS_WINDOW)
    reference = etas(
        "fit",
        events=events.astype({"time": str}).to_dict("list"),
        corrected=True,
        auxiliary_start="1971-01-01",
        timewindow_start=str(start),
        timewindow_end=str(end),
        mc=3.6,
        delta_m=0.1,
        shape_coords=region.tolist(),
        theta_0=ETAS_START,
    )
    events = events[events["time"].between("1971-01-01", end)]
    columns = [epoch_seconds(events["time"])]
    columns += [events[x].to_numpy() for x in ("latitude", "longitude", "magnitude")]
    window = {"start": float(epoch_seconds(start)), "end": float(epoch_seconds(end))}
    found = binding.fit_etas(*columns, 3.6, region.tolist(), as_original=True, **window)
    parameters = {name: (value, sd) for name, value, sd, *_ in found["parameters"]}
    for name, value in in_units_of_seis(reference, (end - start).days).items():
        assert abs(parameters[name][0] - value) < 0.03 * parameters[name][1], name
    ids = events["event_id"].to_numpy()[found["event"]]
    for name in ("background_probability", "n_aftershocks", "expected_aftershocks"):
        ours = pd.Series(found[name], ids).dropna()
        theirs = pd.Series(reference[name])
        theirs.index = theirs.index.astype(ours.index.dtype)
        assert len(ours) == len(theirs) and len(ours) > 2000
        np.testing.assert_allclose(ours, theirs[ours.index], rtol=1e-3, atol=1e-3)


@requires_reference(ETAS)
def test_etas_simulations():
    """The numbers of events of catalogs, and the times and distances of the
    aftershocks from their parents, by the size of the parent's zone (those of
    one large event are all long, and so not independent). The region is at
    the equator, as the original's background is uniform in degrees, and the
    magnitudes have no bins, with which it takes the zones too small."""
    model = {
        "background_rate": 0.3,
        "k": 0.2,
        "alpha": 1.4,
        "c": 600.0,
        "p": 1.1,
        "tau": 1e8,
        "d": 1e6,
        "gamma": 1.1,
        "q": 1.7,
        "b_value": 1.0,
        "reference_magnitude": 2.95,
    }
    region = [(-1, 10), (-1, 14), (3, 14), (3, 10)]
    start, end, n = "2000-01-01", "2004-01-01", 100
    c, tau, rho = model["c"] / DAY, model["tau"] / DAY, model["q"] - 1
    days = np.logspace(-9, 5, 1_000_001)
    decay = (days + c) ** -model["p"] * np.exp(-days / tau)
    k0 = model["k"] * rho / np.pi / np.trapezoid(decay, days)
    theirs = etas(
        "simulate",
        region=region,
        start=start,
        end=end,
        n=n,
        rate=model["background_rate"],
        beta=LN10,
        mc=2.95,
        delta_m=0,
        parameters={
            "log10_k0": np.log10(k0),
            "a": model["alpha"] + rho * model["gamma"],
            "log10_c": np.log10(c),
            "omega": model["p"] - 1,
            "log10_tau": np.log10(tau),
            "log10_d": 0.0,
            "gamma": model["gamma"],
            "rho": rho,
        },
    )
    ours = []
    for seed in range(n):
        tables, parents = catalog.simulate_etas(model, region, start, end, seed=seed)
        rows = tables.origins.set_index("event_id")
        rows["magnitude"] = tables.magnitudes["mag"].to_numpy()
        own = parents.dropna(subset="parent_event_id")
        after, before = rows.loc[own["event_id"]], rows.loc[own["parent_event_id"]]
        delays = after["time"].to_numpy() - before["time"].to_numpy()
        names = "latitude", "longitude", "magnitude"
        ours.append(
            {
                "n": len(rows),
                "n_background": parents["is_background"].sum(),
                "days": delays / np.timedelta64(1, "D"),
                "places": [x[k].to_numpy() for x in (after, before) for k in names],
                "magnitude": rows["magnitude"].to_numpy(),
            }
        )
    for name in ("n", "n_background"):
        a, b = (np.array([x[name] for x in every], float) for every in (ours, theirs))
        error = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / n)
        assert abs(a.mean() - b.mean()) < 3 * error, name

    def distance(every):
        lat, lon, _, lat0, lon0, m = np.concatenate([x["places"] for x in every], 1)
        return np.hypot(lat - lat0, lon - lon0) * np.exp(-model["gamma"] / 2 * m)

    pairs = [(distance(ours), distance(theirs))]
    for name in ("days", "magnitude"):
        pairs.append([np.concatenate([x[name] for x in y]) for y in (ours, theirs)])
    for one, other in pairs:
        assert min(len(one), len(other)) > 10_000
        assert ks_2samp(one, other).pvalue > 0.001
