"""The rewrite against the original GrowClust (``seis.test.reference.growclust``).

Both run on the same catalog, stations, differential times and model. The
reference writes its inputs as text, in full but for origin times (to
0.1 ms), so the test data are rounded to that digit first. Their
latitudes (to 1e-6 degrees), depths (to 0.1 m), dt (to 0.01 ms) and cc
(to 1e-4) are rounded too, as the reference wrote them before. The
original computes in single precision and prints locations to 1e-5
degrees, depths to 1 m and times to 1 ms, and RMS to 0.01 s (0.00 for
none, NaN in the rewrite).

Cluster numbers, sizes, pair and differential-time counts must be
identical, and RMS within half a printed digit. Locations: the grid search
picks the best of 27 trials per step, so a difference in the last digits
of a misfit (single versus double precision; the tables differ by about
1e-5 s) can change one choice and move a cluster by up to the step size of
that iteration. Perturbing dt by 1e-6 s moves the rewrite's own solution
of the ``relaxed-shifts-p-only`` case by up to 10 m. ``TIGHT`` cases must
agree to one printed digit (1.5e-5 degrees, 2 m depth, 2 ms; observed below
0.5e-5 degrees, 0.5 m and 0.5 ms); the others to 15 m and 2 ms (observed
up to 10.5 m).
"""

from __future__ import annotations

import dataclasses
import gzip
import shutil
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from growclust_helpers import COMMENT, read_vzmodel, with_arrays
from obspy import UTCDateTime
from shared import make_synthetic, requires_reference

from seis.core import to_obspy
from seis.core.velocity import layered_model
from seis.locate import catalog_differential_times
from seis.locate.growclust import io, relocate, relocate_tables
from seis.test.reference._programs import run_program
from seis.test.reference.growclust import read_catalog
from seis.test.reference.growclust import relocate as reference
from seis.test.reference.growclust.core import DEFAULTS as CONTROL
from seis.test.reference.growclust.core import control_file, write_inputs

pytestmark = requires_reference("growclust")

TIGHT = (1.5e-5, 2.0)
LOOSE = (15.0 / 111195.0, 15.0)
CASES = {
    "defaults": ({}, 0.0, LOOSE),
    "relaxed-shifts-p-only": (
        dict(
            p_only=True,
            min_cc=0.5,
            max_rms=0.3,
            hshiftmax=10000.0,
            vshiftmax=10000.0,
            norm=2,
        ),
        0.003,
        LOOSE,
    ),
    "robust-cuts": (
        dict(
            min_pair_cc=0.2,
            min_good=6,
            max_pair_station_distance=40000.0,
            hshiftmax=4000.0,
            vshiftmax=3000.0,
            norm=3,
            distmax=5000.0,
            distmax2=4000.0,
            rmedmax=0.02,
        ),
        0.005,
        TIGHT,
    ),
}


@pytest.fixture(scope="module")
def dataset():
    """
    A synthetic dataset whose times are rounded as the reference writes
    them, so that both programs see the same numbers, and whose coordinates
    and depths are rounded as it wrote them before.
    """
    ds = make_synthetic(
        n_events=16,
        n_stations=20,
        event_radius=2500.0,
        depth_range=(6000.0, 10000.0),
        seed=21,
    )
    ds.catalog = to_obspy(ds.catalog)
    for event in ds.catalog:
        o = event.preferred_origin()
        o.latitude, o.longitude = round(o.latitude, 6), round(o.longitude, 6)
        o.depth = round(o.depth, 1)
        o.time = UTCDateTime(round(o.time.timestamp, 4))
    for sta in ds.inventory[0]:
        for item in (sta, *sta.channels):
            item.latitude, item.longitude = (
                round(sta.latitude, 6),
                round(sta.longitude, 6),
            )
    return ds


def noisy_dts(dataset, noise, seed=0):
    dts = catalog_differential_times(dataset.catalog)
    rng = np.random.default_rng(seed)
    dts["dt"] = (dts["dt"] + rng.normal(0, noise, len(dts))).round(5)
    # The correlation both programs read as rxcor (min_cc and the other
    # cuts select on it); the weight is not read.
    dts["cc"] = rng.uniform(0.5, 1.0, len(dts)).round(4)
    return dts


def varied_cc_dts(dataset, seed=6):
    """
    Differential times whose correlations vary by pair (a pair's level
    from 0.2 to 1, each row within about 0.3 of it, clipped to [-1, 1]),
    with every seventh a catalog time (kind "ct", cc NaN) and every
    eleventh a cross-correlation time without a coefficient (kind "cc", cc
    NaN, as read from a dt.cc file), read as ``fill_cc``, so that
    ``min_cc_keep`` (rmincut) and ``min_pair_cc`` (rpsavgmin) cut some rows
    and pairs.
    """
    dts = noisy_dts(dataset, 0.003, seed=seed)
    rng = np.random.default_rng(seed + 100)
    pair = pd.factorize(dts["event_id_1"] + " " + dts["event_id_2"])[0]
    level = rng.uniform(0.2, 1.0, pair.max() + 1)[pair]
    cc = np.clip(level + rng.normal(0, 0.3, len(dts)), -1.0, 1.0).round(4)
    cc[::7] = np.nan
    kind = np.where(np.isnan(cc), "ct", "cc")
    unmeasured = np.arange(len(dts)) % 11 == 5
    cc[unmeasured] = np.nan
    kind[unmeasured] = "cc"
    return dts.assign(cc=cc, kind=kind)


def run_both(dataset, dts, kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = reference(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            **kw,
        )
        new = relocate(
            dataset.catalog,
            dataset.inventory,
            dataset.model,
            differential_times=dts,
            **kw,
        )
    return ref, new


def summary(event):
    """(cluster, size, pairs, nP, nS, rmsP, rmsS) of a relocated event, else None."""
    if len(event.origins) < 2:
        return None
    m = COMMENT.fullmatch(event.preferred_origin().comments[0].text)
    assert m
    return tuple(int(x) for x in m.groups()[:5]) + tuple(
        float(x) for x in m.groups()[5:]
    )


def assert_same(ref, new, tol=TIGHT):
    n_relocated = 0
    for a, b in zip(ref, new, strict=True):
        sa, sb = summary(a), summary(b)
        assert (sa is None) == (sb is None)
        if sa is None:
            continue
        n_relocated += 1
        assert sa[:5] == sb[:5]
        rms = np.nan_to_num(np.array(sb[5:]), nan=0.0)
        assert np.abs(np.array(sa[5:]) - rms).max() <= 0.0051
        oa, ob = a.preferred_origin(), b.preferred_origin()
        assert np.isfinite([ob.latitude, ob.longitude, ob.depth]).all()
        degrees, metres = tol
        assert abs(oa.latitude - ob.latitude) <= degrees
        assert abs(oa.longitude - ob.longitude) <= 1.4 * degrees  # cos(40)
        assert abs(oa.depth - ob.depth) <= metres
        assert abs(oa.time - ob.time) <= 0.002
    return n_relocated


@pytest.mark.parametrize("case", CASES)
def test_matches_reference(dataset, case):
    kw, noise, tol = CASES[case]
    ref, new = run_both(dataset, noisy_dts(dataset, noise), kw)
    n = assert_same(ref, new, tol)
    assert n >= 8, n


def test_cuts_leave_events_out(dataset):
    """A tight RMS cut splits the catalog in both programs the same way."""
    kw = dict(max_rms=0.02, hshiftmax=10000.0, vshiftmax=10000.0)
    ref, new = run_both(dataset, noisy_dts(dataset, 0.01, seed=4), kw)
    n = assert_same(ref, new)
    assert 2 <= n < len(dataset.catalog), n


def test_events_without_a_depth_are_left_out_by_both(dataset):
    """An event without a depth takes part in neither program: the others
    relocate alike, and it is returned unchanged. Before, the reference
    wrapper gave the original a depth of 0."""
    cat = to_obspy(dataset.catalog)
    cat[3].preferred_origin().depth = None
    ds = dataclasses.replace(dataset, catalog=cat)
    kw, noise, tol = CASES["defaults"]
    ref, new = run_both(ds, noisy_dts(dataset, noise), kw)
    assert assert_same(ref, new, tol) >= 8
    assert len(ref[3].origins) == len(new[3].origins) == 1


def test_bootstrap_matches_reference_statistically(dataset):
    # The original reseeds on every draw with a nonzero iseed (PORTING.md,
    # deviation 7), which leaves every resample unclustered.
    kw = dict(n_bootstrap=30, hshiftmax=10000.0, vshiftmax=10000.0, seed=0)
    ref, new = run_both(dataset, noisy_dts(dataset, 0.01, seed=2), kw)
    # The resamples differ (different random numbers), so the solutions are
    # the same but the uncertainties agree only statistically: the medians
    # of each MAD over the events must agree within a factor 1.5 (30
    # resamples give about 25 % sampling error per MAD).
    assert assert_same(ref, new, LOOSE) >= 8
    for name in ("horizontal", "depth", "time"):
        values = []
        for cat in (ref, new):
            out = []
            for e in cat:
                o = e.preferred_origin()
                if len(e.origins) < 2 or o.origin_uncertainty is None:
                    continue
                out.append(
                    {
                        "horizontal": o.origin_uncertainty.horizontal_uncertainty,
                        "depth": o.depth_errors.uncertainty,
                        "time": o.time_errors.uncertainty,
                    }[name]
                )
            assert len(out) >= 8, name
            values.append(np.median(out))
        assert values[0] > 0 and values[1] > 0, name
        assert 1 / 1.5 < values[1] / values[0] < 1.5, (name, values)


def test_origin_time_corrections_match_reference(dataset):
    """An ``origin_time_correction`` column is subtracted from ``dt`` once,
    by the port and by the reference wrapper's xcordata (the original reads
    no correction): both agree, and the port's result is that of the times
    corrected beforehand and not that of the uncorrected ones."""
    dts = noisy_dts(dataset, 0.003)
    rng = np.random.default_rng(9)
    otc = rng.choice([0.0, 0.01, -0.015], len(dts))
    given = dts.assign(origin_time_correction=otc)
    ref, new = run_both(dataset, given, {})
    assert assert_same(ref, new, TIGHT) >= 8
    _, same = run_both(dataset, dts.assign(dt=dts["dt"] - otc), {})
    _, plain = run_both(dataset, dts, {})
    assert [summary(e) for e in new] == [summary(e) for e in same]
    assert [summary(e) for e in new] != [summary(e) for e in plain]


def test_correlation_cuts_match_reference(dataset):
    """``min_cc_keep`` (rmincut) and ``min_pair_cc`` (rpsavgmin) cut rows
    and pairs in both programs alike, on correlations from -1 to 1 with
    some not measured (catalog times and cross-correlation times without a
    coefficient, NaN; both take ``fill_cc``), mapped independently. Each cut
    removes data here and changes the result, so the comparison checks that
    both reach the original."""
    dts = varied_cc_dts(dataset)
    kw = dict(fill_cc=1.0, min_cc_keep=0.1, min_pair_cc=0.45)
    kw |= dict(hshiftmax=10000.0, vshiftmax=10000.0)
    unmeasured = (dts["kind"] == "cc") & dts["cc"].isna()
    rxcor = dts["cc"].fillna(1.0)
    assert 0.05 < unmeasured.mean() < 0.1 and 0.15 < dts["cc"].isna().mean() < 0.3
    assert (rxcor < 0).any() and 0.05 < (rxcor < kw["min_cc_keep"]).mean() < 0.3
    means = rxcor.groupby([dts["event_id_1"], dts["event_id_2"]]).mean()
    assert 0.05 < (means < kw["min_pair_cc"]).mean() < 0.3
    ref, new = run_both(dataset, dts, kw)
    assert assert_same(ref, new, TIGHT) >= 8
    mine = [summary(e) for e in new]
    for relaxed in (dict(min_cc_keep=-1.0), dict(min_pair_cc=-1.0)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            other = relocate(
                dataset.catalog,
                dataset.inventory,
                dataset.model,
                differential_times=dts,
                **{**kw, **relaxed},
            )
        assert [summary(e) for e in other] != mine, relaxed
    # The unmeasured ones ranked below the others: not good, but used. (Observed
    # 2.2 m, a choice of the grid search in single precision: see above.)
    ref, new = run_both(dataset, dts, kw | dict(fill_cc=0.0, min_cc_keep=0.0))
    assert assert_same(ref, new, LOOSE) >= 8
    assert [summary(e) for e in new] != mine


@pytest.mark.parametrize(
    ("elevation", "top"),
    [(1000.0, 0.0), (1000.0, -1500.0), (0.0, -1500.0)],
    ids=["extended-to-datum", "cut-at-datum", "cut-at-sea-level"],
)
def test_model_depths_are_below_sea_level(dataset, elevation, top):
    """
    Both programs read the velocity model's depths as below sea level
    (PORTING.md, deviation 19a): the reference wrapper writes the model
    shifted to the original's datum (the mean station elevation), its top
    layer extended up to the datum or cut off at it, as the port does. With
    stations at ``elevation`` (m) and the model's top at ``top`` (m), the
    port matches the original on the same inputs. The former wrappers read
    the model from its first depth, placed at the datum; the original given
    that model must differ from the port, so that the test fails with them
    (both the wrapper's former ``depth - depth[0]`` and the port's former
    rule are that model).
    """

    inventory = dataset.inventory.copy()
    for sta in inventory[0]:
        for item in (sta, *sta.channels):
            item.elevation = elevation
    base = dataset.model
    assert base.depth[0] == 0.0
    model = layered_model(depth=np.r_[top, base.depth[1:]], vp=base.vp, vs=base.vs)
    # The model the former rule used: its top at the datum.
    datum = elevation
    former = layered_model(
        depth=model.depth - model.depth[0] - datum, vp=model.vp, vs=model.vs
    )
    assert top != -datum  # (otherwise the two rules agree)
    dts = noisy_dts(dataset, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = relocate(dataset.catalog, inventory, model, differential_times=dts)
        ref = reference(dataset.catalog, inventory, model, differential_times=dts)
        old = reference(dataset.catalog, inventory, former, differential_times=dts)
    assert assert_same(ref, new, LOOSE) >= 8
    with pytest.raises(AssertionError):
        assert_same(old, new, LOOSE)


def test_reference_files_relocate_as_the_original(tmp_path):
    """
    The files the reference wrapper writes for the original, read back with
    ``seis.locate.growclust.io``, relocate as the original does with them. The
    stations stand at 1000 m and the model's top is 1500 m below sea level,
    so the datum (station list format 2) shifts the model's depths and the
    top layer is extended up to it. Both read the same numbers, so the
    tolerances are those of the ``TIGHT`` cases above, one printed digit
    (1.5e-5 degrees, 2 m, 2 ms; observed below 0.5 m and 0.5 ms).
    """
    ds = make_synthetic(
        n_events=16,
        n_stations=20,
        event_radius=2500.0,
        depth_range=(6000.0, 10000.0),
        seed=21,
    )
    inventory = ds.inventory.copy()
    for sta in inventory[0]:
        for item in (sta, *sta.channels):
            item.elevation = 1000.0
    model = layered_model(
        depth=np.r_[1500.0, ds.model.depth[1:]], vp=ds.model.vp, vs=ds.model.vs
    )
    dts = catalog_differential_times(ds.catalog)
    dts["cc"] = np.random.default_rng(0).uniform(0.5, 1.0, len(dts)).round(4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference(
            ds.catalog, inventory, model, differential_times=dts, workdir=tmp_path
        )
    original = read_catalog(tmp_path / "out.growclust_cat")

    stations = io.read_stlist_inputs(tmp_path / "stlist.txt", fmt=2)
    datum = stations["elevation"].mean()
    assert datum == 1000.0
    table, results = with_arrays(
        relocate_tables,
        io.read_evlist_inputs(tmp_path / "evlist.txt", fmt=1),
        stations,
        read_vzmodel(
            tmp_path / "vzmodel.txt",
            datum=datum,
            vp_vs_ratio=float((model.vp / model.vs).mean()),
        ),
        differential_times=io.read_xcordat_inputs(
            tmp_path / "xcordata.txt", tdif_fmt=12
        ),
    )
    assert results["datum"] == pytest.approx(datum)
    assert list(table["event_id"]) == [str(n) for n in original["evid"]]
    relocated = original["n_branch"].to_numpy() > 1
    np.testing.assert_array_equal(table["relocated"], relocated)
    assert relocated.sum() >= 8
    for mine, theirs in (
        ("cluster_size", "n_branch"),
        ("n_pairs", "n_pairs"),
        ("n_dt_p", "n_diff_p"),
        ("n_dt_s", "n_diff_s"),
    ):
        np.testing.assert_array_equal(
            table[mine].to_numpy()[relocated], original[theirs].to_numpy()[relocated]
        )
    rows, ref = table[relocated], original[relocated]
    close = dict(rtol=0.0)
    np.testing.assert_allclose(rows["latitude"], ref["latitude"], atol=1.5e-5, **close)
    np.testing.assert_allclose(
        rows["longitude"], ref["longitude"], atol=1.5e-5, **close
    )
    # (the reference wrapper's reader keeps the file's km)
    np.testing.assert_allclose(rows["depth"], ref["depth"] * 1000.0, atol=2.0, **close)
    ref_time = pd.to_datetime(ref[["year", "month", "day", "hour", "minute"]])
    ref_time += pd.to_timedelta(ref["second"], unit="s")
    lag = (rows["time"].to_numpy() - ref_time.to_numpy()) / np.timedelta64(1, "s")
    assert np.abs(lag).max() <= 0.002


def test_grid_keywords_give_the_original_grid(tmp_path):
    """
    The original run on a travel-time grid that is not the automatic one
    (depths every 2 km, distances every 3 km, the steps also of its model
    interpolation), and the rewrite on its files read back with the same
    grid keywords, agree as on the automatic grid (one printed digit:
    1.5e-5 degrees, 2 m, 2 ms), while the automatic grid gives other
    locations. The original's catalog is read with ``io.read_catalog``.
    """
    ds = make_synthetic(
        n_events=16,
        n_stations=20,
        event_radius=2500.0,
        depth_range=(6000.0, 10000.0),
        seed=21,
    )
    dts = catalog_differential_times(ds.catalog)
    # dt to 0.01 ms, as the reference wrote it before it wrote dt in full.
    # With dt in full the same clusters form, but single precision moves
    # positions by up to 7.5 m horizontally and 10.5 m in depth, beyond this
    # test's digit (a double-precision build stays within 0.7 m and 0.5 m).
    dts["dt"] = dts["dt"].round(5)
    dts["cc"] = np.random.default_rng(0).uniform(0.5, 1.0, len(dts)).round(4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, max_depth, max_distance = write_inputs(
            tmp_path, ds.catalog, ds.inventory, dts, ds.model
        )
    vpvs = float((ds.model.vp / ds.model.vs).mean())
    # (the control file's km; write_inputs gives max_distance in km)
    km = dict(min_depth=0.0, max_depth=24.0, depth_spacing=2.0, min_distance=0.0)
    km |= dict(max_distance=float(np.ceil(max_distance) + 15.0), distance_spacing=3.0)
    grid = {k: v * 1000.0 for k, v in km.items()}
    lines = control_file(max_depth, max_distance, vp_vs=vpvs, **CONTROL).splitlines()
    # (the control file's two grid lines, after the Vp/Vs line)
    lines[12] = f"{km['min_depth']} {km['max_depth']} {km['depth_spacing']}"
    lines[13] = f"{km['min_distance']} {km['max_distance']} {km['distance_spacing']}"
    (tmp_path / "growclust.inp").write_text("\n".join(lines) + "\n")
    run_program("growclust", ["growclust.inp"], cwd=tmp_path)
    original = io.read_catalog(tmp_path / "out.growclust_cat")
    # The original's tables are on that grid.
    depths = np.loadtxt(tmp_path / "tt.pg", skiprows=2, max_rows=1)
    np.testing.assert_allclose(depths, np.arange(0.0, 25.0, 2.0), atol=1e-6)

    args = (
        io.read_evlist_inputs(tmp_path / "evlist.txt", fmt=1),
        io.read_stlist_inputs(tmp_path / "stlist.txt", fmt=2),
        read_vzmodel(tmp_path / "vzmodel.txt", vp_vs_ratio=vpvs),
    )
    dts = io.read_xcordat_inputs(tmp_path / "xcordata.txt", tdif_fmt=12)
    table = relocate_tables(*args, differential_times=dts, **grid)
    assert table.attrs["travel_time_grid"] == grid
    relocated = original["relocated"].to_numpy()
    assert relocated.sum() >= 8
    np.testing.assert_array_equal(table["relocated"], relocated)
    for name in ("cluster_size", "n_pairs", "n_dt_p", "n_dt_s"):
        np.testing.assert_array_equal(table[name], original[name])
    rows, ref = table[relocated], original[relocated]
    for name, atol in (("latitude", 1.5e-5), ("longitude", 1.5e-5), ("depth", 2.0)):
        np.testing.assert_allclose(rows[name], ref[name], atol=atol, rtol=0.0)
    lag = (rows["time"] - ref["time"]).dt.total_seconds()
    assert lag.abs().max() <= 0.002
    automatic = relocate_tables(*args, differential_times=dts)
    assert automatic.attrs["travel_time_grid"]["depth_spacing"] == 500.0
    assert np.abs(automatic["depth"] - table["depth"]).max() > 2.0


#: GrowClust's EXAMPLE (the Spanish Springs sequence, Trugman & Shearer,
#: 2017) and its control file's settings as keywords.
EXAMPLE = Path(__file__).resolve().parents[2] / "vendor/growclust/EXAMPLE"
SSPRINGS = dict(
    vp_vs_ratio=1.732,
    min_ray_parameter=0.0,
    min_depth=0.0,
    max_depth=26000.0,
    depth_spacing=1000.0,
    min_distance=0.0,
    max_distance=200000.0,
    distance_spacing=2000.0,
    min_cc=0.6,
    max_pair_station_distance=80000.0,
    max_rms=0.2,
    min_pair_cc=0.0,
    min_cc_keep=0.0,
    min_good=0,
    p_only=False,
    n_bootstrap=0,
)


def test_example_from_files(tmp_path):
    """
    GrowClust's EXAMPLE read with ``seis.locate.growclust.io`` and relocated with
    the keywords of its control file (``ssprings.inp``) matches its
    published output, which the reference build reproduces byte for byte:
    the same cluster of every event and the same counts, and the agreement
    the guide states: 90th percentiles of 16 m horizontally and 33 m
    vertically over the 1616 events (singletons, unchanged, included), and
    20 m and 94 m over the 734 relocated ones, rounded to the metre.
    """
    xcor = tmp_path / "xcordata.txt"
    with gzip.open(EXAMPLE / "IN/xcordata.txt.gz") as src, xcor.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    table = relocate_tables(
        io.read_evlist_inputs(EXAMPLE / "IN/evlist.txt", fmt=1),
        io.read_stlist_inputs(EXAMPLE / "IN/stlist.txt", fmt=1),
        read_vzmodel(EXAMPLE / "IN/vzmodel.txt", vp_vs_ratio=1.732),
        differential_times=io.read_xcordat_inputs(xcor, tdif_fmt=12),
        **SSPRINGS,
    )
    original = io.read_catalog(EXAMPLE / "OUT/out.growclust_cat")
    clusters = io.read_clusters(EXAMPLE / "OUT/out.growclust_clust")
    assert len(clusters) == len(original) == len(table) == 1616
    assert (original["relocated"].sum(), original["cluster_size"].max()) == (734, 717)
    by_id = original.set_index("event_id").loc[clusters["event_id"]]
    np.testing.assert_array_equal(by_id["cluster"], clusters["cluster"])
    np.testing.assert_array_equal(by_id["cluster_size"], clusters["cluster_size"])
    np.testing.assert_array_equal(by_id["depth"], clusters["depth"])
    for name in ("cluster", "cluster_size", "n_pairs", "n_dt_p", "n_dt_s"):
        np.testing.assert_array_equal(table[name], original[name])
    dh = 111195.0 * np.hypot(
        table["latitude"] - original["latitude"],
        (table["longitude"] - original["longitude"]) * np.cos(np.radians(39.67)),
    )
    dz = (table["depth"] - original["depth"]).abs()
    assert (dh <= 16.0).mean() >= 0.9
    assert (dz <= 33.0).mean() >= 0.9
    # the guide's figures: 90th percentiles rounded to the metre
    moved = original["relocated"].to_numpy(bool)
    p90 = [round(float(np.percentile(d, 90))) for d in (dh, dz, dh[moved], dz[moved])]
    assert p90 == [16, 33, 20, 94]
