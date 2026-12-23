"""`seis.catalog` on catalogs whose completeness, b-value and a-value are
known, and on the kinds of catalog it reads."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest
from catalog_helpers import LN10, event_table, rounded, sample
from obspy import UTCDateTime
from obspy.core import event as ev
from shared import Unreadable

from seis import catalog
from seis.warnings import EventSkippedWarning

BINS = (0.0, 0.1, 0.5)


@pytest.mark.parametrize("magnitude_bin", BINS)
@pytest.mark.parametrize("b", (0.7, 1.0, 1.5))
def test_known_b_value_and_a_value(b, magnitude_bin):
    rng = np.random.default_rng(1)
    edge = 1.0 - magnitude_bin / 2
    # The rounding of the catalog, or none, makes no difference.
    for rounding in {0.0, magnitude_bin}:
        magnitudes = rounded(sample(rng, 100_000, b, edge), rounding)
        fit = catalog.b_value(event_table(magnitudes), 1.0, magnitude_bin=magnitude_bin)
        assert fit["n_events"] == 100_000 and fit["completeness_magnitude"] == 1.0
        assert abs(fit["b_value"] - b) < 3 * fit["b_value_uncertainty"]
        assert fit["b_value_uncertainty"] < 0.01 * b
        # 10^a events are of magnitude 0 or larger, 10^(a - b edge) from edge on.
        assert fit["a_value"] == pytest.approx(5 + b * edge, abs=0.01 * b)
        plus = catalog.b_positive(event_table(magnitudes), magnitude_bin=magnitude_bin)
        assert abs(plus["b_value"] - b) < 3 * plus["b_value_uncertainty"]
        assert plus["b_value_uncertainty"] < 0.02 * b
        assert plus["min_difference"] == magnitude_bin


@pytest.mark.parametrize("magnitude_bin", BINS)
def test_the_uncertainty_covers_the_truth_as_often_as_it_should(magnitude_bin):
    rng = np.random.default_rng(2)
    off = {catalog.b_value_arrays: [], catalog.b_positive_arrays: []}
    for _ in range(3000):
        m = rounded(sample(rng, 300, 1.0, 1.0 - magnitude_bin / 2), magnitude_bin)
        for function, args in zip(off, ((m, 1.0), (m,)), strict=True):
            fit = function(*args, magnitude_bin=magnitude_bin)
            off[function].append((fit["b_value"] - 1.0) / fit["b_value_uncertainty"])
    for function, z in off.items():
        z = np.abs(z)
        # 3000 catalogs give a fraction of 0.68 to 0.0085, one of 0.95 to 0.004.
        assert np.mean(z < 1) == pytest.approx(0.683, abs=0.035), function
        assert np.mean(z < 1.96) == pytest.approx(0.95, abs=0.015), function


def test_completeness_of_a_thinned_catalog():
    # Complete from the bin of 1.5 on; below it one event in five is found.
    rng = np.random.default_rng(3)
    magnitudes = rounded(sample(rng, 60_000), 0.1)
    found = magnitudes[(magnitudes > 1.45) | (rng.random(60_000) < 0.2)]
    table = event_table(found)
    assert catalog.completeness_magnitude(table) == 1.7
    for method, keywords in (
        ("maximum_curvature", {"correction": 0.0}),
        ("goodness_of_fit", {"min_goodness": 97.0}),
        ("b_value_stability", {}),
    ):
        mc = catalog.completeness_magnitude(table, method, **keywords)
        assert mc == 1.5, method
    fit = catalog.b_value(table, 1.5)
    assert abs(fit["b_value"] - 1.0) < 3 * fit["b_value_uncertainty"]
    assert catalog.b_value(table, 1.0)["b_value"] < 0.75  # what incompleteness does


def test_the_default_correction():
    """Where detection fades out gradually, the magnitude with the most events
    is below the completeness magnitude: b above it is too small, by more than
    its uncertainty shows. The default adds 0.2, which mends it."""
    rng = np.random.default_rng(9)
    b, held = {0.0: [], 0.2: []}, {0.0: [], 0.2: []}
    for _ in range(300):
        magnitudes = sample(rng, 25_000, lowest=0.0)
        found = rng.random(25_000) < 1 / (1 + np.exp(-(magnitudes - 0.9) / 0.1))
        m = rounded(magnitudes[found], 0.1)
        for correction, mc in (
            (0.0, catalog.completeness_magnitude_arrays(m, correction=0.0)),
            (0.2, catalog.completeness_magnitude_arrays(m)),
        ):
            fit = catalog.b_value_arrays(m, mc["completeness_magnitude"])
            b[correction].append(fit["b_value"])
            off = abs(fit["b_value"] - 1.0)
            held[correction].append(off < 1.96 * fit["b_value_uncertainty"])
    assert np.mean(b[0.0]) < 0.95 and np.mean(held[0.0]) < 0.5
    assert np.mean(b[0.2]) > 0.98 and np.mean(held[0.2]) > 0.85


def test_b_positive_needs_no_completeness():
    # As after a mainshock: complete from 3.0 at first, from 1.0 at the end.
    rng = np.random.default_rng(4)
    magnitudes = sample(rng, 100_000)
    threshold = np.linspace(2.95, 0.95, len(magnitudes))
    found = rounded(magnitudes[magnitudes >= threshold], 0.1)
    fit = catalog.b_positive(event_table(found))
    assert abs(fit["b_value"] - 1.0) < 3 * fit["b_value_uncertainty"]
    assert fit["b_value_uncertainty"] < 0.02
    mc = catalog.completeness_magnitude(event_table(found))
    biased = catalog.b_value(event_table(found), mc)
    assert biased["b_value"] < 1.0 - 5 * biased["b_value_uncertainty"]


def test_min_difference_where_detection_fades_out():
    rng = np.random.default_rng(5)
    magnitudes = sample(rng, 400_000, lowest=0.0)
    kept = rng.random(len(magnitudes)) < 1 / (1 + np.exp(-(magnitudes - 1.0) / 0.1))
    table = event_table(rounded(magnitudes[kept], 0.1))
    small = catalog.b_positive(table)
    assert small["b_value"] < 1.0 - 5 * small["b_value_uncertainty"]
    large = catalog.b_positive(table, min_difference=0.55)
    assert large["min_difference"] == 0.6
    assert large["n_differences"] < small["n_differences"]
    assert large["b_value"] == pytest.approx(1.0, abs=0.03)


def test_cutoffs_of_every_method():
    rng = np.random.default_rng(6)
    magnitudes = rounded(sample(rng, 2000), 0.1)
    results = [
        catalog.completeness_magnitude_arrays(magnitudes, method)
        for method in catalog.COMPLETENESS_METHODS
    ]
    first = results[0]
    assert first["cutoff"][0] == 1.0 and first["cutoff"][-1] == magnitudes.max()
    assert first["n_events"][0] == 2000 and first["n_events"][-1] >= 1
    assert np.isnan(first["b_value"][-1]) and np.isnan(first["mean_b_value"][-4:]).all()
    fit = catalog.b_value_arrays(magnitudes, 1.3)
    assert first["b_value"][3] == pytest.approx(fit["b_value"], rel=1e-12)
    for other in results[1:]:  # the same table, whatever the method
        for name in set(first) - {"completeness_magnitude"}:
            np.testing.assert_array_equal(first[name], other[name])
    table = event_table(magnitudes)
    for method, result in zip(catalog.COMPLETENESS_METHODS, results, strict=True):
        one = catalog.completeness_magnitude(table, method)
        assert isinstance(one, float) and one == result["completeness_magnitude"]


# --------------------------------------------------------------- catalogs


def obspy_event(magnitudes=(), hour=0, preferred=None, origin=True):
    out = ev.Event()
    if origin:
        time = UTCDateTime(2024, 1, 1) + 3600 * hour
        out.origins = [ev.Origin(time=time, latitude=0.0, longitude=0.0, depth=1e4)]
    out.magnitudes = [ev.Magnitude(mag=m) for m in magnitudes]
    if preferred is not None:
        out.preferred_magnitude_id = out.magnitudes[preferred].resource_id
    return out


def test_obspy_catalogs():
    # Not in the order of time; one event has a preferred magnitude, one none.
    cat = ev.Catalog(
        [
            obspy_event([2.0], hour=3),
            obspy_event([9.0, 1.0], hour=0),
            obspy_event([1.5, 9.0], hour=1, preferred=0),
            obspy_event([1.2], hour=2),
            obspy_event(hour=4),
        ]
    )
    with pytest.warns(
        EventSkippedWarning, match=r"event\(s\) without a magnitude left out: "
    ):
        fit = catalog.b_value(cat, 1.0)
    arrays = catalog.b_value_arrays([1.0, 1.5, 1.2, 2.0], 1.0)
    assert fit == arrays and isinstance(fit["n_events"], int)
    with pytest.warns(EventSkippedWarning, match="1"):
        plus = catalog.b_positive(cat)
    assert plus == catalog.b_positive_arrays([1.0, 1.5, 1.2, 2.0])
    assert plus["n_differences"] == 2


def test_events_without_an_origin():
    events = [obspy_event([m], hour=h) for h, m in enumerate((1.0, 1.5, 1.2, 2.0))]
    cat = ev.Catalog([*events, obspy_event([3.0], origin=False)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # they count where the time does not matter
        assert catalog.b_value(cat, 1.0)["n_events"] == 5
        assert catalog.completeness_magnitude(cat, correction=0.0) == 1.0
    with pytest.warns(EventSkippedWarning, match="without an origin time"):
        assert catalog.b_positive(cat)["n_differences"] == 2


def test_events_at_the_same_time_keep_their_order():
    magnitudes = [1.0, 1.5, 1.2, 2.0, 3.0]
    minutes = np.array([5, 5, 5, 5, 0])  # the last listed is the first in time
    got = catalog.b_positive(event_table(magnitudes, minutes))
    assert got == catalog.b_positive_arrays([3.0, 1.0, 1.5, 1.2, 2.0])
    assert got["n_differences"] == 2
    other = catalog.b_positive(event_table([1.0, 1.2, 1.5, 2.0, 3.0], minutes))
    assert other["n_differences"] == 3


# ----------------------------------------------------------------- errors


def test_catalogs_without_an_answer():
    few = "must have at least 2 different"
    for magnitudes, got in ([], "0"), ([2.0], "1"), ([2.0] * 9, "9 equal ones"):
        table = event_table(magnitudes)
        for run in (
            lambda t=table: catalog.b_value(t, 1.0),
            lambda t=table: catalog.completeness_magnitude(t),
        ):
            with pytest.raises(ValueError, match=f"^magnitudes: {few} .*got {got}$"):
                run()
        with pytest.raises(ValueError, match=f"{few} positive differences"):
            catalog.b_positive(table)
    with pytest.raises(ValueError, match=r"at least 0\.1 .*got 2 equal ones"):
        catalog.b_positive(event_table([1.0, 1.5, 1.0, 1.5]))
    with (
        pytest.warns(EventSkippedWarning),
        pytest.raises(ValueError, match=few),
    ):
        catalog.b_value(event_table([np.nan, np.nan]), 1.0)


def test_no_cutoff_meets_the_criterion():
    # 60 events in every bin from 1.0 to 1.5, which no law of this kind fits.
    even = np.repeat(np.arange(10, 16) / 10, 60)
    result = catalog.completeness_magnitude_arrays(even, "goodness_of_fit")
    assert np.isnan(result["completeness_magnitude"])
    best = np.nanargmax(result["goodness_of_fit"])
    fit, cutoff = result["goodness_of_fit"][best], result["cutoff"][best]
    message = f"min_goodness=95: the best fit is {fit:.2f} % at {cutoff}"
    with pytest.raises(ValueError, match=f"^no cutoff reaches {re.escape(message)} "):
        catalog.completeness_magnitude(event_table(even), "goodness_of_fit")
    with pytest.raises(ValueError, match=r"over stability_range=1\.2 "):
        catalog.completeness_magnitude(
            event_table(even), "b_value_stability", stability_range=1.2
        )


@pytest.mark.parametrize(
    "run",
    [
        lambda m: catalog.b_value_arrays(m, 1.0),
        catalog.b_positive_arrays,
        catalog.completeness_magnitude_arrays,
    ],
    ids=["b_value", "b_positive", "completeness_magnitude"],
)
def test_masked_magnitudes_are_missing(run):
    magnitudes = np.ma.array([1.0, 9.0, 2.0, 1.5], mask=[False, True, False, False])
    with pytest.raises(ValueError, match=r"^magnitudes\[1\]: must be from .* got NaN"):
        run(magnitudes)
    unmasked = np.ma.array([1.0, 1.5, 1.2, 2.0], mask=False)
    np.testing.assert_equal(run(unmasked), run(unmasked.data))


def test_bad_arguments():
    m = [1.0, 1.5, 2.0]
    find = catalog.completeness_magnitude_arrays
    with pytest.raises(
        ValueError, match=r"unknown method 'mbs'; use one of \['maximum"
    ):
        find(m, "mbs")
    with pytest.raises(
        TypeError, match="'min_goodness': method 'maximum_curvature' takes"
    ):
        find(m, min_goodness=95.0)
    with pytest.raises(
        TypeError, match=r"^completeness_magnitude\(\) got .*'correction'"
    ):
        catalog.completeness_magnitude(
            event_table(m), "goodness_of_fit", correction=0.1
        )
    with pytest.raises(ValueError, match=r"^magnitude_bin: must be finite and"):
        find(m, magnitude_bin=0.0)
    assert find([1.0, 1.0, 2.0], magnitude_bin=0.5)["completeness_magnitude"] == 1.2
    with pytest.raises(ValueError, match=r"^stability_range: must be more than one"):
        find(m, "b_value_stability", magnitude_bin=0.5)
    with pytest.raises(ValueError, match=r"^magnitude_bin: must be 0 or from"):
        catalog.b_value_arrays(m, 1.0, magnitude_bin=-0.1)
    with pytest.raises(ValueError, match=r"^completeness_magnitude"):
        catalog.b_value_arrays(m, np.nan)
    with pytest.raises(
        ValueError, match=r"^magnitudes\[1\]: must be from -20 to 20, got N"
    ):
        catalog.b_positive_arrays([1.0, np.nan, 2.0])
    with pytest.raises(ValueError, match="one-dimensional"):
        catalog.b_value_arrays([m], 1.0)


def test_keywords_are_checked_before_the_catalog_is_read():
    unreadable = Unreadable()
    for run, name in (
        (lambda: catalog.b_value(unreadable, 1.0, magnitude_bin=2.0), "magnitude_bin"),
        (lambda: catalog.b_positive(unreadable, min_difference=-1.0), "min_diff"),
        (
            lambda: catalog.completeness_magnitude(
                unreadable, "b_value_stability", stability_range=0.1
            ),
            "stability_range",
        ),
    ):
        with pytest.raises(ValueError, match=f"^{name}"):
            run()


def test_defaults():
    """`DEFAULTS` has a section for each function, or for each method, and
    they are what the functions use."""
    m = sample(np.random.default_rng(8), 1000)
    given = {name: dict(section) for name, section in catalog.DEFAULTS.items()}
    methods = catalog.COMPLETENESS_METHODS
    others = {"decluster_links", "decluster_nearest_neighbors"}
    others |= {"event_planes", "fault_planes", "fit_etas", "simulate_etas"}
    assert set(given) == {"b_value", "b_positive", *methods, *others}
    assert given["maximum_curvature"]["correction"] == 0.2
    assert given["goodness_of_fit"]["min_goodness"] == 95.0
    assert given["b_positive"].pop("min_difference") is None
    explicit = catalog.b_value_arrays(m, 1.0, **given["b_value"])
    assert catalog.b_value_arrays(m, 1.0) == explicit
    explicit = catalog.b_positive_arrays(m, **given["b_positive"])
    assert catalog.b_positive_arrays(m) == explicit
    for method in methods:
        default = catalog.completeness_magnitude_arrays(m, method)
        explicit = catalog.completeness_magnitude_arrays(m, method, **given[method])
        np.testing.assert_equal(default, explicit)
    # Where the magnitudes follow the law, Aki's formula and error hold.
    fit = catalog.b_value_arrays(m, 0.95, magnitude_bin=0.0)
    b = 1 / (LN10 * (m.mean() - 0.95))
    assert fit["b_value"] == pytest.approx(b, rel=1e-12)
    assert fit["b_value_uncertainty"] == pytest.approx(b / np.sqrt(1000), rel=0.1)
