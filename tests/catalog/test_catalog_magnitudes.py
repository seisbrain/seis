"""`seis.catalog` on catalogs whose completeness, b-value and a-value are
known, and on the kinds of catalog it reads."""

from __future__ import annotations

import inspect
import re
import warnings

import numpy as np
import pytest
from catalog_helpers import LN10, event_table, rounded, sample
from obspy import UTCDateTime
from obspy.core import event as ev
from seis._seis import catalog as _catalog
from shared import Unreadable

from seis import catalog
from seis.catalog import _magnitudes
from seis.warnings import EventSkippedWarning, RiskySettingWarning

BINS = (0.0, 0.1, 0.5)
METHODS = ("maximum_curvature", "goodness_of_fit", "b_value_stability")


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


def test_the_number_of_events_that_the_docstring_gives():
    magnitudes = rounded(sample(np.random.default_rng(1), 100_000), 0.1)
    fit = catalog.b_value(event_table(magnitudes), 1.0)
    formula = re.search(r"``(10 \*\* .*?)``", inspect.getdoc(catalog.b_value), re.S)[1]
    for m in (1.0, 1.5, 2.0):
        number = eval(" ".join(formula.split()), {**fit, "m": m, "magnitude_bin": 0.1})
        assert number == pytest.approx((magnitudes > m - 0.05).sum(), rel=0.03)


@pytest.mark.parametrize("decimals", (2, 9))
def test_a_catalog_that_was_cut_at_its_completeness_magnitude_warns(decimals):
    """Half of its lowest bin is missing, which makes b 10 % too small, also
    beside an event that is not used. Both ways out that the warning gives are
    right."""
    magnitudes = sample(np.random.default_rng(10), 30_000, lowest=2.0).round(decimals)
    table = event_table(np.append(magnitudes[magnitudes >= 2.5], 2.0))
    says = r"no magnitude is just below 2\.5, .*Give completeness_magnitude=2\.6, or "
    with pytest.warns(RiskySettingWarning, match=says) as caught:
        cut = catalog.b_value(table, 2.5)
    (one,) = caught
    assert one.filename == __file__
    assert cut["b_value"] == pytest.approx(0.90, abs=0.03)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for mc, width in ((2.6, 0.1), (2.5, 0.01 if decimals == 2 else 0)):
            fit = catalog.b_value(table, mc, magnitude_bin=width)
            assert abs(fit["b_value"] - 1.0) < 2 * fit["b_value_uncertainty"]


def test_a_whole_lowest_bin_does_not_warn():
    rng = np.random.default_rng(11)
    every = sample(rng, 30_000, lowest=2.0)
    one_decimal = rounded(every, 0.1)
    few_finer = np.where(rng.random(len(every)) < 0.02, every.round(2), one_decimal)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for magnitudes in (
            every,  # smaller events are there
            every[every >= 2.45],
            one_decimal[one_decimal >= 2.5],  # all at the centres of the bins
            one_decimal[one_decimal >= 2.5].astype(np.float32),
            few_finer[few_finer >= 2.5],
        ):
            fit = catalog.b_value(event_table(magnitudes), 2.5)
            assert abs(fit["b_value"] - 1.0) < 3 * fit["b_value_uncertainty"]


def test_a_small_catalog_rarely_warns_by_chance():
    catalogs = sample(np.random.default_rng(12), 40_000, lowest=2.45).reshape(-1, 20)
    # The lower half of the lowest bin is empty in one of ten.
    assert np.mean(catalogs.min(axis=1) >= 2.5) == pytest.approx(0.1, abs=0.02)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for magnitudes in catalogs:
            _magnitudes.warn_cut(magnitudes, 2.5, 0.1)
    assert len(caught) < 0.01 * len(catalogs)


@pytest.mark.parametrize("magnitude_bin", BINS)
def test_the_uncertainty_covers_the_truth_as_often_as_it_should(magnitude_bin):
    rng = np.random.default_rng(2)
    off = {_catalog.b_value: [], _catalog.b_positive: []}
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
        mc = catalog.completeness_magnitude(table, method=method, settings=keywords)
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
        for correction, settings in ((0.0, {"correction": 0.0}), (0.2, {})):
            find = _catalog.completeness_magnitude
            mc = find(m, "maximum_curvature", **settings)["completeness_magnitude"]
            fit = _catalog.b_value(m, mc)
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
        _catalog.completeness_magnitude(magnitudes, method) for method in METHODS
    ]
    first = results[0]
    assert first["cutoff"][0] == 1.0 and first["cutoff"][-1] == magnitudes.max()
    assert first["n_events"][0] == 2000 and first["n_events"][-1] >= 1
    assert np.isnan(first["b_value"][-1]) and np.isnan(first["mean_b_value"][-4:]).all()
    fit = _catalog.b_value(magnitudes, 1.3)
    assert first["b_value"][3] == pytest.approx(fit["b_value"], rel=1e-12)
    for other in results[1:]:  # the same table, whatever the method
        for name in set(first) - {"completeness_magnitude"}:
            np.testing.assert_array_equal(first[name], other[name])
    table = event_table(magnitudes)
    for method, result in zip(METHODS, results, strict=True):
        one = catalog.completeness_magnitude(table, method=method)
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
    arrays = _catalog.b_value(np.array([1.0, 1.5, 1.2, 2.0]), 1.0)
    assert fit == arrays and isinstance(fit["n_events"], int)
    with pytest.warns(EventSkippedWarning, match="1"):
        plus = catalog.b_positive(cat)
    assert plus == _catalog.b_positive(np.array([1.0, 1.5, 1.2, 2.0]))
    assert plus["n_differences"] == 2


def test_a_catalog_without_any_magnitude():
    match = r"^no event has a magnitude \(a table of events .* column 'magnitude'\)$"
    none = event_table([np.nan, np.nan])
    for source in (none, event_table([]), ev.Catalog([obspy_event()])):
        for find in (catalog.completeness_magnitude, catalog.b_positive):
            with pytest.raises(ValueError, match=match):
                find(source)
        with pytest.raises(ValueError, match=match):
            catalog.b_value(source, 1.0)


def test_events_without_an_origin():
    events = [obspy_event([m], hour=h) for h, m in enumerate((1.0, 1.5, 1.2, 2.0))]
    cat = ev.Catalog([*events, obspy_event([3.0], origin=False)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # they count where the time does not matter
        assert catalog.b_value(cat, 1.0)["n_events"] == 5
        mc = catalog.completeness_magnitude(cat, settings={"correction": 0.0})
        assert mc == 1.0
    with pytest.warns(EventSkippedWarning, match="without an origin time"):
        assert catalog.b_positive(cat)["n_differences"] == 2


def test_events_at_the_same_time_keep_their_order():
    magnitudes = [1.0, 1.5, 1.2, 2.0, 3.0]
    minutes = np.array([5, 5, 5, 5, 0])  # the last listed is the first in time
    got = catalog.b_positive(event_table(magnitudes, minutes))
    assert got == _catalog.b_positive(np.array([3.0, 1.0, 1.5, 1.2, 2.0]))
    assert got["n_differences"] == 2
    other = catalog.b_positive(event_table([1.0, 1.2, 1.5, 2.0, 3.0], minutes))
    assert other["n_differences"] == 3


# ----------------------------------------------------------------- errors


def test_catalogs_without_an_answer():
    few = "must have at least 2 different"
    for magnitudes, got in ([2.0], "1"), ([2.0] * 9, "9 equal ones"):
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


def test_no_cutoff_meets_the_criterion():
    # 60 events in every bin from 1.0 to 1.5, which no law of this kind fits.
    even = np.repeat(np.arange(10, 16) / 10, 60)
    result = _catalog.completeness_magnitude(even, "goodness_of_fit")
    assert np.isnan(result["completeness_magnitude"])
    best = np.nanargmax(result["goodness_of_fit"])
    fit, cutoff = result["goodness_of_fit"][best], result["cutoff"][best]
    message = f"min_goodness=95: the best fit is {fit:.2f} % at {cutoff}"
    with pytest.raises(ValueError, match=f"^no cutoff reaches {re.escape(message)}$"):
        catalog.completeness_magnitude(event_table(even), method="goodness_of_fit")
    with pytest.raises(ValueError, match=r"over stability_range=1\.2$"):
        catalog.completeness_magnitude(
            event_table(even),
            method="b_value_stability",
            settings={"stability_range": 1.2},
        )


def test_bad_arguments():
    table = event_table([1.0, 1.5, 2.0])
    find = catalog.completeness_magnitude
    with pytest.raises(ValueError, match=r"^method: must be one of 'maximum_curvature"):
        find(table, method="mbs")
    for method, setting in (
        ("maximum_curvature", "min_goodness"),
        ("goodness_of_fit", "correction"),
    ):
        match = f"^settings: '{setting}' has no effect with method='{method}'$"
        with pytest.raises(ValueError, match=match):
            find(table, method=method, settings={setting: 1.0})
    with pytest.raises(ValueError, match=r"^magnitude_bin: must be finite and"):
        find(table, magnitude_bin=0.0)
    assert find(event_table([1.0, 1.0, 2.0]), magnitude_bin=0.5) == 1.2
    with pytest.raises(ValueError, match=r"^stability_range: must be more than one"):
        find(table, method="b_value_stability", magnitude_bin=0.5)
    with pytest.raises(ValueError, match=r"^magnitude_bin: must be 0 or from"):
        catalog.b_value(table, 1.0, magnitude_bin=-0.1)
    with pytest.raises(ValueError, match=r"^completeness_magnitude"):
        catalog.b_value(table, np.nan)
    with pytest.raises(ValueError, match=r"^magnitudes\[1\]: must be from -20 to 20"):
        catalog.b_positive(event_table([1.0, 99.0, 2.0]))


def test_options_are_checked_before_the_catalog_is_read():
    unreadable = Unreadable()
    for run, name in (
        (lambda: catalog.b_value(unreadable, 1.0, magnitude_bin=2.0), "magnitude_bin"),
        (lambda: catalog.b_positive(unreadable, min_difference=-1.0), "min_diff"),
        (
            lambda: catalog.completeness_magnitude(
                unreadable,
                method="b_value_stability",
                settings={"stability_range": 0.1},
            ),
            "stability_range",
        ),
    ):
        with pytest.raises(ValueError, match=f"^{name}"):
            run()


def test_akis_formula():
    """Where the magnitudes follow the law, it and its error hold."""
    m = sample(np.random.default_rng(8), 1000)
    fit = catalog.b_value(event_table(m), 0.95, magnitude_bin=0.0)
    b = 1 / (LN10 * (m.mean() - 0.95))
    assert fit["b_value"] == pytest.approx(b, rel=1e-12)
    assert fit["b_value_uncertainty"] == pytest.approx(b / np.sqrt(1000), rel=0.1)


@pytest.mark.parametrize("name", ("completeness_magnitude", "b_value", "b_positive"))
def test_the_examples_of_the_docstrings(name, capsys):
    """They run as they stand, and print what their comments say."""
    doc = inspect.getdoc(getattr(catalog, name))
    example = re.search(r"```python\n(.*?)```", doc, re.S)[1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exec(example, {})
    said = re.findall(r"^print\(.*\)  # (.*)$", example, re.M)
    assert said and capsys.readouterr().out.splitlines() == said


@pytest.mark.parametrize("magnitude_bin", [0.1, 0.05, 1, 0])
def test_b_value_says_the_bin_it_used(magnitude_bin):
    """With it the law gives the number of events from the lowest bin on."""
    m = 1.45 + np.random.default_rng(3).exponential(0.434, 2000)
    table = event_table(m if magnitude_bin == 0 else np.round(m, 2))
    fit = catalog.b_value(table, 2.0, magnitude_bin=magnitude_bin)
    assert isinstance(fit["magnitude_bin"], float)
    assert fit["magnitude_bin"] == magnitude_bin
    edge = fit["completeness_magnitude"] - fit["magnitude_bin"] / 2
    expected = 10 ** (fit["a_value"] - fit["b_value"] * edge)
    assert expected == pytest.approx(fit["n_events"])
    if magnitude_bin == 0.1:
        assert catalog.b_value(table, 2.0) == fit
