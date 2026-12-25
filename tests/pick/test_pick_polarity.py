"""`seis.pick.polarity`: the API on both input kinds,
agreement with the pickers' polarities and with true first motions, the
HASH chain, zero copy, fuzzing and thread-count determinism."""

from __future__ import annotations

import copy
import itertools
import os
import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pick_helpers import (
    RATE,
    T0,
    mechanism_waveforms,
    of_one,
    polarity_at,
    trace,
    wavelet,
)
from seis._seis import pick as _pick
from seis._seis.common import _data_address
from shared import run_with_threads

import seis
import seis.locate.hypoinverse as hypo
import seis.source.hash as hash
from seis import pick
from seis.core import tables as T
from seis.warnings import (
    DataSkippedWarning,
    PickSkippedWarning,
    SeisWarning,
)

N = 3000


def onset(sign: float, *, at: int = 2000, snr: float = 50.0, seed: int = 0):
    """Unit noise with a signal of first motion ``sign`` from sample ``at`` on."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=N) + wavelet(N, at - 1, sign * snr, 6.0)


def picks_table(times, *, channel="HHZ", phase="P", polarity="") -> pd.DataFrame:
    n = len(times)
    return pd.DataFrame(
        {
            "time": pd.to_datetime([t.ns for t in times], unit="ns"),
            "network": ["XX"] * n,
            "station": ["A"] * n,
            "location": [""] * n,
            "channel": [channel] * n,
            "phase_hint": [phase] * n,
            "polarity": [polarity] * n,
            "uncertainty": [np.nan] * n,
        }
    )


def stream_of(*signs, at=2000):
    """One vertical trace per sign (stations A, B, ...)."""
    return obspy.Stream(
        [
            trace("HHZ", onset(s, at=at, seed=k), station=chr(65 + k))
            for k, s in enumerate(signs)
        ]
    )


def catalog_of(stream, at=2000, uncertainty=None):
    """One event with a P pick at sample ``at`` of each trace."""
    event = obspy.core.event.Event()
    for tr in stream:
        p = obspy.core.event.Pick(
            time=tr.stats.starttime + at / RATE,
            waveform_id=obspy.core.event.WaveformStreamID(
                tr.stats.network, tr.stats.station, "", "HHZ"
            ),
            phase_hint="P",
        )
        p.time_errors.uncertainty = uncertainty
        event.picks.append(p)
    return obspy.Catalog([event])


# ------------------------------------------------------------------ arrays


def test_arrays_clear_onsets_and_status():
    data = np.vstack([onset(1.0), onset(-1.0)])
    # Picks at the onsets.
    r = polarity_at(data[[0, 1, 0, 0]], [2000.0, 2000.0, 1e9, 50.0], 0.01)
    assert r["polarity"].tolist() == [1, -1, 0, 0]
    assert r["status"].tolist() == [0, 0, 1, 2]
    assert r["p_up"][0] > 0.8 and r["p_down"][1] > 0.8
    np.testing.assert_allclose(r["p_up"][:2] + r["p_down"][:2], 1.0, atol=1e-12)
    assert np.isnan(r["p_up"][2:]).all()
    assert _pick.POLARITY_STATUS[1].startswith("pick or its window")
    # The sign method gives no probabilities.
    s = polarity_at(data, [2000.0, 2000.0], method="sign")
    assert s["polarity"].tolist() == [1, -1] and np.isnan(s["p_up"]).all()
    # One uncertainty per pick, NaN taking the default; 1-D data.
    one = polarity_at(data[0], [2000.0, 2000.0], [np.nan, 0.01])
    assert one["p_up"][0] == one["p_up"][1]
    bad = polarity_at(data[0], [2000.0], -1.0)
    assert bad["status"].tolist() == [4]


@pytest.mark.parametrize("rate", [20.0, 100.0])
def test_probability_is_one_half_without_signal(rate):
    """And few picks get a polarity, also where the default uncertainty is a
    fifth of a sample: the pick is no surer than one sample."""
    rng = np.random.default_rng(1)
    noise = rng.normal(size=(2000, 500))
    r = polarity_at(noise, np.full(2000, 250.0), rate=rate)
    assert abs(r["p_up"].mean() - 0.5) < 0.02
    assert (r["polarity"] == 0).mean() > 0.75


def test_pick_uncertainty_spreads_the_probability():
    x = onset(1.0, snr=200.0)
    p = [polarity_at(x, [2001.0], s)["p_up"][0] for s in (0.0, 0.01, 0.03, 0.1)]
    assert p[0] > 0.95 and p[-1] < 0.7
    assert all(a >= b for a, b in itertools.pairwise(p)), p


# --------------------------------------------------------------------- API


def test_pick_table_in_and_out():
    st_ = stream_of(1.0, -1.0)
    picks = pd.concat(
        [picks_table([T0 + 20.0]), picks_table([T0 + 20.0]).assign(station="B")],
        ignore_index=True,
    )
    out = pick.polarity(st_, picks)
    assert out["polarity"].tolist() == ["positive", "negative"]
    assert out is not picks and (picks["polarity"] == "").all()
    assert out["p_up"].iloc[0] > 0.9 and out["p_down"].iloc[1] > 0.9
    # Existing polarities are kept unless asked; probabilities still added.
    given = picks.assign(polarity="negative")
    kept = pick.polarity(st_, given)
    assert kept["polarity"].tolist() == ["negative", "negative"]
    assert kept["p_up"].iloc[0] > 0.9
    replaced = pick.polarity(st_, given, overwrite=True)
    assert replaced["polarity"].tolist() == ["positive", "negative"]
    assert given["polarity"].tolist() == ["negative", "negative"]
    assert "p_up" not in given
    # Other polarity dtypes take the labels; skipped rows keep their values.
    two = pd.concat([picks, picks_table([T0 + 20.0], phase="S")], ignore_index=True)
    for col in (
        pd.Categorical(["", "", ""]),
        np.full(3, np.nan),
        pd.array(["", "", pd.NA], dtype="string"),
    ):
        out = pick.polarity(st_, two.assign(polarity=col))  # the S without a warning
        assert out["polarity"].tolist()[:2] == ["positive", "negative"]
        assert pd.isna(out["polarity"].iat[2]) or out["polarity"].iat[2] == ""
        assert pd.isna(col[2]) == pd.isna(out["polarity"].iat[2])
    # A table without a polarity column gets one; a missing column is an error.
    bare = picks.drop(columns=["polarity", "uncertainty"])
    assert pick.polarity(st_, bare)["polarity"].tolist() == ["positive", "negative"]
    for column in ("time", "phase_hint"):
        with pytest.raises(ValueError, match=f"picks: there is no column {column}"):
            pick.polarity(st_, picks.drop(columns=[column]))


@pytest.mark.parametrize("kind", ["frame", "categorical", "obspy"])
def test_undecidable_is_no_polarity(kind):
    """Picks that a catalog marks so are measured without ``overwrite``
    (issue #140)."""
    t = np.arange(3000) / 100.0
    x = np.where(t >= 9.99, np.sin(2 * np.pi * 4 * (t - 9.99)), 0.0)
    x += 0.02 * np.random.default_rng(0).standard_normal(3000)
    patch = seis.Patch.from_timeseries(
        x, channel="XX.A..HHZ", start="2024-01-01", step=0.01
    )
    [tr] = seis.spool(patch).to_obspy()
    given = catalog_of([tr, tr], at=1000, uncertainty=0.1)
    for p, polarity in zip(given[0].picks, ("undecidable", "negative"), strict=True):
        p.polarity = polarity
    if kind != "obspy":
        given = T.to_tables(given).picks
    if kind == "categorical":
        given = given.assign(polarity=pd.Categorical(given["polarity"]))

    def labels(**options):
        out = pick.polarity(patch, given, **options)
        out = out if kind != "obspy" else T.to_tables(out).picks
        return out["polarity"].tolist()

    assert labels(pick_uncertainty="own") == ["undecidable", "negative"]
    assert labels() == ["positive", "negative"]
    assert labels(overwrite=True) == ["positive"] * 2


def test_refine_late_picks_first():
    """The first swing of 6 Hz ends 4 samples after the onset. A pick 6 samples
    after it gets the polarity of the second one, and refined that of the first."""
    stream, late = stream_of(1.0), picks_table([T0 + 20.06])
    assert pick.polarity(stream, late)["polarity"].tolist() == ["negative"]
    refined = pick.refine(stream, late)
    assert pick.polarity(stream, refined)["polarity"].tolist() == ["positive"]
    # what the caller says of the pick counts too
    early = pick.polarity(stream, late, pick_offset=-5.0)
    assert early["polarity"].tolist() == ["positive"]


@pytest.mark.parametrize("kind", ["frame", "tables", "obspy"])
@pytest.mark.parametrize("method", [m for m in _pick.METHODS if m != "filterpicker"])
def test_picks_of_a_trigger_are_refined_first(method, kind):
    """They come after the first motion: left as they are, in a table and in a
    catalog, until `refine()` has moved them."""
    stream = stream_of(1.0)
    carl = dict(sta=0.5, trigger_threshold=5.0, detrigger_threshold=0.0)
    levels = {"carl": carl}.get(method, {})
    found = pick.trigger(stream, method=method, **levels).iloc[:1]

    def of_kind(picks):
        if kind == "frame":
            return picks
        events = pd.DataFrame({"event_id": ["smi:local/e"]})
        tables = T.EventTables(events, picks=picks.assign(event_id="smi:local/e"))
        return tables if kind == "tables" else T.to_catalog(tables)

    def polarities(picks):
        out = pick.polarity(stream, of_kind(picks))
        out = out if kind == "frame" else T.to_tables(out).picks
        return out["polarity"].fillna("").tolist()

    with pytest.warns(PickSkippedWarning, match=r"1 pick.*trigger.*refine\(\) first"):
        assert polarities(found) == [""]
    assert polarities(pick.refine(stream, found)) == ["positive"]


def test_uncertainties_at_a_confidence_level_are_standard_deviations():
    """A pick's uncertainty at a confidence level is taken as one standard
    deviation (``"pugh"``'s sigma), as HASH takes it: 0.0392 s at 95 % is
    0.02 s; at a one-sigma level as catalogs round it, or without one, it
    is used as it is; a level just below 100 % converts too, and 0 stays 0
    at any level (after #60's first version, both were invalid). Before,
    the level was ignored."""
    q95, q50 = 1.959963984540054, 0.6744897501960817
    st_ = stream_of(1.0, -1.0, 1.0, -1.0, 1.0)
    picks = pd.concat(
        [picks_table([T0 + 20.0]).assign(station=s) for s in "ABCDE"],
        ignore_index=True,
    )

    def p_up(table, **columns):
        table = table.assign(**columns)
        return pick.polarity(st_, table, pick_uncertainty="own")["p_up"].to_numpy()

    two = picks.iloc[:2]
    sigma = p_up(two, uncertainty=0.02)
    for level, quantile in [(95.0, q95), (50.0, q50)]:
        got = p_up(two, uncertainty=0.02 * quantile, confidence_level=level)
        np.testing.assert_allclose(got, sigma, rtol=1e-12)
        # unconverted, the 95 % half-width is too wide for most picks
        assert not np.allclose(p_up(two, uncertainty=0.02 * quantile), sigma)
    for level in (68.27, np.nan):
        np.testing.assert_array_equal(
            p_up(two, uncertainty=0.02, confidence_level=level), sigma
        )
    top = float(np.nextafter(100.0, 0.0))
    got = p_up(two, uncertainty=0.02 * 8.262956071936543, confidence_level=top)
    np.testing.assert_allclose(got, sigma, rtol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PickSkippedWarning)
        zero = p_up(two, uncertainty=0.0)
        for level in (95.0, top, 1e-17, 5e-324):
            np.testing.assert_array_equal(
                p_up(two, uncertainty=0.0, confidence_level=level), zero
            )
    # mixed rows: each pick keeps its own level through the skipped ones (an
    # S pick, a station without a trace), and a negative one at a level
    # leaves its pick unchanged
    mixed = picks.assign(
        uncertainty=[0.02 * q95, 0.02, 0.02, 0.02, -0.02],
        confidence_level=pd.array([95.0, None, 95.0, 95.0, 95.0]),
    )
    mixed.loc[2, "phase_hint"] = "S"
    mixed.loc[3, "station"] = "Z"
    with pytest.warns(PickSkippedWarning) as record:
        out = pick.polarity(st_, mixed, pick_uncertainty="own")
    skipped = [str(w.message) for w in record]
    assert not any("XX.C." in m for m in skipped)
    assert any("no vertical" in m and "XX.Z." in m for m in skipped)
    assert any(
        "uncertainty negative or infinite" in m and "XX.E." in m for m in skipped
    )
    np.testing.assert_allclose(out["p_up"].to_numpy()[:2], sigma, rtol=1e-12)
    assert out["p_up"].iloc[2:].isna().all()
    assert out["polarity"].tolist()[2:] == ["", "", ""]


def test_the_uncertainties_of_the_picks():
    """Those of a network catalog are weight classes (0.15 s), with which no
    pick is decided: they count only where they are asked for."""
    st_ = stream_of(*[1.0, -1.0] * 5)
    picks = pd.concat(
        [picks_table([T0 + 20.0]).assign(station=chr(65 + k)) for k in range(10)],
        ignore_index=True,
    )
    wide = picks.assign(uncertainty=0.15)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        own = pick.polarity(st_, wide, pick_uncertainty="own")
        assert (own["polarity"] == "undecidable").all()
        given = pick.polarity(st_, wide)
        assert given["polarity"].tolist() == ["positive", "negative"] * 5
        # as picks without any, which "own" gives the default too
        for same in (
            pick.polarity(st_, picks, pick_uncertainty="own"),
            pick.polarity(st_, wide, pick_uncertainty=0.01),
        ):
            np.testing.assert_array_equal(same["p_up"], given["p_up"])
        finer = pick.polarity(st_, wide, pick_uncertainty=0.02)
        np.testing.assert_array_equal(
            finer["p_up"],
            pick.polarity(st_, picks.assign(uncertainty=0.02), pick_uncertainty="own")[
                "p_up"
            ],
        )
        assert not np.allclose(finer["p_up"], given["p_up"])
    with pytest.raises(ValueError, match="pick_uncertainty"):
        pick.polarity(st_, picks, pick_uncertainty="its own")


def test_filterpicker_picks():
    st_ = stream_of(1.0, -1.0, at=2500)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fp = pick.filterpicker(st_)
        out = pick.polarity(st_, pick.refine(st_, fp), overwrite=True)
    assert len(out) == 2
    assert out.sort_values("station")["polarity"].tolist() == ["positive", "negative"]
    assert list(out.columns) == [*fp.columns, "p_up", "p_down"]


@pytest.mark.parametrize("kind", ["obspy", "pydantic", "tables"])
def test_catalogs(kind):
    st_ = stream_of(1.0, -1.0)
    cat = catalog_of(st_)
    given = {
        "obspy": cat,
        "pydantic": T.to_pydantic(cat),
        "tables": T.to_tables(cat),
    }[kind]
    out = pick.polarity(st_, given)
    assert T.object_kind(out) == kind
    picks = T.to_tables(out).picks
    assert picks["polarity"].tolist() == ["positive", "negative"]
    comments = [c[-1] for c in picks["comments"]]
    assert all(c.startswith("seis.pick.polarity pugh: p_up=") for c in comments)
    up = float(comments[0].split("p_up=")[1].split()[0])
    assert up > 0.9
    # The input is unchanged.
    assert (T.to_tables(given).picks["polarity"] == "").all()
    # A second run on flipped traces replaces the comment, keeping others.
    flipped = st_.copy()
    for tr in flipped:
        tr.data = -tr.data
    noted = T.to_tables(out)
    picks = noted.picks
    picks["comments"] = [("checked", *c) for c in picks["comments"]]
    noted = noted.replace(picks=picks)
    noted = {"obspy": T.to_catalog, "pydantic": T.to_pydantic}.get(kind, lambda t: t)(
        noted
    )
    again = T.to_tables(pick.polarity(flipped, noted, overwrite=True)).picks
    assert again["polarity"].tolist() == ["negative", "positive"]
    assert [c[0] for c in again["comments"]] == ["checked", "checked"]
    assert [len(c) for c in again["comments"]] == [2, 2]
    down = float(again["comments"][0][-1].split("p_down=")[1])
    assert down == pytest.approx(up, abs=1e-6)
    # (so does the pick table of event tables, taken on its own)
    table = pick.polarity(flipped, T.to_tables(noted).picks, overwrite=True)
    assert table["comments"].tolist() == again["comments"].tolist()
    # The sign method writes no comment, and removes one under a polarity
    # it replaces.
    signed = T.to_tables(pick.polarity(st_, given, method="sign")).picks
    assert [len(c) for c in signed["comments"]] == [0, 0]
    resigned = pick.polarity(flipped, noted, method="sign", overwrite=True)
    left = T.to_tables(resigned).picks
    assert left["polarity"].tolist() == ["negative", "positive"]
    assert [list(c) for c in left["comments"]] == [["checked"], ["checked"]]
    kept = T.to_tables(pick.polarity(flipped, noted, method="sign")).picks
    assert [len(c) for c in kept["comments"]] == [2, 2]


def test_catalog_unchanged_and_references():
    st_ = stream_of(1.0, -1.0)
    cat = catalog_of(st_)
    event = cat[0]
    origin = obspy.core.event.Origin(time=T0, latitude=0.0, longitude=0.0)
    origin.arrivals = [
        obspy.core.event.Arrival(pick_id=p.resource_id, phase="P") for p in event.picks
    ]
    event.origins.append(origin)
    event.preferred_origin_id = origin.resource_id
    out = pick.polarity(st_, cat)
    new = out[0]
    assert new is not event and new.picks[0] is not event.picks[0]
    # The output's arrivals name the output's picks, the input's its own.
    for arrival, p in zip(new.preferred_origin().arrivals, new.picks, strict=True):
        assert arrival.pick_id.get_referred_object() is p
    for arrival, p in zip(origin.arrivals, event.picks, strict=True):
        assert arrival.pick_id.get_referred_object() is p
    assert event.picks[0].polarity is None
    # The input equals a deep copy taken before the call.
    before = copy.deepcopy(cat)
    pick.polarity(st_, cat, overwrite=True)
    assert cat == before
    tables = T.to_tables(cat)
    frames = copy.deepcopy(tables.as_dict())
    out = pick.polarity(st_, tables, overwrite=True)
    assert out.picks["polarity"].tolist() == ["positive", "negative"]
    for name, df in tables.as_dict().items():
        pd.testing.assert_frame_equal(df, frames[name])
    # Events without measured picks are copied too.
    two = catalog_of(st_)
    two.events.append(obspy.core.event.Event())
    measured = pick.polarity(st_, two)
    assert measured[1] is not two[1]
    assert T.to_catalog(measured)[1] == two[1]
    assert two[0].picks[0].polarity is None
    # Picks sharing an id: the tables hold the first, which alone changes.
    dup = catalog_of(st_)
    twin = dup[0].picks[0].copy()
    twin.phase_hint, twin.polarity = "S", "negative"
    dup[0].picks.append(twin)
    with pytest.warns(DataSkippedWarning):
        got = pick.polarity(st_, dup)
    assert [p.polarity for p in got[0].picks] == ["positive", "negative", "negative"]
    assert len(got[0].picks[2].comments) == 0
    # One event in, one event out.
    single = pick.polarity(st_, catalog_of(st_)[0])
    assert isinstance(single, obspy.core.event.Event)
    assert single.picks[1].polarity == "negative"
    pyd = T.to_pydantic(catalog_of(st_)).events[0]
    assert type(pick.polarity(st_, pyd)) is type(pyd)


@pytest.mark.parametrize("kind", ["obspy", "tables"])
def test_catalog_phases_come_from_arrivals(kind):
    """A pick without a phase hint is a P pick when an arrival of its
    event's reference origin says so, as for the other programs; one of
    another origin is not. Polarities land on the picks' own rows."""
    st_ = stream_of(1.0, -1.0, 1.0)
    cat = catalog_of(st_)
    event = cat[0]
    for p in event.picks:
        p.phase_hint = None
    origins = [
        obspy.core.event.Origin(time=T0, latitude=0.0, longitude=0.0) for _ in "ab"
    ]
    origins[0].arrivals = [
        obspy.core.event.Arrival(pick_id=p.resource_id, phase="P")
        for p in event.picks[1:]
    ]
    origins[1].arrivals = [
        obspy.core.event.Arrival(pick_id=event.picks[0].resource_id, phase="P")
    ]
    event.origins.extend(origins)
    event.preferred_origin_id = origins[0].resource_id
    given = cat if kind == "obspy" else T.to_tables(cat)
    out = pick.polarity(st_, given)
    picks = T.to_tables(out).picks
    assert picks["polarity"].tolist() == ["", "negative", "positive"]
    assert (picks["phase_hint"] == "").all()


def test_skipped_picks_warn():
    st_ = stream_of(1.0)
    st_ += trace("HHE", onset(1.0), station="A")
    picks = pd.concat(
        [
            picks_table([T0 + 20.0]),  # measured
            picks_table([T0 + 20.02], phase="S", channel="HHE"),  # S
            picks_table([T0 + 20.0]).assign(station="Q"),  # no trace
            picks_table([T0 + 0.5]),  # no noise before it
            picks_table([T0 + 20.0]).assign(uncertainty=-1.0),  # bad uncertainty
            picks_table([T0 + 20.02], channel="HHN"),  # P on a horizontal: Z used
        ],
        ignore_index=True,
    )
    with pytest.warns(PickSkippedWarning) as record:
        out = pick.polarity(st_, picks, pick_uncertainty="own")
    text = " | ".join(str(w.message) for w in record)
    assert len(record) == 3, text
    for what in ("no vertical", "noise window", "pick uncertainty"):
        assert what in text
    assert out["polarity"].tolist() == [
        "positive",
        "",
        "",
        "",
        "",
        "positive",
    ]


def test_no_p_pick_warns():
    given = picks_table([T0 + 20.0], phase="S")
    with pytest.warns(PickSkippedWarning, match=r"1 pick\(s\).*none is a P pick"):
        out = pick.polarity(stream_of(1.0), given)
    assert out["polarity"].tolist() == [""]


def test_parameters_are_checked_first():
    with pytest.raises(TypeError):
        pick.polarity(obspy.Stream(), picks_table([]), nope=1)
    for bad in (
        {"min_probability": 0.4},
        {"method": "bayes"},
        {"noise_length": -1.0},
        {"method": "sign", "min_probability": 0.9},
        {"window_length": 0.1},
        {"pick_uncertainty": np.inf},
    ):
        with pytest.raises(ValueError):
            pick.polarity(obspy.Stream(), ["not picks"], **bad)
    with pytest.raises(TypeError):
        pick.polarity(obspy.Stream(), ["not picks"])
    with pytest.raises(ValueError, match="noise_length"):
        polarity_at(np.zeros(10), [5.0], noise_length=0.001)


# ---------------------------------------------------- agreement and truth


def test_agrees_with_filterpicker_and_baer_on_clear_onsets():
    """Where FilterPicker and Baer agree on a clear onset, polarity never
    contradicts them and decides nearly every pick (at the sample after
    FilterPicker's pick, the first of the signal, and with its uncertainty);
    the sign method decides every one."""
    agreed = decided = 0
    for seed in range(40):
        sign = 1.0 if seed % 2 else -1.0
        at = 2500 + 7 * seed
        x = onset(sign, at=at, snr=40.0, seed=seed)
        fp = of_one("filterpicker", x)
        bk = of_one("baer", x)
        if not (len(fp["index"]) and len(bk["index"])):
            continue
        f_pol, b_pol = int(fp["polarity"][0]), int(bk["polarity"][0])
        near = abs(fp["index"][0] - at) <= 3 and abs(bk["index"][0] - at) <= 3
        if f_pol == 0 or f_pol != b_pol or not near:
            continue
        agreed += 1
        r = polarity_at(x, [fp["index"][0] + 1], fp["uncertainty"][0])
        s = polarity_at(x, [fp["index"][0]], method="sign")
        assert r["polarity"][0] in (f_pol, 0), (seed, r)
        decided += r["polarity"][0] == f_pol
        assert s["polarity"][0] == f_pol, (seed, s)
    assert agreed >= 30 and decided >= 0.9 * agreed, (agreed, decided)


@pytest.mark.parametrize(
    ("snr", "min_rate", "min_decided"), [(20.0, 0.98, 60), (100.0, 1.0, 100)]
)
def test_true_first_motions_of_a_known_mechanism(snr, min_rate, min_decided):
    """192 P picks of the example catalog on synthetic waveforms with the
    true mechanism's first motions (agreement among those decided)."""
    ex, st_, truth = mechanism_waveforms(snr)
    out = pick.polarity(st_, ex.catalog)
    tables = T.to_tables(out)
    position = {e: k for k, e in enumerate(tables.events["event_id"])}
    picks = tables.picks[tables.picks["phase_hint"] == "P"]
    decided = picks[picks["polarity"].isin(["positive", "negative"])]
    agree = sum(
        (1 if r.polarity == "positive" else -1)
        == truth[(position[r.event_id], r.station)]
        for r in decided.itertuples()
    )
    assert len(picks) == 192
    assert len(decided) >= min_decided
    assert agree / len(decided) >= min_rate


def test_of_two_records_the_one_that_holds_all():
    """At 20 Hz a pick needs a second of noise and, on both sides, half a second
    for its own time. A record from 1.2 s before the pick holds the noise only."""
    whole = trace("HHZ", onset(1), rate=20.0)
    at = T0 + 2000 / 20.0
    late = whole.slice(at - 1.2)
    for records in ([whole, late], [late, whole]):
        out = pick.polarity(obspy.Stream(records), picks_table([at]))
        assert out["polarity"].tolist() == ["positive"]
    with pytest.warns(PickSkippedWarning, match="noise"):
        pick.polarity(obspy.Stream([late]), picks_table([at]))


@pytest.mark.parametrize("picker", ["trigger", "filterpicker", "baer"])
def test_picks_of_high_frequencies(picker):
    """The first swing of a wave of 15 to 20 Hz is two samples long at 100 Hz.
    Picks, those of a trigger refined as the guide says, get its polarity and
    not that of the second one: by the defaults alone."""
    rng = np.random.default_rng(8)
    sign = rng.choice([-1.0, 1.0], 80)
    t = np.arange(2500) / RATE
    stream = obspy.Stream()
    for k, s in enumerate(sign):
        tau = np.clip(t - 15.0 - rng.uniform(0, 0.01), 0, None)
        x = 30 * s * np.sin(2 * np.pi * (15 + k % 6) * tau) * np.exp(-3 * tau)
        stream += trace("HHZ", x + rng.normal(size=len(t)), station=f"S{k:02d}")
    picks = getattr(pick, picker)(stream)
    if picker == "trigger":
        picks = pick.refine(stream, picks)
    out = pick.polarity(stream, picks, overwrite=True)
    after = (out["time"] - pd.Timestamp(T0.ns)).dt.total_seconds() - 15.0
    out = out[after.between(-0.1, 0.2)]
    found = out["polarity"].map({"positive": 1, "negative": -1, "undecidable": 0})
    right = found * sign[out["station"].str[1:].astype(int)]
    assert (right == 1).sum() >= 30 and (right == -1).sum() <= 1


def test_hash_takes_the_polarities():
    """locate, then polarity, then HASH on the catalog polarity returns."""
    ex, st_, _ = mechanism_waveforms(100.0)
    located = hypo.locate(ex.catalog, ex.inventory, ex.model)
    with_polarities = pick.polarity(st_, located)
    picks = T.to_tables(with_polarities).picks
    decided = picks[picks["polarity"].isin(["positive", "negative"])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeisWarning)
        mechanisms = hash.focal_mechanisms(
            with_polarities, ex.inventory, ex.model
        ).catalog
    fm = T.to_tables(mechanisms).focal_mechanisms
    assert len(fm) >= 6
    used = fm.groupby("event_id")["station_polarity_count"].max()
    counts = decided.groupby("event_id").size()
    assert (used <= counts.reindex(used.index)).all()
    assert (used >= 8).all()


# -------------------------------------------------- bindings and threads


def test_zero_copy():
    x = onset(1.0)
    rates, trace_, index, unc = (
        np.array([RATE]),
        np.array([0, 0]),
        np.array([2002.0, 2100.0]),
        np.array([0.01, np.nan]),
    )
    out = _pick.polarity([x], rates, trace_, index, unc, _debug_input_addresses=True)
    expected = {
        "traces[0]": x,
        "sampling_rate": rates,
        "trace": trace_,
        "index": index,
        "uncertainty": unc,
    }
    assert out["_input_addresses"] == {k: _data_address(v) for k, v in expected.items()}
    for key in ("polarity", "p_up", "p_down", "status"):
        assert out[key].flags.owndata is False and out[key].base is not None, key


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: _pick.polarity([np.zeros(5)], np.array([1.0]), [0], [1.0]), "trace"),
        (
            lambda: _pick.polarity(
                [np.zeros(5)], np.array([1.0]), np.array([0]), np.array([1.0, 2.0])
            ),
            "has 2 elements",
        ),
        (
            lambda: _pick.polarity(
                [np.zeros(5)], np.array([1.0]), np.array([3]), np.array([1.0])
            ),
            "trace",
        ),
        (
            lambda: _pick.polarity(
                [np.zeros(5)],
                np.array([1.0]),
                np.array([0]),
                np.array([1.0]),
                np.array([0.0, 1.0]),
            ),
            "has 2 elements",
        ),
        (
            lambda: _pick.polarity(
                [np.zeros(5)], np.array([0.0]), np.array([0]), np.array([1.0])
            ),
            "sampling_rate",
        ),
    ],
)
def test_invalid_input_raises_value_error(call, match):
    with pytest.raises(ValueError, match=match):
        call()


values = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True, width=64), st.floats(-1e3, 1e3)
)


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.lists(
        st.lists(values, max_size=300).map(lambda v: np.array(v, dtype=np.float64)),
        max_size=3,
    ),
    st.one_of(st.sampled_from([1e-300, 0.0, -1.0, np.nan, np.inf]), st.floats(1, 1e4)),
    st.lists(st.tuples(st.integers(-1, 3), values, values), max_size=6),
    st.sampled_from(["pugh", "sign"]),
    st.one_of(st.none(), st.floats(-1.0, 5.0)),
)
def test_fuzz(data, rate, picks, method, window):
    trace_ = np.array([p[0] for p in picks], dtype=np.int64)
    index = np.array([p[1] for p in picks], dtype=np.float64)
    unc = np.array([p[2] for p in picks], dtype=np.float64)
    option = {"pugh": "noise_length", "sign": "window_length"}[method]
    how = {"method": method, option: window}
    try:
        r = _pick.polarity(data, np.full(len(data), rate), trace_, index, unc, **how)
    except ValueError:
        return
    ok = r["status"] == 0
    assert set(np.unique(r["polarity"])) <= {-1, 0, 1}
    assert (r["polarity"][~ok] == 0).all()
    if method == "pugh":
        p = r["p_up"][ok]
        assert ((p >= 0) & (p <= 1)).all()
        np.testing.assert_allclose(p + r["p_down"][ok], 1.0, atol=1e-12)


SCRIPT = """
import pickle, sys
import numpy as np
from pick_helpers import wavelet
from seis._seis import pick as p
rng = np.random.default_rng(5)
xs = [rng.normal(size=4000) + wavelet(4000, 2000, s, 6.0) for s in (-20, 5, 0, 40)]
index = np.tile(np.arange(1500.0, 2600.0, 0.7), 4)
trace = np.repeat(np.arange(4), len(index) // 4)
unc = np.tile([0.0, 0.01, np.nan, 0.05], len(index) // 4)
out = [p.polarity(xs, np.full(4, 100.0), trace, index, unc, method=m)
       for m in ("pugh", "sign")]
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    one, _ = run_with_threads(SCRIPT, path=[here])
    assert len(one[0]["status"]) > 5000
