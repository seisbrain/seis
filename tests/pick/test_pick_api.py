"""The ObsPy-level API of seis.pick against synthetic truth."""

from __future__ import annotations

import inspect
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from obspy import Stream, Trace
from pick_helpers import RATE, T0, onset_signal, station_stream, trace
from seis._seis import pick as _pick
from shared import Unreadable

import seis
import seis.pick as ap
from seis.core import tables as T
from seis.core._schema import PICK_SCHEMA
from seis.warnings import (
    MissingWaveformWarning,
    PickSkippedWarning,
)

PICK_COLUMNS = [c for c in PICK_SCHEMA if c != "event_id"]
PICK_COLUMNS += ["strength", "time_max", "period"]
TRIGGERS = [m for m in _pick.METHODS if m != "filterpicker"]


def seconds(df: pd.DataFrame, column: str = "time") -> np.ndarray:
    return (df[column] - pd.Timestamp(T0.datetime)).dt.total_seconds().to_numpy()


@pytest.fixture(scope="module")
def stream() -> Stream:
    return station_stream(0) + station_stream(1, station="B", p=2000, s=3500)


def check_table(df: pd.DataFrame, method: str):
    assert list(df.columns) == PICK_COLUMNS
    assert (df["method_id"] == f"smi:local/seis/method/pick/{method}").all()
    assert (df["evaluation_mode"] == "automatic").all()
    assert df["time"].is_monotonic_increasing
    # The picks fit the shared schema (event_id to be filled by association).
    T.conform(df.assign(event_id="smi:local/e"), "picks")


@pytest.mark.parametrize("method", TRIGGERS)
def test_trigger_picks_the_p_onsets(stream, method):
    df = ap.trigger(stream, method=method)
    check_table(df, method)
    assert set(df["channel"]) == {"HHZ"} and set(df["phase_hint"]) == {"P"}
    for sta, truth in (("A", 25.0), ("B", 20.0)):
        first = seconds(df[df["station"] == sta]).min()
        assert truth - 0.05 <= first <= truth + 0.5, (method, sta)
    assert (df["time_max"] >= df["time"]).all()
    assert (df["strength"] > 0).all()


def test_trigger_phases_rule_picks_horizontals_as_s(stream):
    df = ap.trigger(stream, phases={"z": "P", "N": "S", "E": "S"})
    assert set(df["channel"]) == {"HHZ", "HHN", "HHE"}
    assert set(df.loc[df["channel"] != "HHZ", "phase_hint"]) == {"S"}


def test_trigger_without_phase_hint(stream):
    """Components mapped to None or "" are picked with an empty hint."""
    labelled = ap.trigger(stream)
    for rule in ({"Z": None}, {"Z": ""}):
        df = ap.trigger(stream, phases=rule)
        assert set(df["phase_hint"]) == {""}
        pd.testing.assert_frame_equal(
            df.drop(columns=["phase_hint", "resource_id", "creation_time"]),
            labelled.drop(columns=["phase_hint", "resource_id", "creation_time"]),
        )
    both = ap.trigger(stream, phases={"Z": None, "N": "S"})
    assert set(zip(both["channel"], both["phase_hint"], strict=True)) == {
        ("HHZ", ""),
        ("HHN", "S"),
    }


def test_trigger_times_are_on_the_sample_grid(stream):
    """A trigger is from the first sample at ``on`` or above to the last before
    the function is below ``off``, and its strength the largest value there."""
    z = stream.select(channel="HHZ")
    df = ap.trigger(z, trigger_threshold=2.0, detrigger_threshold=0.5)
    for tr, c in zip(z, ap.characteristic(z), strict=True):
        cf, on, want = c.data[0], None, []
        for k, value in enumerate([*cf, 0.0]):
            if on is None and value >= 2.0:
                on = k
            elif on is not None and value < 0.5:
                want.append((on, k - 1, cf[on:k].max()))
                on = None
        rows = df[df["station"] == tr.stats.station]
        index, end = (np.round(seconds(rows, c) * RATE) for c in ("time", "time_max"))
        assert len(want) > 1
        assert list(zip(index, end, rows["strength"], strict=True)) == want


def test_trigger_max_length(stream):
    long = ap.trigger(stream, trigger_threshold=2.0, detrigger_threshold=0.5)
    cut = ap.trigger(
        stream, trigger_threshold=2.0, detrigger_threshold=0.5, max_length=0.3
    )
    span = (cut["time_max"] - cut["time"]).dt.total_seconds()
    assert span.max() <= 0.3 + 1e-9 and len(long) <= len(cut)


def test_filterpicker_picks_with_uncertainty_and_polarity(stream):
    df = ap.filterpicker(stream)
    check_table(df, "filterpicker")
    t = seconds(df)
    assert np.isclose(t, 25.0, atol=0.05).any() and np.isclose(t, 20.0, atol=0.05).any()
    assert (df["uncertainty"] > 0).all() and (df["period"] > 0).all()
    assert set(df["polarity"]) <= {"positive", "negative", "undecidable"}
    assert (df["onset"] == "").all()
    legacy = ap.legacy.filterpicker(stream, up_window=0.3)
    assert list(legacy) == PICK_COLUMNS
    assert not legacy["strength"].equals(ap.filterpicker(stream, up_window=0.3))


def test_baer_one_pick_per_trace(stream):
    df = ap.baer(stream)
    check_table(df, "baer")
    assert sorted(seconds(df).round(1)) == [20.0, 25.0]
    assert set(df["onset"]) <= {"impulsive", "emergent"}
    assert (df["strength"] > 1).all()


def test_ar_aic_p_and_s(stream):
    df = ap.ar_aic(stream)
    check_table(df, "ar_aic")
    for sta, p, s in (("A", 25.0, 40.0), ("B", 20.0, 35.0)):
        rows = df[df["station"] == sta].set_index("phase_hint")
        assert seconds(rows.loc[["P"]])[0] == pytest.approx(p, abs=0.1)
        assert seconds(rows.loc[["S"]])[0] == pytest.approx(s, abs=0.3)
        assert rows.loc["P", "channel"] == "HHZ"
        assert rows.loc["S", "channel"] in {"HHN", "HHE"}


def test_ar_aic_groups_and_skips():
    st = station_stream(2)
    for tr in st:
        tr.stats.channel = tr.stats.channel.replace("N", "1").replace("E", "2")
    st[1].stats.starttime += 0.5  # trimmed to the common span
    st += Stream([trace("HHZ", onset_signal(3), station="C")])  # no horizontals
    with pytest.warns(MissingWaveformWarning, match=r"1 station\(s\).*XX\.C\.\.HH\?"):
        df = ap.ar_aic(st)
    assert set(df["phase_hint"]) == {"P", "S"} and set(df["station"]) == {"A"}
    rates = st[:3].copy()
    rates[1].stats.sampling_rate = 50.0
    with pytest.warns(MissingWaveformWarning, match="different sampling rates"):
        assert ap.ar_aic(rates).empty


@pytest.mark.parametrize("late", [0.0002, 0.004, 0.005, -0.005])
def test_ar_aic_pairs_the_nearest_samples(late):
    """Components up to half a sample apart: the picks of P stay, those of S
    have the times of their own component."""
    stream = station_stream(2)
    want = ap.ar_aic(stream)
    for tr in stream[1:]:
        tr.stats.starttime += late
    got = ap.ar_aic(stream)
    moved = (got["time"] - want["time"]).dt.total_seconds()
    by_phase = dict(zip(got["phase_hint"], moved, strict=True))
    assert by_phase == {"P": 0.0, "S": pytest.approx(late, abs=1e-9)}


def test_ar_aic_keeps_every_recording():
    """Two recordings of one station, an hour apart, are both picked."""
    first = station_stream(4)
    second = station_stream(5)
    for tr in second:
        tr.stats.starttime += 3600
    lonely = Stream([trace("HHZ", onset_signal(6), station="A", start=T0 + 7200)])
    with pytest.warns(MissingWaveformWarning, match="at the same time"):
        df = ap.ar_aic(first + second + lonely)
    p = np.sort(seconds(df[df["phase_hint"] == "P"]))
    np.testing.assert_allclose(p, [25.0, 3625.0], atol=0.1)


def test_refine_moves_late_picks_to_the_onset(stream):
    picks = ap.trigger(stream, trigger_threshold=8.0, detrigger_threshold=1.0)
    refined = ap.refine(stream, picks, pre=1.0, post=0.5)
    assert (seconds(refined) <= seconds(picks)).all()
    for sta, truth in (("A", 25.0), ("B", 20.0)):
        t = seconds(refined[refined["station"] == sta]).min()
        assert t == pytest.approx(truth, abs=0.02)
    assert seconds(picks).min() >= 20.03  # the triggers were late
    assert set(refined["method_id"]) == {"smi:local/seis/method/pick/refine"}
    changed = ["time", "method_id"]
    pd.testing.assert_frame_equal(
        refined.drop(columns=changed), picks.drop(columns=changed)
    )


def test_refine_without_trace_or_minimum(stream):
    picks = ap.trigger(stream)
    lost = picks.copy()
    lost.loc[0, "station"] = "NOPE"
    lost.loc[1, "time"] = pd.Timestamp("2030-01-01")
    with pytest.warns(PickSkippedWarning, match=r"2 pick\(s\)"):
        out = ap.refine(stream, lost)
    assert out.loc[0, "time"] == lost.loc[0, "time"]
    refined = out["method_id"].str.endswith("/refine")
    assert not refined[:2].any() and refined[2:].all()
    flat = Stream([trace("HHZ", np.ones(6000), station=s) for s in ("A", "B")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same = ap.refine(flat, picks)
    for column in ("time", "method_id"):  # (not moved: still a trigger's)
        pd.testing.assert_series_equal(same[column], picks[column])


def test_refine_finds_traces_as_polarity_does():
    """Picks without a channel (SeisBench's) are refined on the components
    of their phase (P on Z, S on N first), as those with one; numeric
    times are seconds since 1970; missing columns raise ValueError."""
    st = station_stream(3)
    base = pd.DataFrame(
        {
            "network": ["XX"] * 3,
            "station": ["A"] * 3,
            "location": [""] * 3,
            "phase_hint": ["P", "S", "PKP"],
            "time": [T0.ns + int(x * 1e9) for x in (25.05, 40.05, 25.05)],
        }
    ).astype({"time": "datetime64[ns]"})
    named = ap.refine(st, base.iloc[:2].assign(channel=["HHZ", "HHN"]))
    with pytest.warns(PickSkippedWarning, match=r"1 pick\(s\).*XX\.A\.\."):
        blank = ap.refine(st, base.assign(channel=""))
    np.testing.assert_allclose(seconds(blank.iloc[:2]), [25.0, 40.0], atol=0.02)
    pd.testing.assert_series_equal(blank["time"].iloc[:2], named["time"])
    assert blank["time"].iat[2] == base["time"].iat[2]
    no_channel = ap.refine(st, base.iloc[:2].drop(columns="location"))
    pd.testing.assert_series_equal(no_channel["time"], named["time"])
    numeric = base.iloc[:2].assign(time=lambda d: d["time"].astype("int64") / 1e9)
    pd.testing.assert_series_equal(ap.refine(st, numeric)["time"], named["time"])
    with pytest.raises(ValueError, match="picks: there is no column time"):
        ap.refine(st, base.drop(columns="time"))


def test_refine_prefers_the_pick_location():
    """An empty location is a location: of colocated instruments a pick on
    XX.A..HHZ is refined on that trace whatever the stream order, and on
    the other location's only when its own is missing."""
    early, late = onset_signal(6, at=2500), onset_signal(7, at=2530)
    blank = trace("HHZ", early)
    other = trace("HHZ", late)
    other.stats.location = "01"
    pick = pd.DataFrame(
        {
            "network": ["XX"],
            "station": ["A"],
            "location": [""],
            "channel": ["HHZ"],
            "phase_hint": ["P"],
            "time": [T0.ns + int(25.1e9)],
        }
    ).astype({"time": "datetime64[ns]"})
    got = [
        seconds(ap.refine(Stream(t), pick))[0] for t in ([blank, other], [other, blank])
    ]
    np.testing.assert_allclose(got, [25.0, 25.0], atol=0.02)
    np.testing.assert_allclose(
        seconds(ap.refine(Stream([other]), pick)), 25.3, atol=0.02
    )
    # whatever the names of their horizontals, of which N is looked for first
    blank.stats.channel, other.stats.channel = "HH1", "HHN"
    s = pick.assign(channel="HH", phase_hint="S")
    np.testing.assert_allclose(
        seconds(ap.refine(Stream([blank, other]), s)), 25.0, atol=0.02
    )


@pytest.mark.parametrize(
    "codes", [("HHZ", "HNZ"), ("00.HHZ", "10.HHZ"), ("HHZ", "10.HNZ")]
)
def test_several_channels_hold_a_pick(codes):
    """A pick whose codes do not say which is left, whatever the order of the
    records; one with the codes is refined and measured on its channel."""
    stream = Stream()
    for code, at in zip(codes, (2500, 2530), strict=True):
        location, _, channel = code.rpartition(".")
        one = trace(channel, onset_signal(6, at=at))
        one.stats.location = location
        stream.append(one)
    ids = [tr.id for tr in stream]
    picks = pd.DataFrame(
        {
            "network": "XX",
            "station": "A",
            "location": ["", stream[0].stats.location],
            "channel": ["", stream[0].stats.channel[:2]],
            "phase_hint": "P",
            "time": [T0.ns + int(25.1e9)] * 2,
        }
    ).astype({"time": "datetime64[ns]"})
    message = rf"^1 pick\(s\) left unchanged: several .*\({', '.join(ids)}\)"
    for records in (stream, stream[::-1]):
        with pytest.warns(PickSkippedWarning, match=message):
            times = seconds(ap.refine(records, picks))
        np.testing.assert_allclose(times, [25.1, 25.0], atol=0.02)
        with pytest.warns(PickSkippedWarning, match=message):
            out = ap.polarity(
                records, picks.assign(time=pd.Timestamp(T0.ns + 25 * 10**9))
            )
        assert out["p_up"].isna().tolist() == [True, False]


def test_refine_a_wavelet():
    """The wavelet is 0 at sample 3000 (a sine), so it starts at 3001."""
    record = trace("HHZ", onset_signal(4))
    time = pd.Timestamp((T0 + 30.4).ns)
    pick = pd.DataFrame({"network": ["XX"], "station": ["A"], "time": [time]})
    pick["channel"] = "HHZ"
    assert seconds(ap.refine(record, pick)).tolist() == [30.01]
    assert seconds(ap.refine(record, pick, pre=0.5, post=0.5)).tolist() == [30.01]
    for wrong in ({"pre": -1.0}, {"post": np.nan}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            ap.refine(record, pick, **wrong)


def test_a_letter_that_is_not_listed_is_not_picked():
    st = station_stream(0)
    for tr, channel in zip(st, ("HHZ", "HH1", "HH2"), strict=True):
        tr.stats.channel = channel
    phases = {"Z": "P", "N": "S", "E": "S"}
    assert set(ap.trigger(st, phases=phases)["channel"]) == {"HHZ"}
    picks = ap.trigger(st, phases=phases | {"1": "S", "2": "S"})
    assert set(picks["channel"]) == {"HHZ", "HH1", "HH2"}


@pytest.mark.parametrize(
    ("method", "seconds"),
    [("classic", 9.99), ("recursive", 10.0), ("filterpicker", 5.0)],
)
def test_a_function_is_nan_while_it_warms_up(method, seconds):
    (cf,) = ap.characteristic(trace("HHZ", onset_signal(0)), method=method)
    first = round(seconds * RATE)
    assert np.isnan(cf.data[0, :first]).all() and np.isfinite(cf.data[0, first:]).all()


def test_characteristic_kinds():
    """A patch gives a patch, all else a spool."""
    x = onset_signal(5, n=2000, at=1500)
    st = Stream([trace("HHZ", x), trace("HHN", x * 2)])
    how = dict(method="classic", sta=0.1, lta=1.0)
    cf = ap.characteristic(st, **how)
    assert isinstance(cf, seis.Spool) and len(cf) == 2
    assert cf[0].coords == seis.spool(st)[0].coords
    (one,) = ap.characteristic(st[0], **how)
    patch = ap.characteristic(seis.spool(st)[0], **how)
    assert isinstance(patch, seis.Patch)
    for same in (one, patch):  # (the patches are not equal, as they have NaN)
        assert same.coords == cf[0].coords
        np.testing.assert_array_equal(same.data, cf[0].data)
    none = ap.characteristic(Stream(), method="classic")
    assert isinstance(none, seis.Spool) and len(none) == 0
    want = _pick.characteristic([x], np.array([RATE]), **how)[0]
    np.testing.assert_array_equal(cf[0].data[0], want)


@pytest.mark.parametrize("function", [ap.characteristic, ap.trigger, ap.model_pick])
def test_an_array_makes_a_patch_first(function):
    for data in (np.zeros(100), np.zeros((2, 100)), [np.zeros(100)]):
        with pytest.raises(TypeError, match=r"from_timeseries\(\) makes a patch"):
            function(data)


@pytest.mark.parametrize("function", [ap.characteristic, ap.trigger])
def test_a_wrong_method_or_window(function):
    """An error before anything is read."""
    with pytest.raises(ValueError, match="unknown method"):
        function(Unreadable(), method="nope")
    with pytest.raises(ValueError, match="sta"):
        function(trace("HHZ", np.zeros(100)), sta=-2.0)


def test_thresholds_in_the_wrong_order(stream):
    match = "detrigger_threshold: must not exceed trigger_threshold (2), got 3"
    with pytest.raises(ValueError, match=re.escape(match)):
        ap.trigger(stream, trigger_threshold=2.0, detrigger_threshold=3.0)


def test_thresholds_are_above_zero():
    """The functions are never below it, and in a record of zeros they are 0."""
    match = "detrigger_threshold: must be finite and positive, got 0"
    with pytest.raises(ValueError, match=match):
        ap.trigger(Unreadable(), trigger_threshold=0.0, detrigger_threshold=0.0)


@pytest.mark.parametrize("method", TRIGGERS)
def test_a_threshold_above_the_largest_ratio(method):
    """The ratio is largest where a wave follows zeros, ``lta / sta`` in samples:
    a trigger at that value is found, and a threshold above it is an error."""
    record = trace("HHZ", np.r_[np.zeros(900), np.ones(300)])
    windows = dict(method=method, sta=0.64, lta=2.56)
    df = ap.trigger(record, trigger_threshold=4.0, **windows)
    assert list(df["strength"]) == [4.0]
    match = "threshold: must be at most lta / sta = 4 (256 / 64 samples), got 4.1"
    with pytest.raises(ValueError, match=re.escape(match)):
        ap.trigger(record, trigger_threshold=4.1, **windows)
    # (0.014 s is one sample, so the ratio goes to 10 and not only to 7.1)
    windows = dict(method=method, sta=0.014, lta=0.1)
    assert len(ap.trigger(record, trigger_threshold=9.0, **windows)) == 1


def test_filterpicker_has_its_own_function():
    """Its triggers need its confirmation, so it is no method of trigger()."""
    with pytest.raises(ValueError, match="unknown method"):
        ap.trigger(Unreadable(), method="filterpicker")
    with pytest.raises(ValueError, match="sta: has no effect with method='filterp"):
        ap.characteristic(Unreadable(), method="filterpicker", sta=1.0)


def test_gaps_split_traces():
    x = onset_signal(6)
    masked = np.ma.masked_array(x, mask=np.zeros(len(x), bool))
    masked.mask[1000:1100] = True
    st = Stream([trace("HHZ", masked)])
    df = ap.filterpicker(st)
    assert np.isclose(seconds(df), 30.0, atol=0.05).any()


@pytest.mark.parametrize("kind", [Trace, Stream])
def test_characteristic_splits_at_gaps(kind):
    """A trace with gaps gives a patch for each part between them, each
    computed on its own."""
    x = onset_signal(6)
    masked = np.ma.masked_array(x, mask=np.zeros(len(x), bool))
    masked.mask[1000:1100] = True
    masked.mask[:3] = True
    tr = trace("HHZ", masked)
    tr.stats.processing = ["filtered"]
    before = tr.copy()
    out = ap.characteristic(tr if kind is Trace else Stream([tr]), sta=0.1, lta=1.0)
    assert isinstance(out, seis.Spool) and tr == before  # the input is unchanged
    out = out.to_obspy()
    starts = [round((part.stats.starttime - T0) * RATE) for part in out]
    assert starts == [3, 1100] and [len(part) for part in out] == [997, 4900]
    for part, at in zip(out, starts, strict=True):
        alone = trace("HHZ", x[at : at + len(part)])
        (want,) = ap.characteristic(alone, sta=0.1, lta=1.0)
        np.testing.assert_array_equal(part.data, want.data[0])
    # a fully masked trace gives none, one without masked samples one patch
    blank = trace("HHZ", np.ma.masked_all(len(x)))
    assert len(ap.characteristic(blank)) == 0
    (plain,) = ap.characteristic(trace("HHZ", np.ma.masked_array(x)))
    assert plain.shape == (1, len(x)) and not np.ma.isMaskedArray(plain.data)
    # only the samples between the gaps are converted: masked storage may
    # hold anything
    odd = np.ma.masked_array(x.astype(np.float32), mask=masked.mask.copy())
    signaling_nan = np.array([0x7FA00000], dtype=np.uint32).view(np.float32)[0]
    odd.data[1000:1100] = signaling_nan  # its cast to float64 would raise
    want = ap.characteristic(trace("HHZ", masked.astype(np.float32)), sta=0.1, lta=1.0)
    with np.errstate(all="raise"):
        cf = ap.characteristic(trace("HHZ", odd), sta=0.1, lta=1.0)
    for part, other in zip(cf, want, strict=True):
        np.testing.assert_array_equal(part.data, other.data)


PICKERS = [ap.trigger, ap.filterpicker, ap.baer, ap.ar_aic, ap.legacy.filterpicker]


@pytest.mark.parametrize("function", PICKERS)
def test_nothing_to_pick(function):
    """No channel of the components to pick is an error, no onset an empty table."""
    log = Stream([trace("LOG", np.ones(6000))])
    if function is ap.ar_aic:  # (which leaves out stations)
        with pytest.warns(MissingWaveformWarning, match="no vertical and two horiz"):
            assert function(log).empty
    else:
        with pytest.raises(ValueError, match="have none of component"):
            function(log)
    quiet = Stream([trace(f"HH{c}", np.ones(6000)) for c in "ZNE"])
    df = function(quiet)
    assert list(df.columns) == PICK_COLUMNS and df.empty
    with pytest.warns(PickSkippedWarning, match="picks: there are none"):
        assert ap.refine(quiet, df).empty
    with pytest.warns(PickSkippedWarning, match="picks: there are none"):
        assert ap.polarity(quiet, df).empty


def test_no_channel_of_the_component(stream):
    with pytest.raises(ValueError, match="none of component X"):
        ap.trigger(stream, phases={"X": "P"})
    match = r"""^phases: must be a dict such as {"Z": "P".*got \['Z', 'N'\]"""
    with pytest.raises(TypeError, match=match):
        ap.filterpicker(stream, phases=["Z", "N"])
    with pytest.raises(ValueError, match=r"sta: must be shorter than lta \(0.5 s\)"):
        ap.trigger(stream, sta=10, lta=0.5)
    with pytest.raises(ValueError, match=r"got 0\.1 s: 10 and 10 samples at 100 Hz"):
        ap.trigger(stream, sta=0.1, lta=0.104)
    with pytest.raises(ValueError, match="none of component Z"):
        ap.filterpicker(stream.select(channel="HHN"))


def test_characteristic_has_the_defaults_of_its_methods():
    """In its signature, as in Rust."""
    options = inspect.signature(ap.characteristic).parameters
    for own in _pick.METHODS.values():
        assert own == {name: options[name].default for name in own}


def test_the_guide_has_every_option_of_a_method():
    """In its tables, with the defaults."""
    guide = Path(__file__).parents[2] / "docs" / "user_guide" / "pick.qmd"
    rows = [x.split("|") for x in guide.read_text(encoding="utf-8").splitlines()]
    trigger = {
        ap.trigger.compiled_names.get(k, k): v
        for k, v in _pick.TRIGGER_DEFAULTS.items()
    }
    del trigger["max_length"]  # (which belongs to no method)
    for methods in (
        _pick.METHODS | dict.fromkeys(TRIGGERS, trigger),
        _pick.POLARITY_METHODS,
    ):
        for method, options in methods.items():
            row = next(x[2] for x in rows if len(x) == 4 and f"`{method}`" in x[1])
            for name, value in options.items():
                shown = f"`{name}` {value:g}".replace("-", "−")
                assert shown in row, (method, name)
