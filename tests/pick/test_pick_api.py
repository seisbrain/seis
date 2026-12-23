"""The ObsPy-level API of seis.pick against synthetic truth."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from obspy import Stream, Trace
from pick_helpers import RATE, T0, onset_signal, station_stream, trace

import seis
import seis.pick as ap
from seis.core import tables as T
from seis.core._schema import PICK_SCHEMA
from seis.warnings import (
    PickSkippedWarning,
    StationSkippedWarning,
    SuspectPickWarning,
)

PICK_COLUMNS = [c for c in PICK_SCHEMA if c != "event_id"] + list(ap.EXTRA_COLUMNS)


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


#: carl's function is in data units and its defaults (ObsPy's tutorial, for
#: counts) too high and slow for unit noise. FilterPicker's function
#: reaches S1 on single noise samples, which its picker's confirmation
#: (not a plain trigger) rejects.
THRESHOLDS = {"carl": dict(on=1.0, off=0.0, sta=0.5), "filterpicker": dict(on=20.0)}


@pytest.mark.parametrize("method", ap.METHODS)
def test_trigger_picks_the_p_onsets(stream, method):
    df = ap.trigger(stream, method, **THRESHOLDS.get(method, {}))
    check_table(df, method)
    assert set(df["channel"]) == {"HHZ"} and set(df["phase_hint"]) == {"P"}
    for sta, truth in (("A", 25.0), ("B", 20.0)):
        first = seconds(df[df["station"] == sta]).min()
        assert truth - 0.05 <= first <= truth + 0.5, (method, sta)
    assert (df["end_time"] >= df["time"]).all()
    assert (df["strength"] > 0).all() or method == "carl"


def test_trigger_phases_rule_picks_horizontals_as_s(stream):
    df = ap.trigger(stream, "recursive", phases={"z": "P", "N": "S", "E": "S"})
    assert set(df["channel"]) == {"HHZ", "HHN", "HHE"}
    assert set(df.loc[df["channel"] != "HHZ", "phase_hint"]) == {"S"}
    assert ap.trigger(stream, phases={}).empty


def test_trigger_without_phase_hint(stream):
    """Components mapped to None or "" are picked with an empty hint."""
    labelled = ap.trigger(stream, "recursive")
    for rule in ({"Z": None}, {"Z": ""}):
        df = ap.trigger(stream, "recursive", phases=rule)
        assert set(df["phase_hint"]) == {""}
        pd.testing.assert_frame_equal(
            df.drop(columns=["phase_hint", "resource_id", "creation_time"]),
            labelled.drop(columns=["phase_hint", "resource_id", "creation_time"]),
        )
    both = ap.trigger(stream, "recursive", phases={"Z": None, "N": "S"})
    assert set(zip(both["channel"], both["phase_hint"], strict=True)) == {
        ("HHZ", ""),
        ("HHN", "S"),
    }


def test_trigger_times_give_back_sample_indices(stream):
    """The pick table's times are on the sample grid: rounding (time -
    starttime) * sampling_rate gives the indices of trigger_onset_arrays."""
    z = stream.select(channel="HHZ")
    df = ap.trigger(z, "recursive", on=2.0, off=0.5)
    cf = ap.characteristic(z, "recursive")
    for tr, c in zip(z, cf, strict=True):
        rows = df[df["station"] == tr.stats.station]
        start = pd.Timestamp(tr.stats.starttime.ns)
        rate = tr.stats.sampling_rate
        index = ((rows["time"] - start).dt.total_seconds() * rate).round()
        end = ((rows["end_time"] - start).dt.total_seconds() * rate).round()
        r = ap.trigger_onset_arrays(c.data, rate, on=2.0, off=0.5)
        assert len(r["index"]) > 1
        np.testing.assert_array_equal(index.astype(int), r["index"])
        np.testing.assert_array_equal(end.astype(int), r["end_index"])
        np.testing.assert_array_equal(rows["strength"], r["strength"])


def test_trigger_onset_arrays_kinds_and_nan():
    cf = np.array([0.0, 3.0, 4.0, 2.0, 0.5, np.nan, 5.0, np.nan, 5.0, 1.0])
    r = ap.trigger_onset_arrays(cf, 1.0, on=3.0, off=1.0)
    assert list(r) == ["trace", "index", "end_index", "strength"]
    assert r["index"].tolist() == [1, 6, 8] and r["end_index"].tolist() == [3, 6, 9]
    assert r["strength"].tolist() == [4.0, 5.0, 5.0]
    assert all(r[k].dtype == np.int64 for k in ("trace", "index", "end_index"))
    two = ap.trigger_onset_arrays(np.vstack([cf, cf[::-1]]), [1.0, 2.0], on=3, off=1)
    seq = ap.trigger_onset_arrays([cf, cf[::-1]], 1.0, on=3, off=1)
    assert two["trace"].tolist() == seq["trace"].tolist() == [0, 0, 0, 1, 1, 1]
    np.testing.assert_array_equal(two["index"], seq["index"])
    cut = ap.trigger_onset_arrays(cf, 2.0, on=3.0, off=1.0, max_length=0.5)
    assert cut["end_index"].tolist() == [2, 6, 9]
    gone = ap.trigger_onset_arrays(
        cf, 2.0, on=3.0, off=1.0, max_length=0.5, delete_long=True
    )
    assert gone["index"].tolist() == [6, 8]  # 8-9 spans max_length, not more
    empty = ap.trigger_onset_arrays(np.zeros(0), 1.0, on=1.0, off=0.5)
    assert all(len(v) == 0 for v in empty.values())
    with pytest.raises(ValueError, match="off"):
        ap.trigger_onset_arrays(cf, 1.0, on=1.0, off=2.0)
    with pytest.raises(TypeError, match="trigger_onset_arrays"):
        ap.trigger_onset_arrays(cf, 1.0, on=1.0, off=0.5, **{"max_len": 3})


def test_trigger_max_length_and_delete_long(stream):
    long = ap.trigger(stream, on=2.0, off=0.5)
    cut = ap.trigger(stream, on=2.0, off=0.5, max_length=0.3)
    gone = ap.trigger(stream, on=2.0, off=0.5, max_length=0.3, delete_long=True)
    span = (cut["end_time"] - cut["time"]).dt.total_seconds()
    assert span.max() <= 0.3 + 1e-9 and len(gone) < len(long) <= len(cut)


def test_filterpicker_picks_with_uncertainty_and_polarity(stream):
    df = ap.filterpicker(stream)
    check_table(df, "filterpicker")
    t = seconds(df)
    assert np.isclose(t, 25.0, atol=0.05).any() and np.isclose(t, 20.0, atol=0.05).any()
    assert (df["uncertainty"] > 0).all() and (df["period"] > 0).all()
    assert set(df["polarity"]) <= {"positive", "negative", "undecidable"}
    assert (df["onset"] == "").all()
    legacy = ap.filterpicker(stream, legacy_filterpicker110=True, up_window=0.3)
    assert len(legacy)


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


@pytest.mark.parametrize("name", ["lta_p", "window_s"])
def test_ar_aic_names_the_phase_first(stream, name):
    """ObsPy's order of the words is refused with the keyword to use."""
    new = "_".join(reversed(name.split("_")))
    with pytest.raises(TypeError, match=f"'{name}': use {new}$"):
        ap.ar_aic(stream, **{name: 1.0})


def test_ar_aic_groups_and_skips():
    st = station_stream(2)
    for tr in st:
        tr.stats.channel = tr.stats.channel.replace("N", "1").replace("E", "2")
    st[1].stats.starttime += 0.5  # trimmed to the common span
    st += Stream([trace("HHZ", onset_signal(3), station="C")])  # no horizontals
    with pytest.warns(StationSkippedWarning, match=r"1 station\(s\).*XX\.C\.\.HH\?"):
        df = ap.ar_aic(st, s_pick=False)
    assert df["phase_hint"].tolist() == ["P"] and df["station"].tolist() == ["A"]
    rates = st[:3].copy()
    rates[1].stats.sampling_rate = 50.0
    with pytest.warns(StationSkippedWarning, match="different sampling rates"):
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
    with pytest.warns(StationSkippedWarning, match="at the same time"):
        df = ap.ar_aic(first + second + lonely)
    p = np.sort(seconds(df[df["phase_hint"] == "P"]))
    np.testing.assert_allclose(p, [25.0, 3625.0], atol=0.1)


def test_ar_aic_warns_of_long_records():
    """One P and one S for a record of any length."""
    st = station_stream(4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ap.ar_aic(st)
    for tr in st:
        quiet = np.random.default_rng(1).normal(size=int(310 * RATE))
        tr.data = np.concatenate([quiet, tr.data])
    with pytest.warns(SuspectPickWarning, match=r"^1 record\(s\) longer than 300 s"):
        assert len(ap.ar_aic(st)) == 2


def test_refine_moves_late_picks_to_the_onset(stream):
    picks = ap.trigger(stream, on=8.0, off=1.0)
    refined = ap.refine(stream, picks, window=(1.0, 0.5))
    assert (seconds(refined) <= seconds(picks)).all()
    for sta, truth in (("A", 25.0), ("B", 20.0)):
        t = seconds(refined[refined["station"] == sta]).min()
        assert t == pytest.approx(truth, abs=0.02)
    assert seconds(picks).min() >= 20.03  # the triggers were late
    pd.testing.assert_frame_equal(
        refined.drop(columns="time"), picks.drop(columns="time")
    )


def test_refine_without_trace_or_minimum(stream):
    picks = ap.trigger(stream)
    lost = picks.copy()
    lost.loc[0, "station"] = "NOPE"
    lost.loc[1, "time"] = pd.Timestamp("2030-01-01")
    with pytest.warns(PickSkippedWarning, match=r"2 pick\(s\)"):
        out = ap.refine(stream, lost)
    assert out.loc[0, "time"] == lost.loc[0, "time"]
    flat = Stream([trace("HHZ", np.ones(6000), station=s) for s in ("A", "B")])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same = ap.refine(flat, picks)
    pd.testing.assert_series_equal(same["time"], picks["time"])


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
    with pytest.raises(ValueError, match=r"missing columns \['time'\]"):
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


@pytest.mark.parametrize("codes", [("HHZ", "HNZ"), ("00.HHZ", "10.HHZ")])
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


def test_refine_arrays():
    x = onset_signal(4)
    # The wavelet is 0 at sample 3000 (a sine), so it starts at 3001.
    assert ap.refine_arrays(x, RATE, [3040]).tolist() == [3001]
    two = np.stack([x, x[::-1].copy()])
    out = ap.refine_arrays(two, RATE, [3040, 2990], trace=[0, 1], window=(0.5, 0.5))
    assert out[0] == 3001 and out[1] != -1
    assert ap.refine_arrays(x, RATE, [-5]).tolist() == [-1]


def test_characteristic_kinds():
    """A patch gives a patch, all else a spool; arrays go through
    characteristic_arrays, in the form they come."""
    x = onset_signal(5, n=2000, at=1500)
    st = Stream([trace("HHZ", x), trace("HHN", x * 2)])
    cf = ap.characteristic(st, "classic", sta=0.1, lta=1.0)
    assert isinstance(cf, seis.Spool) and len(cf) == 2
    assert cf[0].coords == seis.spool(st)[0].coords
    (one,) = ap.characteristic(st[0], "classic", sta=0.1, lta=1.0)
    assert one == cf[0]
    patch = ap.characteristic(seis.spool(st)[0], "classic", sta=0.1, lta=1.0)
    assert isinstance(patch, seis.Patch) and patch == one
    none = ap.characteristic(Stream(), "classic")
    assert isinstance(none, seis.Spool) and len(none) == 0
    arr = ap.characteristic_arrays(x, RATE, "classic", sta=0.1, lta=1.0)
    np.testing.assert_array_equal(arr, cf[0].data[0])
    both = ap.characteristic_arrays(np.stack([x, x]), [RATE, 50.0], "z")
    assert both.shape == (2, 2000) and not np.array_equal(both[0], both[1])
    many = ap.characteristic_arrays([x, x[:10]], RATE, "recursive")
    assert isinstance(many, list) and [len(c) for c in many] == [2000, 10]
    assert ap.characteristic_arrays(np.empty((0, 5)), RATE).shape == (0, 5)
    assert ap.characteristic_arrays(np.empty((3, 0)), RATE).shape == (3, 0)
    # the function of an array chains into trigger_onset_arrays
    r = ap.trigger_onset_arrays(arr, RATE, on=3.0, off=1.0)
    assert len(r["index"]) and np.all(r["index"] >= 1400)


def test_characteristic_errors():
    x = np.zeros(100)
    for data in (x, [x], None, 5):
        with pytest.raises(TypeError, match="characteristic_arrays"):
            ap.characteristic(data)
    # the former array call names its replacement
    with pytest.raises(TypeError, match="use characteristic_arrays"):
        ap.characteristic(x, "classic", sampling_rate=RATE)
    # windows are checked at the rate of a trace, an empty one too
    with pytest.raises(ValueError, match="sta"):
        ap.characteristic(trace("HHZ", np.zeros(0)), "classic", sta=-2.0)
    with pytest.raises(TypeError, match="sampling_rate"):
        ap.characteristic(Stream(), sampling_rate=1.0)
    with pytest.raises(ValueError, match="1-D or 2-D"):
        ap.characteristic_arrays(np.zeros((2, 2, 2)), 1.0)
    with pytest.raises(ValueError, match="unknown method"):
        ap.characteristic_arrays(x, 1.0, "nope")
    with pytest.raises(TypeError, match="argument 'lta': method 'z' takes"):
        ap.characteristic_arrays(x, 1.0, "z", lta=3.0)
    with pytest.raises(TypeError, match="argument 'lta': method 'z' takes"):
        ap.characteristic(Stream(), "z", lta=3.0)
    with pytest.raises(
        TypeError, match="baer\\(\\) got an unexpected keyword argument 'bogus'"
    ):
        ap.baer(Stream(), bogus=1)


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
        want = ap.characteristic_arrays(x[at : at + len(part)], RATE, sta=0.1, lta=1.0)
        np.testing.assert_array_equal(part.data, want)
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


def test_empty_inputs():
    for f in (ap.trigger, ap.filterpicker, ap.baer, ap.ar_aic):
        df = f(Stream())
        assert list(df.columns) == PICK_COLUMNS and df.empty
    assert list(ap.empty_picks().columns) == PICK_COLUMNS
    picks = ap.empty_picks()
    assert ap.refine(Stream(), picks).empty


def test_array_forms():
    x = onset_signal(7)
    trig = ap.trigger_arrays([x, x], RATE, "carl", on=1.0, off=0.0)
    assert set(trig["trace"]) == {0, 1}
    fp = ap.filterpicker_arrays(x, RATE)
    assert list(fp) == [
        "trace",
        "index",
        "trigger",
        "uncertainty",
        "polarity",
        "strength",
        "band",
        "period",
    ]
    # The last sample before the wavelet (0 at 3000, a sine) starts.
    assert (fp["index"] == 3000).any()
    assert ap.baer_arrays(x, RATE)["index"].tolist() == [3001]
    z, n, e = station_stream(8)
    ar = ap.ar_aic_arrays(z.data, n.data, e.data, RATE, legacy_obspy=True)
    assert list(ar) == ["p", "s", "s_component"]
    baer = ap.baer_arrays(x, RATE)
    assert list(baer) == ["trace", "index", "polarity", "quality", "amplitude_ratio"]
    assert list(trig) == ["trace", "index", "end_index", "strength"]
    # Dicts of the binding's own arrays, moved into numpy without a copy.
    for out in (trig, fp, baer, ar):
        assert type(out) is dict
        assert all(not a.flags.owndata and a.base is not None for a in out.values())


def test_defaults_are_read_only_and_complete():
    with pytest.raises(TypeError):
        ap.DEFAULTS["baer"]["min_up"] = 1.0  # ty: ignore[invalid-assignment]
    assert ap.DEFAULTS["phases"] == {"Z": "P"}
    for m in ap.METHODS:
        assert {"on", "off"} <= set(ap.DEFAULTS[m])
