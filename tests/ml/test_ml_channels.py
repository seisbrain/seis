"""What the pickers read of a station with many channels: the model's
components, at rates at which it finds something, and one instrument at a
time."""

from __future__ import annotations

import sys
import types
import warnings

import numpy as np
import pytest

import seis
from seis.pick import (
    _model,
    model_characteristic,
    model_detection,
    model_pick,
    seisbench,
    weights,
)
from seis.warnings import (
    ChannelSkippedWarning,
    ModelComponentsWarning,
    ModelDataSkippedWarning,
)

S = 1_000_000_000
T0 = np.datetime64("2024-01-01", "ns")
HH = ("HHZ", "HHN", "HHE")
BH = ("BHZ", "BHN", "BHE")


def record(
    channel, first=0.0, last=300.0, rate=100.0, station="A", seed=0, stated=None
):
    """Noise with a burst every 17 s, from `first` to `last` (s); `stated` is the
    rate that its file states, if the clock went at another."""
    n = round((last - first) * rate)
    time = first + np.arange(n) / rate
    size = 1 + 40 * np.maximum(0, np.sin(time * 2 * np.pi / 17)) ** 30
    noise = np.random.default_rng([seed, *channel.encode()]).standard_normal(n)
    start = T0 + np.timedelta64(round(first * S), "ns")
    coords = {
        "time": seis.get_coord(
            start=start, step=np.timedelta64(round(S / rate), "ns"), shape=n
        ),
        "channel": ("channel", [channel]),
    }
    attrs = {"network": "XX", "station": station}
    attrs |= {} if stated is None else {"sample_rate": stated}
    data = (100 * size * noise).astype("i4")[None]
    return seis.Patch(data, coords, ("channel", "time"), attrs)


def records(channels, *args, **kwargs):
    return [record(c, *args, **kwargs) for c in channels]


def silent(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return function(*args, **kwargs)


def same(got, want):
    if isinstance(want, seis.Spool):
        assert len(got) == len(want) > 0
        return all(
            np.array_equal(a.data, b.data)
            and np.array_equal(a.get_array("time"), b.get_array("time"))
            for a, b in zip(got, want, strict=True)
        )
    values = ["station", "phase_hint", "time", "start_time", "end_time", "strength"]
    return len(want) > 0 and got[values].equals(want[values])


def duplicates():
    """Two channels of one patch with the same codes."""
    patch = record("LOG", 0, 20)
    coords = {"time": patch.get_coord("time"), "channel": ("channel", ["LOG"] * 2)}
    data = np.repeat(patch.data, 2, axis=0)
    return seis.Patch(data, coords, patch.dims, dict(patch.attrs))


UNREAD = {
    "log": [record("LOG", 3.003, 290)],
    "too slow for a filter": [record("LDO", rate=1.0)],
    "records at odds": [record("LDO", 0, 200), record("LDO", 90, 400, seed=1)],
    "longest, on a clock that drifts": [record("LDO", -500, 900, rate=99.9995)],
    "the same codes twice": [duplicates()],
    "an orientation that is no component": [record("HHU")],
    "a fragment": [record("LDO", 0, 0.03)],
}


@pytest.mark.parametrize("others", UNREAD.values(), ids=UNREAD)
@pytest.mark.parametrize("model", ["phasenet", "eqtransformer"])
def test_channels_that_are_not_read_change_nothing(synthetic, model, others):
    """Nor the clock, nor are there warnings on them."""
    hh = [p for c in HH for p in (record(c, 0, 150), record(c, 150.003, 300))]
    functions = [model_characteristic, model_pick]
    for function in functions + [model_detection] * (model == "eqtransformer"):
        kw = {} if function is model_characteristic else {"p_threshold": 0.05}
        kw = {"detection_threshold": 0.05} if function is model_detection else kw
        call = [model] if function is not model_detection else []
        want = silent(function, seis.Spool(hh), *call, weights="synthetic", **kw)
        for spool in (others + hh, hh + others):
            waveforms = seis.Spool(spool)
            got = silent(function, waveforms, *call, weights="synthetic", **kw)
            assert same(got, want)


def read_of(*patches, model="phasenet", **keywords):
    """What a model reads: channel, first and last second, in order; and the
    warnings."""
    given = model, "original", "model_pick", "pick", keywords, seis.Spool(patches)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(weights, "_network", lambda *_: None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            *_, lanes = _model._settings(*given)
    assert {w.category for w in caught} <= {ChannelSkippedWarning}
    t0 = T0.astype("int64")
    spans = zip(lanes.channel, lanes.start, lanes.end, strict=True)
    read = sorted((c, (a - t0) / S, (b - t0) / S) for c, a, b in spans)
    return read, [str(w.message) for w in caught]


def turns(patches, **keywords):
    """Which instrument is annotated from when to when (s), each as if it were
    alone: the same values at the same times (to a microsecond)."""
    call = {"model": "phasenet", "weights": "synthetic", **keywords}

    def annotated(patches):
        found = model_characteristic(seis.Spool(patches), **call)
        return [(p.get_array("time").astype("int64"), p.data) for p in found]

    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = {
            code: annotated([p for p in patches if channels_of(p)[0][:-1] == code])
            for code in {channels_of(p)[0][:-1] for p in patches}
        }
        both = annotated(patches)
    for time, data in both:
        found = []
        for code, own in alone.items():
            for at, values in own:
                k = np.searchsorted(at, time[0] - 1000)
                same = values[:, k : k + len(time)]
                if same.shape == data.shape and np.array_equal(same, data):
                    assert abs(at[k : k + len(time)] - time).max() <= 1000
                    found.append(code)
        [code] = found
        first, last = (time[[0, -1]] - T0.astype("int64")) / S
        out.append((code, round(first, 3), round(last, 3)))
    return sorted(out, key=lambda turn: turn[1])


def channels_of(patch):
    return patch.get_array("channel").tolist()


@pytest.mark.parametrize("model", ["phasenet", "eqtransformer"])
def test_channels_at_low_rates_are_left_out(synthetic, model):
    slow = records(HH, rate=1.0, station="B")
    slow.append(record("HHZ", rate=2.0, station="C"))
    call = dict(weights="synthetic", p_threshold=0.05)
    want = silent(model_pick, seis.Spool(records(HH)), model, **call)
    with pytest.warns(ChannelSkippedWarning) as caught:
        got = model_pick(seis.Spool(records(HH) + slow), model, **call)
    assert same(got, want)
    [warning] = caught
    said = str(warning.message)
    assert said.startswith("4 channel(s) left out, as the model finds nothing at 2 Hz")
    assert "XX.B..HHZ" in said and "XX.C..HHZ" in said and "XX.A" not in said
    # (a vertical alone at 1 Hz is not missed, the horizontals are picked)
    read, said = read_of(record("HHZ", rate=1.0), *records(HH[1:]))
    assert {c for c, *_ in read} == {"HHN", "HHE"} and len(said) == 1


ORDER = {
    "more components": (BH, 40.0, ("HHZ",), 100.0),
    "components 1 and 2": (("BHZ", "BH1", "BH2"), 40.0, ("HHZ", "HHE"), 100.0),
    "1 and N are one": (BH, 40.0, ("HHN", "HH1", "HHE"), 100.0),
    "faster": (HH, 100.0, BH, 40.0),
    "high gain, as fast for the model": (BH, 100.0, ("CLZ", "CLN", "CLE"), 250.0),
    "a little faster": (("HHZ",), 40.4, ("BHZ",), 40.0),
    "as fast, on a clock that drifts": (("BHZ",), 99.9999, ("DHZ",), 100.0),
    "by code": (("EHZ", "EHN", "EHE"), 125.0, ("ELZ", "ELN", "ELE"), 100.0),
}


@pytest.mark.parametrize(("best", "rate", "other", "slower"), ORDER.values(), ids=ORDER)
def test_which_instrument_comes_first(best, rate, other, slower):
    patches = records(other, rate=slower) + records(best, rate=rate)
    read, [said] = read_of(*patches)
    assert {c for c, *_ in read} == set(best)
    assert said.startswith("1 station(s) have several instruments at the same time")
    assert f": XX.A. ({best[0][:2]}, {other[0][:2]})" in said


def test_the_other_instrument_is_picked_where_the_first_is_not(synthetic):
    """In a gap, and for the seconds at the ends of a record that the model does
    not predict: 2.5 s of PhaseNet, 5 s of EQTransformer. However short the gap
    is, the other is read for whole windows around it (seis issue #146)."""
    hh = [(100, 200), (200, 250), (270, 400), (401, 600), (700, 900)]
    hh = [r for a, b in hh for r in records(HH, a, b)]
    bh = records(BH, 0, 600, 40.0) + records(BH, 600, 1000, 40.0)
    for model, blind in (("phasenet", 2.5), ("eqtransformer", 5.0)):
        want = [
            ("BH", blind, 99.99 + blind),
            ("HH", 100 + blind, 249.99 - blind),
            ("BH", 250 - blind, 269.99 + blind),
            ("HH", 270 + blind, 399.99 - blind),
            ("BH", 400 - blind, 400.99 + blind),
            ("HH", 401 + blind, 599.99 - blind),
            ("BH", 600 - blind, 699.99 + blind),
            ("HH", 700 + blind, 899.99 - blind),
            ("BH", 900 - blind, 999.99 - blind),
        ]
        assert turns(bh + hh, model=model) == want
    # (no more than a part of a window is picked of BH)
    [*_, (_, first, last)] = turns(bh + hh[:3], blinding=(0, 0))
    assert (first, last) == (200, 999.99)


def test_a_component_that_is_missing_for_a_while(synthetic):
    """The other instrument has more of them there."""
    bh = records(BH, rate=40.0)
    hh = [record("HHZ", 0, 100), record("HHZ", 180, 300), *records(HH[1:])]
    want = [("HH", 2.5, 99.99), ("BH", 100, 179.99), ("HH", 180, 297.49)]
    assert turns(bh + hh) == want
    # (one that has as few, and is slower, is not read there)
    assert turns(bh[1:] + hh) == [("HH", 2.5, 297.49)]


def test_the_choice_by_the_rates_that_files_state(synthetic):
    """Instruments of a station on a clock that is 5 s a day late: a time is
    what it was, not what the clock says."""
    hh = records(HH, 100, 400, 99.994, stated=100.0)
    bh = records(BH, 0, 600, 39.9976, stated=40.0)
    other = records(("HNZ", "HNN", "HNE"), 0, 600, 199.988, stated=200.0)
    read, [said] = read_of(*other[:1], *bh, *hh)
    assert "XX.A. (BH, HH, HN)" in said
    # (HN has one component, so nothing of it is read)
    assert {c for c, *_ in read} == {*BH, *HH}
    late = 1 / (1 - 6e-5)
    [before, among, after] = turns(bh + hh)
    want = [("BH", 2.5 * late, 102.5), ("HH", 100 + 2.5 * late, 397.5)]
    want.append(("BH", 397.5, 600 - 2.5 * late))
    for got, (code, first, last) in zip([before, among, after], want, strict=True):
        assert got[0] == code
        assert np.allclose(got[1:], (first, last), atol=0.03, rtol=0)


@pytest.mark.parametrize(
    ("model", "window", "blind"), [("phasenet", 30.01, 2.5), ("eqtransformer", 60, 5)]
)
def test_records_shorter_than_a_window_take_over_nothing(
    synthetic, model, window, blind
):
    """Triggered records that the model cannot pick: the other is picked there."""
    bh = records(BH, rate=40.0)
    for length, taken in ((window - 0.01, False), (window, True)):
        hh = records(HH, 120, 120 + length)
        got = [code for code, *_ in turns(bh + hh, model=model)]
        assert got == (["BH", "HH", "BH"] if taken else ["BH"])
        read, said = read_of(*bh, *hh, model=model)
        # (it is given too, so that the warning on it comes)
        assert {c for c, *_ in read} == {*BH, *HH} and len(said) == taken


def test_files_that_follow_each_other_are_one_record(synthetic):
    """Ten files of 12 s, the last of which lacks in one channel."""
    hh = [record(c, 100 + 12 * k, 112 + 12 * k) for c in HH for k in range(10)]
    want = [("BH", 2.5, 102.49), ("HH", 102.5, 207.99), ("BH", 208, 297.49)]
    assert turns(records(BH, rate=40.0) + hh[:-1]) == want


def test_an_instrument_that_is_not_needed_is_not_read():
    """Another comes first all the time."""
    read, [said] = read_of(*records(HH), *records(BH, 10, 200, 40.0))
    assert {c for c, *_ in read} == set(HH) and "XX.A. (HH, BH)" in said
    # Its records cannot be one: no matter.
    unlike = [record("BHZ", 10, 100, 40.0), record("BHZ", 100, 200, 50.0)]
    read, _ = read_of(*records(HH), *unlike)
    assert {c for c, *_ in read} == set(HH)
    with pytest.raises(ValueError, match=r"XX\.A\.\.BHZ.*sampling rate"):
        read_of(*records(HH, 50, 300), *unlike)


def test_channels_of_one_letter():
    patches = records("ZNE", 0, 100) + records(BH, 0, 300, 40.0)
    read, [said] = read_of(*patches)
    assert {c for c, *_ in read} == {*"ZNE", *BH} and "XX.A. (BH, E/N/Z)" in said


def test_records_at_odds_are_named(synthetic):
    """The other instrument is picked for them."""
    hh = records(HH, 0, 100) + records(HH, 90, 200, seed=1) + records(HH, 210, 300)
    both = records(BH, rate=40.0) + hh
    for find in (model_pick, model_characteristic):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            find(seis.Spool(both), weights="synthetic")
        of = [w for w in caught if w.category is ModelDataSkippedWarning]
        [said] = [str(w.message) for w in of]
        assert said.startswith("3 channel(s) had overlapping records that disagreed")
        assert all(f"XX.A..{c} (200 s)" in said for c in HH)
    assert turns(both) == [("BH", 2.5, 212.49), ("HH", 212.5, 297.49)]


def test_stations_apart_are_left_alone():
    """Instruments at other times, locations or stations: nothing is said."""
    patches = [
        *records(BH, 0, 100, 40.0),
        *records(HH, 100, 300),
        *records(BH, rate=40.0, station="B"),
        *[p.update_attrs(location="10") for p in records(HH, station="B")],
    ]
    read, said = read_of(*patches)
    assert len(read) == 12 and not said


@pytest.mark.parametrize("kind", ["patches", "patch", "files", "traces"])
def test_instruments_are_never_in_one_window(synthetic, tmp_path, kind):
    """Each is annotated as if it were alone, whatever the waveforms are in."""
    hh, bh = records(HH, 100, 220), records(BH, 0, 300, 40.0)
    call = dict(weights="synthetic", stacking="max")
    first, last = (T0 + np.timedelta64(ms, "ms") for ms in (102_500, 217_500))
    [of_hh] = model_characteristic(seis.Spool(hh), **call)
    [of_bh] = model_characteristic(seis.Spool(bh), **call)
    grid = of_bh.get_array("time")
    before = of_bh.select(time=(0, int((grid < first).sum())), samples=True)
    after = of_bh.select(time=(int((grid < last).sum()), None), samples=True)
    want = rows_of([before, of_hh, after])
    spool = seis.Spool(bh + hh)
    if kind == "patch":
        data = np.concatenate([p.data for p in bh])
        coords = {"time": bh[0].get_coord("time"), "channel": ("channel", [*BH])}
        patch = seis.Patch(data, coords, bh[0].dims, dict(bh[0].attrs))
        spool = seis.Spool([patch, *hh])
    if kind == "files":
        for k, part in enumerate((bh, hh)):
            part = seis.spool(seis.Spool(part).to_obspy())  # (which gives them ids)
            part.write(tmp_path / f"{k}.mseed", "mseed")
        spool = seis.spool(sorted(tmp_path.glob("*.mseed")))
    waveforms = spool.to_obspy() if kind == "traces" else spool
    with pytest.warns(ChannelSkippedWarning, match=r"XX\.A\. \(BH, HH\)"):
        got = rows_of(model_characteristic(waveforms, **call))
    assert got.keys() == want.keys() and len(want) == 9
    assert all(np.array_equal(got[k], want[k]) for k in want)


def rows_of(found):
    """The samples of annotations by their first time (ns) and output."""
    rows = {}
    for p in found:
        start = int(p.get_array("time")[0].astype("int64"))
        names = p.get_array("channel").to_pylist()
        of = {(start, name): row for name, row in zip(names, p.data, strict=True)}
        assert len(of) == len(names) and not of.keys() & rows.keys()
        rows |= of
    return rows


#: Who is annotated when (s), from records (first the other instrument, then the
#: one that comes first) and keywords.
ANNOTATED = {
    "both shorter than a window, but for resampling": (
        records(BH, 0, 60, 40.0) + records(HH, 2, 57),
        dict(model="eqtransformer"),
        [(5, 54.99)],
    ),
    "shorter than a window once resampled": (
        [record("BHZ", 0, 100, 40.0), record("HHZ", 30, 30 + 3753 / 125, 125.0)],
        {},
        [(2.5, 97.49)],
    ),
    "strict, and horizontals that end": (
        [*records(BH, 0, 120, 40.0), record("HHZ", 0, 120), *records(HH[1:], 0, 20)],
        dict(strict=True),
        [(2.5, 117.49)],
    ),
    "files that do not follow each other": (
        [record("BHZ", 0, 120, 40.0)]
        + [record("HHZ", 20.003 * k, 20.003 * k + 20) for k in range(6)],
        {},
        [(2.5, 117.49)],
    ),
    "wide blinding": (
        records(("HNZ", "HNN", "HNE"), 0, 31) + records(HH, 0, 31),
        dict(blinding=(8, 8)),
        [(8, 22.99)],
    ),
    "wide blinding in a long record": (
        [record("HNZ"), record("HHZ", 100, 131)],
        dict(blinding=(8, 8)),
        [(8, 107.99), (108, 122.99), (123, 291.99)],
    ),
    **{
        f"from {rate:g} Hz on to 100 Hz": (
            [record("HNZ", 0, 155), *records(HH, 0, 60, rate)],
            {},
            [(2.5, 57.49), (57.5, 152.49)],
        )
        for rate in (10.0, 20.0, 40.0, 200.0)
    },
    "not on the grid of 1970": (
        [record("HNZ"), record("HHZ", 100.02, 200.02)],
        {},
        [(2.5, 102.51), (102.52, 197.51), (197.52, 297.49)],
    ),
}


@pytest.mark.parametrize("case", ANNOTATED.values(), ids=ANNOTATED)
def test_each_time_is_annotated_once(synthetic, case):
    """As the model sees the records: at its rate, with its windows."""
    patches, keywords, want = case
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        call = dict(model="phasenet", weights="synthetic") | keywords
        found = model_characteristic(seis.Spool(patches), **call)
    rows, spans = rows_of(found), []
    for start, name in sorted(rows):
        if name.endswith("_P"):
            first = (start - int(T0.astype("int64"))) / S
            spans.append((first, first + (len(rows[start, name]) - 1) / 100))
    assert np.array(spans).round(3).tolist() == [list(x) for x in want]


# ------------------------------------------------------------ SeisBench models


class Model:
    """A SeisBench model object."""

    component_order = "ZNE"
    sampling_rate = 100.0

    def annotate(self, stream, **kwargs):
        self.given = stream
        return stream[:0]

    def classify(self, stream, **kwargs):
        self.given = stream
        return types.SimpleNamespace(picks=[], detections=[])


@pytest.mark.parametrize(
    "function",
    [
        model_pick,
        model_detection,
        model_characteristic,
        lambda st, model: seisbench.pick(model, st),
        lambda st, model: seisbench.characteristic(model, st),
    ],
)
def test_a_seisbench_model_gets_all_and_seis_warns(monkeypatch, function):
    module = types.ModuleType("seisbench")
    module.__version__ = "0.13.0"
    monkeypatch.setitem(sys.modules, "seisbench", module)
    model = Model()
    one = [*records(HH), record("LOG")]
    silent(function, seis.Spool(one), model)
    assert len(model.given) == 4
    both = seis.Spool(one + records(("LHZ", "LHN", "LHE"), rate=1.0))
    with pytest.warns(ModelComponentsWarning, match=r"XX\.A\. \(HH, LH\)") as caught:
        function(both, model)
    assert len(caught) == 1 and len(model.given) == 7
