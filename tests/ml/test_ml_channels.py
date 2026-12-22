"""What the pickers read of a station with many channels: the model's
components, at rates at which it finds something, and one instrument at a
time."""

from __future__ import annotations

import itertools
import sys
import types
import warnings

import numpy as np
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as hs

import seis
from seis.core import _lanes
from seis.pick import (
    _channels,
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


def test_the_other_instrument_is_read_where_the_first_has_no_record():
    """And for the seconds at the ends of a stretch that the model does not
    predict: 2.5 s at either end of a window of PhaseNet, 5 s of
    EQTransformer."""
    hh = records(HH, 100, 200) + records(HH, 200, 250) + records(HH, 400, 900)
    bh = records(BH, 0, 600, 40.0) + records(BH, 600, 800, 40.0)
    for model, blind in (("phasenet", 5), ("eqtransformer", 10)):
        read, [said] = read_of(*bh, *hh, model=model)
        assert "XX.A. (HH, BH)" in said
        of_hh = [r[1:] for r in read if r[0] == "HHZ"]
        assert of_hh == [(100, 199.99), (200, 249.99), (400, 899.99)]
        want = [(0, 100 + blind), (249.99 - blind, 400 + blind)]
        for channel in BH:
            parts = [r[1:] for r in read if r[0] == channel]
            # (to the sample, which is 25 ms)
            assert np.allclose(parts, want, atol=0.0251, rtol=0)
    read, _ = read_of(*bh, *hh, blinding=(0, 0))
    assert ("BHZ", 0.0, 99.975) in read


def test_the_choice_by_the_rates_that_files_state(synthetic):
    """All instruments of a station on a clock that is 5 s a day late."""
    hh = records(HH, 100, 400, 99.994, stated=100.0)
    bh = records(BH, 0, 600, 39.9976, stated=40.0)
    other = records(("HNZ", "HNN", "HNE"), 0, 600, 199.988, stated=200.0)
    read, [said] = read_of(*other[:1], *bh, *hh)
    assert "XX.A. (HH, BH, HN)" in said
    spans = {c: [r[1:] for r in read if r[0] == c] for c in ("HHZ", "BHZ", "HNZ")}
    want = {"HHZ": [(100, 400)], "BHZ": [(0, 105), (395, 600)], "HNZ": []}
    for channel, parts in spans.items():
        assert np.allclose(parts, want[channel], atol=0.05, rtol=0)
    [alone] = silent(model_characteristic, seis.Spool(hh), weights="synthetic")
    with pytest.warns(ChannelSkippedWarning):
        both = model_characteristic(seis.Spool(bh + hh), weights="synthetic")
    _, among, _ = sorted(both, key=lambda p: p.get_array("time")[0])
    assert np.array_equal(among.data, alone.data)
    apart = among.get_array("time") - alone.get_array("time")
    # (seis-ml takes the differences of times in whole microseconds, as ObsPy)
    assert np.abs(apart.astype("int64")).max() <= 1000


@pytest.mark.parametrize(
    ("model", "window"), [("phasenet", 30.01), ("eqtransformer", 60)]
)
def test_records_shorter_than_a_window_take_over_nothing(model, window):
    """Triggered records that the model cannot pick: the other is read there."""
    bh = records(BH, rate=40.0)
    alone = [r for r in read_of(*bh)[0] if r[0] == "BHZ"]
    for length, taken in ((window - 0.01, False), (window, True)):
        hh = records(HH, 120, 120 + length)
        read, said = read_of(*bh, *hh, model=model)
        assert ([r for r in read if r[0] == "BHZ"] == alone) is not taken
        # (it is given too, so that the warning on it comes)
        assert {c for c, *_ in read} == {*BH, *HH} and len(said) == taken


def test_files_that_follow_each_other_are_one_record():
    """Ten files of 12 s, one of which lacks in one channel."""
    hh = [record(c, 100 + 12 * k, 112 + 12 * k) for c in HH for k in range(10)]
    read, _ = read_of(*records(BH, rate=40.0), *hh[:-1])
    assert len([c for c, *_ in read if c in HH]) == 29
    assert [r[1:] for r in read if r[0] == "BHZ"] == [(0, 104.975), (215, 299.975)]


def test_a_rest_shorter_than_a_window_is_not_read(synthetic):
    """19 s before, between and after two records: the warning says for how long
    nothing is picked that the other alone would give."""
    hh = records(HH, 19, 130) + records(HH, 149, 281)
    read, [said] = read_of(*records(BH, rate=40.0), *hh)
    assert {c for c, *_ in read} == set(HH)
    # (19 s, and the 2.5 s of a record that the model does not predict)
    assert "XX.A. (HH, BH; 62 s not picked)" in said
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelDataSkippedWarning)
        warnings.simplefilter("ignore", ChannelSkippedWarning)
        both = seis.Spool(records(BH, rate=40.0) + hh)
        got = model_pick(both, weights="synthetic", p_threshold=0.05)
    assert same(got, model_pick(seis.Spool(hh), weights="synthetic", p_threshold=0.05))


def test_the_seconds_not_picked_are_counted_once():
    """Beside two instruments at rest, and of one that has a window elsewhere."""
    hh = records(HH, 0, 100) + records(HH, 110, 200) + records(HH, 260, 400)
    others = records(BH, 0, 400, 40.0) + records(("HNZ", "HNN", "HNE"), 0, 150)
    _, [said] = read_of(*hh, *others)
    assert "XX.A. (HH, HN, BH; 15 s not picked)" in said
    _, [said] = read_of(*hh[:3], *hh[6:], *others)
    assert said.endswith("XX.A. (HH, HN, BH)")


def test_channels_of_one_letter():
    patches = records("ZNE", 0, 100) + records(BH, 0, 300, 40.0)
    read, [said] = read_of(*patches)
    assert {c for c, *_ in read} == {*"ZNE", *BH} and "XX.A. (E/N/Z, BH)" in said


def test_records_at_odds_are_named(synthetic):
    """Nobody is read for them: the choice sees the times, not the samples."""
    hh = records(HH, 0, 100) + records(HH, 90, 200, seed=1) + records(HH, 210, 300)
    both = seis.Spool(records(BH, rate=40.0) + hh)
    for find in (model_pick, model_characteristic):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            found = find(both, weights="synthetic")
        of = [w for w in caught if w.category is ModelDataSkippedWarning]
        [said] = [str(w.message) for w in of]
        assert said.startswith("3 channel(s) had overlapping records that disagreed")
        assert all(f"XX.A..{c} (200 s)" in said for c in HH)
    starts = [p.get_array("time")[0] for p in found]
    assert starts == [T0 + np.timedelta64(212_500, "ms")]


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
    first, last = (T0 + np.timedelta64(ms, "ms") for ms in (104_990, 214_990))
    cut = [p.select(time=(None, first)) for p in bh]
    cut += [p.select(time=(last, None)) for p in bh]
    want = {}
    for alone in (cut, hh):
        want |= rows_of(model_characteristic(seis.Spool(alone), **call))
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
    with pytest.warns(ChannelSkippedWarning, match=r"XX\.A\. \(HH, BH\)"):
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
        [(8, 107.49), (108, 122.99), (123.52, 291.99)],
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


def at_odds(drawn):
    """The instruments with records of one channel that overlap and are not, or
    not always, taken to be the same samples: those beside each other's samples,
    and in a channel of several rates, where the first record of all says what
    is (PORTING.md, 10)."""
    rates = {c: {r for d, _, _, r in drawn if d == c} for c, *_ in drawn}
    spans = [(c, a, a + round(max(n, 2 / r) * r) / r, r) for c, a, n, r in drawn]
    return {
        c[:2]
        for (c, a, end, r), (d, b, *_) in itertools.permutations(spans, 2)
        if c == d and a <= b < end and (len(rates[c]) > 1 or (b - a) * r % 1)
    }


@example([("HHZ", 0, 1, 0.5), ("HHZ", 0, 69, 1.0), ("BHZ", 0, 45, 1.0)], 11, False)
@example(
    [
        ("HHZ", 98, 134, 0.5),
        ("HHZ", 229, 1, 0.5),
        ("BHZ", 232, 45, 1.0),
        ("ELZ", 47, 51, 0.5),
    ],
    0,
    False,
)
@example([("HHZ", 0, 45, 1.0), ("ELZ", 0, 101, 1.25)], 0, False)
@example(
    [
        ("HHZ", 0, 1, 0.5),
        ("HHZ", 91, 68, 2.0),
        ("BHZ", 0, 46, 0.5),
        ("ELZ", 0, 112, 0.5),
    ],
    0,
    False,
)
@given(
    hs.lists(
        hs.tuples(
            hs.sampled_from(["HHZ", "HHN", "BHZ", "ELZ"]),
            hs.integers(0, 600),
            hs.integers(1, 300),
            hs.sampled_from([0.5, 1.0, 1.0, 1.25, 2.0]),
        ),
        min_size=1,
        max_size=12,
    ),
    hs.integers(0, 20),
    hs.booleans(),
)
def test_one_instrument_at_each_time(drawn, blind, strict):
    """Any records (start and length in s), for a model at 1 Hz."""
    window = 45
    _, _, entry = weights._entry("phasenet", "original")
    entry = entry | dict(in_samples=window, sampling_rate=1.0, component_order="ZN")
    values = entry["defaults"] | dict(overlap=0, blinding=(blind, blind), strict=strict)
    pipeline = _model._pipeline(entry, values)
    lanes = _lanes.lanes(
        seis.Spool([record(c, a, a + max(n, 2 / r), r) for c, a, n, r in drawn])
    )

    def annotated(lanes):
        """When each instrument is, from the first sample to the last."""
        out = {c: np.zeros(1000 * 4) for c in ("HH", "BH", "EL")}
        for code, at in out.items():
            of = lanes.take(np.array([c[:2] == code for c in lanes.channel], bool))
            given = of, of.rate, of.start, of.npts
            found = np.stack(_channels._stretches(*given, pipeline), axis=1)
            for a, b in (found - T0.astype("int64")) / S:
                at[round(4 * (a + blind)) : round(4 * (b - 1 - blind)) + 1] += 1
        return out

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            alone = annotated(lanes)
        except ValueError:  # (records of one channel that follow at another rate)
            assume(False)
        try:
            read = _channels.one_at_a_time(lanes, lanes.rate, lanes.start, pipeline)
            together = annotated(read)
        except ValueError:  # (what is left of two records at odds may follow so)
            assert at_odds(drawn)
            return
    assert np.sum([*together.values()], axis=0).max() <= 1
    # Records of one channel at odds are left out whole. What the cut leaves of
    # one no longer overlaps the other, and is read: more than alone.
    sound = {c[:2] for c, *_ in drawn} - at_odds(drawn)
    for code in sound:
        at = alone[code]
        if max(r for c, _, _, r in drawn if c[:2] == code) > 1:
            # A record is resampled from where it is cut, so its last sample at
            # the model's rate may lie up to a sample later, within the record.
            at = np.maximum(at, np.roll(at, 3))
        assert (together[code] <= at).all()
    # What nobody is read for is the rest of a record shorter than a window. One
    # whose samples are not the model's loses up to one of them at either end.
    sure = np.any([alone[code] for code in sound], axis=0)
    lost = sure & ~np.any([*together.values()], axis=0)
    off = [1 / r for c, _, _, r in drawn if c[:2] in sound and r not in (1, 2)]
    longest = window + 2 * blind + 2 * max(off, default=0)
    assert max((b - a for a, b in runs(lost)), default=0) <= 4 * longest


def runs(mask):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask, [0]])))
    return list(zip(edges[::2], edges[1::2], strict=True))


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
