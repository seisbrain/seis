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
from hypothesis import given
from hypothesis import strategies as hs

import seis
from seis.core import _lanes
from seis.pick import (
    _channels,
    model_characteristic,
    model_detection,
    model_pick,
    seisbench,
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


def record(channel, first=0.0, last=300.0, rate=100.0, station="A", seed=0):
    """Noise with a burst every 17 s, from `first` to `last` (s)."""
    n = round((last - first) * rate)
    time = first + np.arange(n) / rate
    size = 1 + 40 * np.maximum(0, np.sin(time * 2 * np.pi / 17)) ** 30
    noise = np.random.default_rng([seed, *channel.encode()]).standard_normal(n)
    start = T0 + np.timedelta64(round(first * S), "ns")
    coords = {
        "time": seis.get_coord(
            start=start, step=np.timedelta64(round(S / rate), "ns"), shape=n
        ),
        "seed_channel": ("channel", [channel]),
    }
    attrs = {"network": "XX", "station": station}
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
    coords = {"time": patch.get_coord("time"), "seed_channel": ("channel", ["LOG"] * 2)}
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


def read_of(*patches, model="phasenet", **values):
    """What a model reads: channel, first and last second, in order; and the
    warnings."""
    entry, settings = entry_of(model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lanes = _channels.lanes_for(entry, settings | values, seis.Spool(patches))
    assert {w.category for w in caught} <= {ChannelSkippedWarning}
    t0 = T0.astype("int64")
    spans = zip(lanes.channel, lanes.start, lanes.end, strict=True)
    read = sorted((c, (a - t0) / S, (b - t0) / S) for c, a, b in spans)
    return read, [str(w.message) for w in caught]


def entry_of(model):
    from seis.pick import weights as W

    entry = W._entry(model, "original")[2]
    blinding = tuple(round(b * 100) for b in entry["defaults"]["blinding"])
    return entry, entry["defaults"] | {"blinding": blinding}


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
    "by code": (("EHZ", "EHN", "EHE"), 125.0, HH, 100.0),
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


@pytest.mark.parametrize(
    ("model", "window"), [("phasenet", 30.01), ("eqtransformer", 60)]
)
def test_records_shorter_than_a_window_take_over_nothing(model, window):
    """A triggered record that the model cannot pick."""
    bh = records(BH, rate=40.0)
    for length, taken in ((window - 0.1, False), (window + 0.1, True)):
        hh = records(HH, 120, 120 + length)
        read, said = read_of(*bh, *hh, model=model)
        assert {c[:2] for c, *_ in read} == ({"BH", "HH"} if taken else {"BH"})
        assert len(said) == 1
        # Alone there it is read, so that the warning on it comes.
        read, said = read_of(*records(BH, 0, 100, 40.0), *hh, model=model)
        assert {c[:2] for c, *_ in read} == {"BH", "HH"} and not said


def test_files_that_follow_each_other_are_one_record():
    """Ten files of 12 s, one of which lacks in one channel."""
    hh = [record(c, 100 + 12 * k, 112 + 12 * k) for c in HH for k in range(10)]
    read, _ = read_of(*records(BH, rate=40.0), *hh[:-1])
    assert len([c for c, *_ in read if c in HH]) == 29
    assert [r[1:] for r in read if r[0] == "BHZ"] == [(0, 104.975), (215, 299.975)]


def test_a_rest_shorter_than_a_window_is_not_read(synthetic):
    """Nor warned about: 20 s before, between and after two records."""
    hh = records(HH, 20, 130) + records(HH, 150, 280)
    read, said = read_of(*records(BH, rate=40.0), *hh)
    assert {c for c, *_ in read} == set(HH) and len(said) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModelDataSkippedWarning)
        warnings.simplefilter("ignore", ChannelSkippedWarning)
        both = seis.Spool(records(BH, rate=40.0) + hh)
        got = model_pick(both, weights="synthetic", p_threshold=0.05)
    assert same(got, model_pick(seis.Spool(hh), weights="synthetic", p_threshold=0.05))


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
        coords = {"time": bh[0].get_coord("time"), "seed_channel": ("channel", [*BH])}
        patch = seis.Patch(data, coords, bh[0].dims, dict(bh[0].attrs))
        spool = seis.Spool([patch, *hh])
    if kind == "files":
        for k, part in enumerate((bh, hh)):
            seis.Spool(part).write(tmp_path / f"{k}.mseed", "mseed")
        spool = seis.spool(sorted(tmp_path.glob("*.mseed")))
    waveforms = spool.to_obspy() if kind == "traces" else spool
    with pytest.warns(ChannelSkippedWarning, match=r"XX\.A\. \(HH, BH\)"):
        got = rows_of(model_characteristic(waveforms, **call))
    assert got.keys() == want.keys() and len(want) == 9
    assert all(np.array_equal(got[k], want[k]) for k in want)


def rows_of(found):
    """The samples of annotations by their first time (ns) and output."""
    rows = {}
    for p in found if isinstance(found, seis.Spool) else seis.spool(found):
        start = int(p.get_array("time")[0].astype("int64"))
        names = p.get_array("seed_channel").to_pylist()
        rows |= {(start, name): row for name, row in zip(names, p.data, strict=True)}
    return rows


@given(
    hs.lists(
        hs.tuples(
            hs.sampled_from(["HHZ", "BHZ", "ELZ"]),
            hs.integers(0, 60),
            hs.integers(1, 30),
        ),
        min_size=1,
        max_size=12,
    )
)
def test_one_instrument_at_each_time(drawn):
    """Any records (start and length in units of 10 s)."""
    patches = [record(c, 10 * a, 10 * (a + n), 1.0) for c, a, n in drawn]
    lanes = _lanes.lanes(seis.Spool(patches))
    window, blind = 45, 8
    _, parts = _channels._one_at_a_time(lanes, 1.0, window, blind)
    assert (parts[:, 1] >= 0).all() and (parts[:, 2] > 0).all()
    assert (parts[:, 1] + parts[:, 2] <= lanes.npts[parts[:, 0]]).all()
    at = {c: np.zeros(1000, dtype=bool) for c in ("ELZ", "HHZ", "BHZ")}
    given_at = {c: x.copy() for c, x in at.items()}
    t0 = T0.astype("int64")
    for lane, first, count in parts.tolist():
        k = (lanes.start[lane] - t0) // S + first
        at[lanes.channel[lane]][k : k + count] = True
    for c, a, n in drawn:
        given_at[c][10 * a : 10 * (a + n)] = True
    for c, read in at.items():
        assert (read <= given_at[c]).all()
    # (as fast all three: high gain comes first, then by code)
    long = {c: stretches(at[c], window) for c in ("BHZ", "HHZ", "ELZ")}
    assert (at["BHZ"] >= stretches(given_at["BHZ"], window)).all()
    for one, two in itertools.combinations(long.values(), 2):
        assert max((b - a for a, b in runs(one & two)), default=0) <= blind
    # What nobody reads is too short for the model.
    lost = np.any([*given_at.values()], axis=0) & ~np.any([*at.values()], axis=0)
    assert max((b - a for a, b in runs(lost)), default=0) < window


def runs(mask):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask, [0]])))
    return list(zip(edges[::2], edges[1::2], strict=True))


def stretches(mask, window):
    out = np.zeros_like(mask)
    for a, b in runs(mask):
        out[a:b] = b - a > window
    return out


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
