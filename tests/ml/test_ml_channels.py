"""What the pickers read of a station with many channels: the model's
components, at rates at which it finds something, and each instrument by
itself."""

from __future__ import annotations

import sys
import types
import warnings

import numpy as np
import obspy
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
from seis.warnings import MissingWaveformWarning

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
        "channel": ("channel", [channel]),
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
    assert {w.category for w in caught} <= {MissingWaveformWarning}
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
    with pytest.warns(MissingWaveformWarning) as caught:
        got = model_pick(seis.Spool(records(HH) + slow), model, **call)
    assert same(got, want)
    [warning] = caught
    said = str(warning.message)
    assert said.startswith("4 channel(s) left out, as the model finds nothing at 2 Hz")
    assert "XX.B..HHZ" in said and "XX.C..HHZ" in said and "XX.A" not in said
    # (a vertical alone at 1 Hz is not missed, the horizontals are picked)
    read, said = read_of(record("HHZ", rate=1.0), *records(HH[1:]))
    assert {c for c, *_ in read} == {"HHN", "HHE"} and len(said) == 1


def spool_of(kind, parts, tmp_path):
    """The records of some instruments, a list each, in one of several forms."""
    patches = [p for part in parts for p in part]
    if kind == "patch":  # (the channels of the last instrument in one)
        last = parts[-1]
        coords = {
            "time": last[0].get_coord("time"),
            "channel": ("channel", [p.get_array("channel").tolist()[0] for p in last]),
        }
        data = np.concatenate([p.data for p in last])
        one = seis.Patch(data, coords, last[0].dims, dict(last[0].attrs))
        patches = [p for part in parts[:-1] for p in part] + [one]
    if kind == "files":
        for k, part in enumerate(parts):
            part = seis.spool(seis.Spool(part).to_obspy())  # (which gives them ids)
            part.write(tmp_path / f"{k}.mseed", "mseed")
        return seis.spool(sorted(tmp_path.glob("*.mseed")))
    return seis.Spool(patches).to_obspy() if kind == "traces" else seis.Spool(patches)


@pytest.mark.parametrize("model", ["phasenet", "eqtransformer"])
@pytest.mark.parametrize("kind", ["patches", "patch", "files", "traces"])
def test_each_instrument_is_picked_by_itself(synthetic, tmp_path, kind, model):
    """The table and the probabilities of several are those of each alone, and
    say which: at other rates, with other components, over a part of the time."""
    parts = {
        "HH": records(HH, 100, 220),
        "HN": records(("HNZ", "HNN", "HNE"), 0, 300, 200.0),
        "EH": records(("EHZ",), 0, 300),
        "BH": records(BH, 0, 300, 125.0),
    }
    spool = spool_of(kind, [*parts.values()], tmp_path)
    call = dict(model=model, weights="synthetic")
    low = dict(p_threshold=0.05, s_threshold=0.05)
    new = ["resource_id", "creation_time"]
    got = silent(model_pick, spool, **call, **low).drop(columns=new)
    assert set(got["channel"]) == set(parts)
    probabilities = silent(model_characteristic, spool, **call)
    for code, part in parts.items():
        alone = model_pick(seis.Spool(part), **call, **low).drop(columns=new)
        of = got[got["channel"] == code].reset_index(drop=True)
        assert len(of) and of.equals(alone)
        alone = model_characteristic(seis.Spool(part), **call)
        assert same(probabilities.select(instrument=code), alone)
    order = [*got[["time", "channel", "phase_hint"]].itertuples(index=False)]
    assert order == sorted(order)


def test_channels_of_one_letter(synthetic):
    """Their instrument has no code."""
    patches = records("ZNE", 0, 100) + records(BH, 0, 300, 40.0)
    got = silent(model_pick, seis.Spool(patches), weights="synthetic", p_threshold=0.05)
    assert set(got["channel"]) == {"", "BH"}


def test_records_at_odds_are_named(synthetic):
    """They are left out of their instrument, and change no other."""
    hh = records(HH, 0, 100) + records(HH, 90, 200, seed=1) + records(HH, 210, 300)
    bh = records(BH, rate=40.0)
    for find in (model_pick, model_characteristic):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            both = find(seis.Spool(bh + hh), weights="synthetic")
        [said] = [str(w.message) for w in caught]
        assert said.startswith("3 channel(s) had overlapping records that disagreed")
        assert all(f"XX.A..{c} (200 s)" in said for c in HH)
    alone = model_characteristic(seis.Spool(bh), weights="synthetic")
    assert same(both.select(instrument="BH"), alone)
    [of_hh] = both.select(instrument="HH")
    first, last = of_hh.get_array("time")[[0, -1]] - T0
    assert first >= np.timedelta64(210, "s") and last <= np.timedelta64(300, "s")


# ------------------------------------------------------------ SeisBench models


class Model:
    """A SeisBench model object that finds one thing at each station."""

    sampling_rate = 100.0

    def __init__(self, component_order="ZNE"):
        self.component_order, self.given = component_order, []

    def sites(self, stream):
        self.given.append([tr.stats.channel for tr in stream])
        return {(tr.stats.station, tr.stats.location): tr.stats for tr in stream}

    def annotate(self, stream, **kwargs):
        out = stream[:0]
        for stats in self.sites(stream).values():
            header = {k: stats[k] for k in ("network", "station", "starttime")}
            header |= {"channel": "PhaseNet_P", "sampling_rate": 100.0}
            out.append(obspy.Trace(np.zeros(9, "f4"), header))
        return out

    def classify(self, stream, **kwargs):
        found = [
            types.SimpleNamespace(
                trace_id=f"XX.{station}.{location}",
                start_time=stats.starttime,
                end_time=stats.starttime + 1,
                peak_time=stats.starttime,
                peak_value=0.5,
                phase="P",
            )
            for (station, location), stats in self.sites(stream).items()
        ]
        return types.SimpleNamespace(picks=found, detections=found)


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
def test_a_seisbench_model_gets_one_instrument_at_a_time(monkeypatch, function):
    module = types.ModuleType("seisbench")
    module.__version__ = "0.13.0"
    monkeypatch.setitem(sys.modules, "seisbench", module)
    lh = ("LHZ", "LHN", "LHE")
    waveforms = [
        *records(HH),
        *records(lh, rate=1.0),
        *records(("HDH", "LOG")),
        *records(HH, station="B"),
        record("HDH", station="C"),
    ]
    for order, given in {
        "ZNE": [[*HH, *HH], [*lh]],
        # (a hydrophone goes with each, or is alone at its station)
        "Z12H": [["HDH"], [*HH, "HDH", *HH], [*lh, "HDH"]],
    }.items():
        model = Model(order)
        found = silent(function, seis.Spool(waveforms), model)
        assert model.given == given
        want = [("A", "HH"), ("A", "LH"), ("B", "HH"), ("C", "HD")][
            : 4 - (order == "ZNE")
        ]
        if isinstance(found, seis.Spool):
            found = [
                (*p.get_array("station").tolist(), p.attrs["instrument"]) for p in found
            ]
        else:
            found = [*zip(found["station"], found["channel"], strict=True)]
        assert sorted(found) == want
