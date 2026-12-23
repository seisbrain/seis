"""
The self-test: a small case of most programs, in a few seconds.

Every check calls seis's public API as a user would, on the example data
(`seis.examples`) or on a few synthetic signals, and compares the result
with the known truth. Nothing is downloaded, no original program runs, and
ObsPy is not needed.
"""

from __future__ import annotations

import importlib
import importlib.util
import platform
import sys
import tempfile
import time
import traceback
import warnings
from collections.abc import Callable
from functools import cached_property
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from seis.exceptions import _SelfTestFailed, _SelfTestSkipped

#: The developer docs page on running the full test suite.
TESTS_URL = "https://seisbrain.github.io/seis/developers/tests.html"

#: The columns of the result, one row per check.
COLUMNS = ("check", "status", "duration", "detail", "error")


def _expect(condition, message: str) -> None:
    """Fail the check with ``message`` unless ``condition`` holds (works
    under ``python -O``, unlike ``assert``)."""
    if not condition:
        raise _SelfTestFailed(message)


class _Data:
    """The datasets the checks share, made on first use. A dataset that
    fails to build fails every check that uses it, and only those."""

    @cached_property
    def example(self):
        from seis import examples

        return examples.load()

    @cached_property
    def located(self):
        """The example located by Hypoinverse, where relocation and
        mechanisms start, as in the tutorial."""
        import seis.locate.hypoinverse as hypo

        ex = self.example
        return hypo.locate(ex.catalog, ex.inventory, ex.model)

    @cached_property
    def source(self):
        from seis import examples

        return examples.make_source(n_events=2, n_stations=4, mw=(2.5, 3.5))

    @cached_property
    def onsets(self):
        """A patch of three stations, 60 s of noise with an onset 30, 31 and
        32 s in, the second of negative polarity, and their true picks."""
        import seis

        rng = np.random.default_rng(0)
        t = np.arange(6000) / 100.0
        start, stations = np.datetime64("2024-01-01", "ns"), ["ON0", "ON1", "ON2"]
        onset, sign = 30.0 + np.arange(3), np.array([1.0, -1.0, 1.0])
        after = np.clip(t - onset[:, np.newaxis], 0.0, None)
        waves = 20.0 * np.sin(2 * np.pi * 6.0 * after) * np.exp(-after)
        patch = seis.Patch.from_timeseries(
            rng.normal(size=waves.shape) + sign[:, np.newaxis] * waves,
            start=start,
            step=0.01,
            channel=[f"XX.{station}..HHZ" for station in stations],
        )
        truth = pd.DataFrame(
            {
                "network": "XX",
                "station": stations,
                "location": "",
                "channel": "HHZ",
                "phase_hint": "P",
                "time": pd.Timestamp(start) + pd.to_timedelta(onset, unit="s"),
                "polarity": np.where(sign > 0, "positive", "negative"),
            }
        )
        return patch, truth


def _preferred(result) -> pd.DataFrame:
    """The preferred origin of each event, by event id, with the program
    that made it (the last part of its method id)."""
    from seis import core

    origins = core.to_tables(result).origins
    origins = origins[origins["preferred"]].set_index("event_id")
    return origins.assign(program=origins["method_id"].str.rsplit("/", n=1).str[-1])


def _location_errors(origins: pd.DataFrame, truth: pd.DataFrame) -> np.ndarray:
    """The distance (m) of each true event's origin in ``origins`` (by
    event id) from the truth."""
    from seis.core import geo

    missing = set(truth["event_id"]) - set(origins.index)
    _expect(not missing, f"{len(missing)} events have no preferred origin")
    o = origins.loc[truth["event_id"]]
    horizontal, _, _ = geo.gps2dist_azimuth(
        o["latitude"].to_numpy(),
        o["longitude"].to_numpy(),
        truth["latitude"].to_numpy(),
        truth["longitude"].to_numpy(),
    )
    errors = np.hypot(horizontal, o["depth"].to_numpy() - truth["depth"].to_numpy())
    _expect(np.isfinite(errors).all(), "an origin is not finite")
    return errors


def _perturbed(located):
    """The event tables of ``located`` with the preferred depths moved
    300 m up and down in turn: relocation must move them back."""
    from seis import core

    tables = core.to_tables(located)
    origins = tables.origins
    rows = origins.index[origins["preferred"]]
    shift = np.where(np.arange(len(rows)) % 2 == 0, 300.0, -300.0)
    origins.loc[rows, "depth"] = origins.loc[rows, "depth"] + shift
    return tables.replace(origins=origins)


def _pick_errors(found: pd.DataFrame, truth: pd.DataFrame) -> np.ndarray:
    """The time (s) from each true pick to the nearest found pick of its
    station."""
    errors = []
    for station, when in zip(truth["station"], truth["time"], strict=True):
        times = found.loc[found["station"] == station, "time"]
        _expect(len(times), f"no pick at {station}")
        errors.append((times - when).abs().min().total_seconds())
    return np.array(errors)


# The checks: each returns its one-line detail, raises _SelfTestFailed for a wrong
# result and _SelfTestSkipped when it cannot run here.


def _check_examples(data: _Data) -> str:
    ex, src = data.example, data.source
    events, stations = len(ex.catalog.events), len(ex.inventory.stations)
    picks = len(ex.catalog.picks)
    _expect(events == len(ex.truth) == 12, f"{events} events, not 12")
    _expect(stations == 16, f"{stations} stations, not 16")
    _expect(picks == 2 * 12 * 16, f"{picks} picks, not {2 * 12 * 16}")
    channels = [len(patch.data) for patch in src.waveforms]
    _expect(channels == [3] * 2 * 4, f"records of {channels} channels, not 8 of 3")
    return (
        f"{events} events, {stations} stations, {picks} picks; "
        f"{len(channels)} three-component records"
    )


def _check_processing(data: _Data) -> str:
    import seis

    rate, f = 100.0, 3.0
    t = np.arange(6000) / rate
    wave = np.sin(2 * np.pi * f * t)
    line = 5.0 + 0.3 * t
    raw = line + wave + np.sin(2 * np.pi * 30.0 * t)
    patch = seis.Patch.from_timeseries(raw, start="2024-01-01", step=1 / rate)
    left = np.abs(patch.update(data=line[None]).detrend("time").data).max()
    _expect(left < 1e-9, f"detrend leaves {left:.1e} of a line")
    band = patch.detrend("time").pass_filter(time=(1.0, 10.0))
    inner = slice(1000, -1000)  # 10 s off the ends
    off = float(np.abs(band.data[0] - wave)[inner].max())
    _expect(off < 1e-3, f"the sine in a trend and noise is off by {off:.1e}")
    area = band.integrate("time").detrend("time").data[0]
    want = -np.cos(2 * np.pi * f * t) / (2 * np.pi * f)
    integral = float(np.abs(area - want)[inner].max() / want.max())
    _expect(integral < 0.01, f"its integral is off by {integral:.1e}")
    # Hann ends of 5 % each, and the largest sample made 1
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(300) / 300)
    ends = np.concatenate([ramp, np.ones(5400), ramp[::-1]])
    tapered = np.abs(patch.taper(time=0.05).data[0] - ends * raw).max()
    _expect(tapered < 1e-9, f"taper is off by {tapered:.1e}")
    scaled = patch.normalize("time", norm="max").data[0]
    scale = np.abs(scaled - raw / np.abs(raw).max()).max()
    _expect(scale < 1e-12, f"normalize is off by {scale:.1e}")
    half = band.resample(time=2 / rate).data[0]
    _expect(len(half) == 3000, f"{len(half)} samples at half the rate, not 3000")
    resampled = float(np.abs(half - wave[::2])[500:-500].max())
    _expect(resampled < 1e-3, f"resampled, the sine is off by {resampled:.1e}")
    return (
        f"a sine out of a trend and noise to {off:.0e}, its integral to "
        f"{integral:.0e}, at half the rate to {resampled:.0e}"
    )


def _check_patches(data: _Data) -> str:
    import seis

    def channels(spool):
        """The samples by SEED id and start."""
        return {
            (name, patch.get_array("time")[0]): samples
            for patch in spool
            for name, samples in zip(
                patch.get_array("seed_id").tolist(), patch.data, strict=True
            )
        }

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "records.mseed"
        data.source.waveforms.write(path, "MSEED", file_version=3)
        back = channels(seis.spool(path).select(channel="HH[NE]"))
    written = channels(data.source.waveforms)
    horizontal = {key for key in written if key[0][-1] in "NE"}
    right = len(horizontal) == 16 and set(back) == horizontal
    _expect(right, f"selected {len(back)} channels, not the 16 horizontal ones")
    for key in back:
        same = np.array_equal(back[key], written[key])
        _expect(same, f"{key[0]} is not as it was written")
    return f"{len(back)} of {len(written)} channels read from miniSEED as written"


#: A seismometer of 1 Hz and 0.7 of critical damping, 400 V s/m, and a digitizer
#: of 1e6 counts/V, as StationXML.
_STATION = """<?xml version="1.0" encoding="UTF-8"?>
<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.2">
<Source>seis</Source><Created>2024-01-01T00:00:00Z</Created>
<Network code="XX"><Station code="A" startDate="2020-01-01T00:00:00Z">
<Latitude>40</Latitude><Longitude>-120</Longitude><Elevation>0</Elevation>
<Site><Name>A</Name></Site>
<Channel code="HHZ" locationCode="" startDate="2020-01-01T00:00:00Z">
<Latitude>40</Latitude><Longitude>-120</Longitude><Elevation>0</Elevation>
<Depth>0</Depth><SampleRate>100</SampleRate><Response>
<InstrumentSensitivity><Value>4e8</Value><Frequency>10</Frequency>
<InputUnits><Name>m/s</Name></InputUnits>
<OutputUnits><Name>count</Name></OutputUnits></InstrumentSensitivity>
<Stage number="1"><PolesZeros>
<InputUnits><Name>m/s</Name></InputUnits><OutputUnits><Name>V</Name></OutputUnits>
<PzTransferFunctionType>LAPLACE (RADIANS/SECOND)</PzTransferFunctionType>
<NormalizationFactor>1</NormalizationFactor>
<NormalizationFrequency>10</NormalizationFrequency>
<Zero number="0"><Real>0</Real><Imaginary>0</Imaginary></Zero>
<Zero number="1"><Real>0</Real><Imaginary>0</Imaginary></Zero>
<Pole number="0"><Real>{real}</Real><Imaginary>{imaginary}</Imaginary></Pole>
<Pole number="1"><Real>{real}</Real><Imaginary>-{imaginary}</Imaginary></Pole>
</PolesZeros><StageGain><Value>400</Value><Frequency>10</Frequency></StageGain></Stage>
<Stage number="2"><StageGain><Value>1e6</Value><Frequency>10</Frequency></StageGain>
</Stage></Response></Channel></Station></Network></FDSNStationXML>
"""


def _check_response(data: _Data) -> str:
    import seis

    w0, h = 2 * np.pi, 0.7
    xml = _STATION.format(real=-h * w0, imaginary=w0 * np.sqrt(1 - h * h))
    inventory = seis.read_inventory(BytesIO(xml.encode()))
    # a sine of 2 Hz and 1e-6 m/s, as the instrument records it
    w, t = 2 * np.pi * 2.0, np.arange(6000) / 100.0
    response = 4e8 * (1j * w) ** 2 / ((1j * w) ** 2 + 2 * h * w0 * (1j * w) + w0**2)
    counts = np.imag(1e-6 * response * np.exp(1j * w * t))
    patch = seis.Patch.from_timeseries(
        counts, start="2024-01-01", step=0.01, channel="XX.A..HHZ"
    )
    out = patch.remove_response(inventory, pre_filt=(0.5, 1.0, 8.0, 16.0))
    _expect(np.isfinite(out.data).all(), "a sample is not finite")
    off = float(np.abs(out.data[0] * 1e6 - np.sin(w * t))[1000:-1000].max())
    _expect(off < 1e-4, f"the ground velocity is off by {off:.1e}")
    _expect(out.attrs["data_units"] == "m/s", f"in {out.attrs['data_units']!r}")
    return f"the velocity of a sine through a 1 Hz seismometer to {off:.0e}"


def _late_picks(tables, seconds: float):
    """``tables`` with the picks of their second event ``seconds`` late."""
    picks = tables.picks
    late = picks["event_id"] == tables.events["event_id"].iloc[1]
    picks.loc[late, "time"] += pd.Timedelta(seconds, "s")
    return tables.replace(picks=picks)


def _check_correlation(data: _Data) -> str:
    import seis.waveform as wf
    from seis import locate

    src = data.source
    band = src.waveforms.pass_filter(time=(1.0, 15.0))
    # the second event's picks 50 ms late: the lags must take them back to
    # the true differential times (the example's events are tens of km apart)
    late = _late_picks(src.catalog, 0.05)
    cc = wf.correlation_differential_times(late, band, max_separation=100000.0)
    ct = locate.catalog_differential_times(src.catalog, max_separation=100000.0)
    key = ["event_id_1", "event_id_2", "network", "station", "phase"]
    both = cc.merge(ct, on=key, suffixes=("", "_true"))
    _expect(len(both) == len(ct) == len(cc) > 0, f"{len(cc)} of {len(ct)} measured")
    error = float(np.abs(both["dt"] - both["dt_true"]).max())
    lag = float(np.abs(both["lag"] + 0.05).max())
    _expect(error < 0.005, f"dt {error * 1000:.1f} ms from the truth")
    _expect(lag < 0.005, f"lag {lag * 1000:.1f} ms from the 50 ms put in")
    _expect(both["cc"].min() > 0.9, f"smallest cc {both['cc'].min():.2f}")
    ms = error * 1000
    return f"{len(cc)} pick pairs, picks 50 ms off: dt within {ms:.1f} ms of truth"


def _check_cluster(data: _Data) -> str:
    import seis.waveform as wf

    src = data.source
    vertical = src.waveforms.select(channel="HHZ")
    late = _late_picks(src.catalog, 0.05)
    windows = wf.trim_to(
        vertical.pass_filter(time=(1.0, 15.0)), late, pre=0.5, post=1.5
    )
    _expect(len(windows) == len(vertical), f"{len(windows)} of {len(vertical)} cut")
    clusters = wf.cluster(windows, max_lag=0.2)
    _expect(len(clusters.traces) == len(windows), "a window is missing")
    n = clusters.traces["cluster"].nunique()
    _expect(n == 1, f"{n} clusters of one waveform shape")
    # lined up, every reference time is the same time after its true P
    picks = src.catalog.picks
    true_p = picks.loc[picks["phase_hint"] == "P", "time"].to_numpy().astype(int)
    reference = clusters.traces["reference_time"].to_numpy("datetime64[ns]").astype(int)
    offsets = (reference[:, None] - true_p[None, :]) * 1e-9  # s
    after = offsets[np.arange(len(offsets)), np.abs(offsets).argmin(axis=1)]
    spread = float(after.max() - after.min())
    _expect(spread < 0.005, f"lined up to {spread * 1000:.1f} ms, not 1 sample")
    ms = spread * 1000
    return (
        f"{len(windows)} P windows, picks 50 ms off, 1 cluster: lined up to {ms:.1f} ms"
    )


def _check_dvv(data: _Data) -> str:
    import seis.waveform as wf
    from seis import examples

    truth = [0.004, -0.002]
    reference, current = examples.make_dvv_pair(dvv=truth)
    out = wf.stretching(
        reference, current, freqmin=0.5, freqmax=2.0, lag_window=(5.0, 60.0)
    )
    error = float(np.abs(out["dvv"].to_numpy() - truth).max())
    _expect(np.isfinite(error), "dv/v not finite")
    _expect(error < 1e-4, f"dv/v off by {error:.1e}")
    return f"stretching: {len(out)} dv/v values, error {error:.0e}"


def _check_slopes(data: _Data) -> str:
    import seis
    import seis.waveform as wf

    truth = 2e-4  # (s/m: 5 km/s)
    distance, time = np.arange(20) * 10.0, np.arange(400) * 1e-3
    phase = 2.0 * np.pi * 30.0 * (time - truth * distance[:, None])
    patch = seis.Patch.from_timeseries(
        np.sin(phase), start="2024-01-01", step=1e-3, distance=distance
    )
    slopes, _ = wf.local_slopes(patch, -5e-4, 5e-4, distance=80.0, time=0.05)
    error = float(np.nanmax(np.abs(slopes.data - truth)))
    _expect(error < 5e-6, f"slopes off by {error:.1e} s/m, not 5e-6")
    return f"{np.isfinite(slopes.data).sum()} local slopes, error {error:.0e} s/m"


def _check_io(data: _Data) -> str:
    import seis.io as sio
    from seis import core

    ex = data.example
    stations = core.channel_table(ex.inventory)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        sio.write_stations(ex.inventory, d / "stations.xml")
        _expect(
            sio.read_stations(d / "stations.xml").equals(stations),
            "StationXML stations changed",
        )
        sio.write_stations(stations, d / "stations.csv")
        _expect(
            sio.read_stations(d / "stations.csv").equals(stations),
            "CSV stations changed",
        )
        sio.write_velocity_model(ex.model, d / "model.csv")
        model = sio.read_velocity_model(d / "model.csv")
        _expect(
            isinstance(model, pd.DataFrame) and model.equals(ex.model),
            "CSV velocity model changed",
        )
        dt = ex.differential_times
        sio.write_differential_times(dt, d / "dt.parquet")
        _expect(
            sio.read_differential_times(d / "dt.parquet").equals(dt),
            "Parquet differential times changed",
        )
        sio.write_events(ex.catalog, d / "events.xml")
        picks = sio.read_events(d / "events.xml").picks
    before = ex.catalog.picks.set_index("resource_id")["time"]
    after = picks.set_index("resource_id")["time"]
    _expect(len(after) == len(before), f"{len(after)} of {len(before)} picks read")
    error = (after.loc[before.index] - before).abs().max()
    _expect(error <= pd.Timedelta("1us"), f"QuakeML pick times moved by {error}")
    return "stations (StationXML, CSV), model (CSV), dt (Parquet), QuakeML"


def _check_classic(data: _Data) -> str:
    from seis import pick

    patch, truth = data.onsets
    trig = _pick_errors(pick.trigger(patch, "recursive", on=3.5, off=1.5), truth)
    baer = _pick_errors(pick.baer(patch), truth)
    worst = max(trig.max(), baer.max())
    _expect(worst <= 0.05, f"a pick {worst:.2f} s from its onset")
    return f"STA/LTA and Baer: {len(truth)} onsets each, within {worst * 1000:.0f} ms"


def _check_filterpicker(data: _Data) -> str:
    from seis import pick

    patch, truth = data.onsets
    errors = _pick_errors(pick.filterpicker(patch), truth)
    _expect(errors.max() <= 0.05, f"a pick {errors.max():.2f} s from its onset")
    return f"{len(truth)} onsets picked within {errors.max() * 1000:.0f} ms"


def _check_polarity(data: _Data) -> str:
    from seis import pick

    patch, truth = data.onsets
    out = pick.polarity(patch, truth.assign(polarity=None))
    found = out.set_index("station").loc[truth["station"], "polarity"].tolist()
    _expect(
        found == truth["polarity"].tolist(),
        f"polarities {found}, not {truth['polarity'].tolist()}",
    )
    return f"{len(truth)} first motions, up and down, all right"


def _spike_network():
    """A PhaseNet whose weights are not trained but set by hand: P where the
    vertical component has a spike and S where the north component has one.
    The first layer's features go to the last over the uppermost skip
    connection. The layers below give zeros."""
    from seis._seis import ml

    slots = ml.template_slots("phasenet")
    state = {
        name: np.full(shape, name.endswith("running_var"), dtype=np.float32)
        for name, shape in zip(slots["name"], slots["shape"], strict=True)
    }
    two = np.arange(2)
    for layer in ("in_bn", "down_branch.0.1", "up_branch.3.3"):
        state[f"{layer}.weight"][two] = 1.0
    # the middle of a kernel's 7 samples; Z and N of the inputs E, N and Z
    state["inc.weight"][two, [2, 1], 3] = 1.0
    for layer in ("down_branch.0.0", "up_branch.3.2"):
        state[f"{layer}.weight"][two, two, 3] = 1.0
    # the outputs are noise, P and S
    state["out.weight"][two + 1, two] = 1.0
    state["out.bias"][0] = 10.0
    return ml.Network("phasenet", list(state), list(state.values()))


def _check_model_pick(data: _Data) -> str:
    import seis
    from seis.pick import _model

    waves = np.random.default_rng(0).normal(size=(3, 6000)).astype(np.float32)
    waves[0, 3000] = waves[1, 3450] = 100.0
    waves[2] *= 100.0  # (each component is normalised by itself)
    start = np.datetime64("2024-01-01", "ns")
    ids = [f"XX.ML..HH{component}" for component in "ZNE"]
    patch = seis.Patch.from_timeseries(waves, start=start, step=0.01, channel=ids)
    # (model_pick() but for the network, which it would download)
    given = ("phasenet", None, "model_pick", "pick", {}, patch)
    net, entry, values, lanes = _model._settings(*given, net=_spike_network())
    picks = _model._find(net, entry, values, "pick", lanes)
    found = picks[["phase_hint", "time"]].to_numpy().tolist()
    seconds = [(p, (t - pd.Timestamp(start)).total_seconds()) for p, t in found]
    truth = [("P", 30.0), ("S", 34.5)]
    _expect(seconds == truth, f"picks {seconds}, not {truth}")
    return "P and S at the samples of the spikes, by a network set by hand"


def _check_seisbench(data: _Data) -> str:
    spec = importlib.util.find_spec("seisbench")
    if spec is None or spec.origin is None:  # absent, or a bare seisbench/ folder
        raise _SelfTestSkipped("skipped (optional): seisbench is not installed")
    sbu = importlib.import_module("seisbench.util")  # a broken install fails
    import obspy

    from seis.pick import seisbench

    t0 = obspy.UTCDateTime(2024, 1, 1)
    picks = seisbench.picks_table(
        [
            sbu.Pick(
                "XX.A.",
                start_time=t0 + 1.9,
                end_time=t0 + 2.3,
                peak_time=t0 + 2.0,
                peak_value=0.9,
                phase="P",
            ),
            sbu.Pick(
                "XX.B.",
                start_time=t0 + 2.9,
                end_time=t0 + 3.3,
                peak_time=t0 + 3.0,
                peak_value=0.6,
                phase="S",
            ),
        ]
    )
    detections = seisbench.detections_table(
        [sbu.Detection("XX.C.", t0 + 1.0, t0 + 9.0, peak_value=0.8)]
    )
    _expect(
        picks["station"].tolist() == ["A", "B"]
        and picks["phase_hint"].tolist() == ["P", "S"]
        and picks["strength"].tolist() == [0.9, 0.6],
        "picks converted wrongly",
    )
    _expect(
        picks["time"].tolist()
        == [pd.Timestamp((t0 + 2.0).datetime), pd.Timestamp((t0 + 3.0).datetime)],
        "pick times converted wrongly",
    )
    _expect(
        detections["station"].tolist() == ["C"]
        and detections["time"].iloc[0] == pd.Timestamp((t0 + 1.0).datetime)
        and detections["end_time"].iloc[0] == pd.Timestamp((t0 + 9.0).datetime),
        "detection converted wrongly",
    )
    return f"{len(picks)} picks and {len(detections)} detection converted"


def _check_taup(data: _Data) -> str:
    from seis import taup

    distance = np.radians(30.0) * 6371000.0  # 30 degrees on iasp91's sphere
    out = taup.travel_times_arrays(
        [10000.0], [distance], phases=["P", "S"], velocity_model="iasp91"
    )
    names = out["phase"].to_pylist()
    _expect(names == ["P", "S"], f"arrivals {names}, not P and S")
    # ObsPy 1.5.2's obspy.taup, iasp91, 10 km deep, 30 degrees
    truth = np.array([368.7345094089297, 667.6449043197421])
    off = float(np.abs(out["time"] - truth).max())
    _expect(off < 1e-6, f"P and S {off:.1e} s from ObsPy's")
    return f"iasp91 P and S at 30 degrees within {off:.0e} s of ObsPy's"


def _check_surface(data: _Data) -> str:
    from seis import Patch, surface
    from seis.core import velocity

    # Rayleigh's own case: vp = sqrt(3) vs has c = sqrt(2 - 2 / sqrt(3)) vs
    rock = velocity.layered_model(
        [0.0], [np.sqrt(3.0) * 3000.0], [3000.0], density=[2700.0]
    )
    [c, _] = surface.dispersion(rock, [10.0]).velocity
    off = abs(c / (3000.0 * np.sqrt(2.0 - 2.0 / np.sqrt(3.0))) - 1.0)
    _expect(off < 1e-9, f"Rayleigh wave of a half-space {off:.1e} off")
    # a crust's Love waves: mu1 s1 tan(k h s1) = mu2 s2
    crust = velocity.layered_model(
        [0.0, 3e4], [6200.0, 8100.0], [3500.0, 4600.0], density=[2700.0, 3300.0]
    )
    love = surface.dispersion(crust, [5.0], wave="love", n_modes=3)
    c = love.velocity[love.velocity_type == "phase"].to_numpy()
    s1, s2 = np.sqrt((c / 3500.0) ** 2 - 1.0), np.sqrt(1.0 - (c / 4600.0) ** 2)
    k = 2.0 * np.pi / 5.0 / c
    stress = 2700.0 * 3500.0**2 * s1, 3300.0 * 4600.0**2 * s2
    off = np.arctan2(stress[1], stress[0]) + np.pi * np.arange(3) - k * 3e4 * s1
    off = float(np.abs(off).max())
    _expect(off < 1e-9, f"Love waves of a crust {off:.1e} rad off")
    # back from its curves to the crust, from a start model 10 % too fast
    curves = surface.dispersion(crust, np.geomspace(4.0, 40.0, 10))
    curves = curves[curves.velocity_type == "phase"]
    curves = curves.assign(uncertainty=curves.velocity * 1e-4)
    start = crust.assign(vs=crust.vs * 1.1)
    found, _ = surface.invert_dispersion(curves, start, vp_rule="fixed")
    off = float(np.abs(found.vs / crust.vs - 1.0).max())
    _expect(off < 1e-4, f"S velocities from dispersion curves {off:.1e} off")
    # an impulse that comes over 900 km in 300 s does so at every period
    start = "2024-01-01"
    record = Patch.from_timeseries(np.eye(1, 1200, 300), start=start, step=1.0)
    curve = surface.measure_dispersion(
        record, [10.0, 20.0, 40.0], distance=9e5, origin_time=start
    )
    off = float(np.abs(curve.velocity / 3000.0 - 1.0).max())
    _expect(len(curve) == 3 and off < 1e-6, f"measured velocities {off:.1e} off")
    return f"Rayleigh and {len(c)} Love modes as their equations have them"


def _check_specfem2d(data: _Data) -> str:
    import seis.simulate.specfem2d as sf2
    from seis.core import velocity
    from seis.test import line_source

    rock = {"vp": 3464.0, "vs": 2000.0, "density": 2300.0}
    model = velocity.layered_model([0.0], [3464.0], [2000.0], density=[2300.0])
    section = sf2.section(model, x=(0.0, 4000.0), bottom=2000.0)
    mesh = sf2.mesh(section, max_frequency=10.0)
    source = sf2.source(2000.0, 300.0, moment_tensor=[1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    receiver = pd.DataFrame({"x": [2500.0], "depth": [0.0]})
    patch = sf2.simulate(mesh, source, receiver, duration=0.7, quantity="displacement")
    time = (patch.get_array("time") - np.datetime64(0, "ns")) / np.timedelta64(1, "s")
    exact = line_source.garvin(time, 500.0, 300.0, **rock, frequency=4.0)
    exact = np.array([exact["up"], exact["x"]])
    off = float(np.linalg.norm(patch.data - exact) / np.linalg.norm(exact))
    _expect(off < 0.02, f"motion from an explosion {off:.1e} off")
    return f"Garvin's problem to {100 * off:.1f} %"


def _check_greens(data: _Data) -> str:
    from seis import greens
    from seis.greens import hspec96, qseis, wholespace

    grid: dict[str, Any] = {
        "source_depths": [8000.0],
        "distances": [5950.0, 6000.0, 6050.0],  # the station is at 6 km
        "sampling_rate": 20.0,
        "max_frequency": 1.0,
    }
    station = pd.DataFrame(
        {
            "network": "XX",
            "station": ["A"],
            "latitude": [0.0],
            "longitude": [np.degrees(6000.0 / 6371000.0)],
            "elevation": 0.0,
        }
    )

    def at_station(store, tensor, **source):
        source = greens.source(
            0.0, 0.0, 8000.0, "2024-01-01", moment_tensor=tensor, **source
        )
        [patch] = greens.seismograms(
            store, source, station, components="ZRT", interpolation="nearest"
        )
        return patch.data

    # what an explosion leaves behind 10 km away: M0 / (4 pi rho vp^2 r^2)
    rock = wholespace.compute(vp=6000.0, vs=3464.0, density=2700.0, **grid)
    left = at_station(rock, [1e15, 1e15, 1e15, 0.0, 0.0, 0.0])[:, -1]
    want = 1e15 / (4.0 * np.pi * 2700.0 * 6000.0**2 * 1e8) * np.array([0.8, 0.6, 0.0])
    off = float(np.abs(left - want).max() / want.max())
    _expect(off < 1e-6, f"displacement of an explosion {off:.1e} off")
    # two methods, one layered model
    model = pd.DataFrame(
        {
            "top": [0.0, 2000.0],
            "vp": [4500.0, 6000.0],
            "vs": [2600.0, 3464.0],
            "density": [2400.0, 2700.0],
            "qp": [300.0, 600.0],
            "qs": [150.0, 300.0],
        }
    )
    tensor = np.array([-0.4, 0.1, 0.3, 0.2, -0.5, 0.6]) * 1e15
    one, other = (
        at_station(
            engine.compute(model, duration=16.0, **grid),
            tensor,
            source_time_function="brune",
            duration=1.0,
        )
        for engine in (qseis, hspec96)
    )
    off = float(np.linalg.norm(one - other) / np.linalg.norm(other))
    _expect(off < 0.02, f"QSEIS and hspec96 differ by {100 * off:.1f} %")
    return f"QSEIS and hspec96 within {100 * off:.1f} % of each other"


def _check_detect(data: _Data) -> str:
    from seis import detect, examples

    ex = examples.make_swarm(4, 12, 3, duration=3600.0)
    band = ex.waveforms.pass_filter(time=(1.0, 10.0))
    detectors = detect.make_detectors(ex.catalog, band, pre=1.0, post=8.0)
    detectors = detect.set_thresholds(detectors, band)
    found = detect.associate(detect.scan(band, detectors), detectors, min_stations=3)
    new = found.origins.iloc[len(ex.catalog.events) :]
    apart = np.abs(new["time"].to_numpy()[:, None] - ex.truth["time"].to_numpy())
    error = apart.min(axis=1).max() / np.timedelta64(1, "s")
    event = ex.truth.iloc[apart.argmin(axis=1)]
    _expect(not event["known"].any(), "a known event was found again")
    of_all = f"{event['event_id'].nunique()} of 12"
    _expect(len(new) == len(set(event["event_id"])) > 3, f"{len(new)} events")
    _expect(error < 0.2, f"an origin time is {error:.2f} s from any true one")
    size = found.magnitudes["mag"].iloc[len(ex.catalog.events) :].to_numpy()
    off = float(np.abs(size - event["magnitude"].to_numpy()).max())
    _expect(off < 0.3, f"a magnitude is {off:.2f} off")
    return f"{of_all} hidden events found with 4 known ones, magnitudes to {off:.2f}"


def _check_octo(data: _Data) -> str:
    import seis.associate.octo as octo

    ex = data.example
    picks = ex.catalog.picks
    out = octo.associate(picks.drop(columns="event_id"), ex.inventory, ex.model)

    def groups(table):
        """The pick ids of each event, as a set of sets."""
        table = table.dropna(subset=["event_id"])
        by_event = table.groupby("event_id")["resource_id"]
        return {frozenset(ids) for _, ids in by_event}

    true, found = groups(picks), groups(out.picks)
    _expect(
        len(out.events) == len(true),
        f"{len(out.events)} events, not {len(true)}",
    )
    _expect(found == true, "the picks are not grouped as their true events")
    return f"{len(picks)} picks into {len(out.events)} events, each as the truth"


def _check_real(data: _Data) -> str:
    import seis.associate.real as real
    from seis import examples
    from seis.core import velocity

    # REAL takes constant velocities: the example's events in a half-space
    half_space = velocity.layered_model([0.0], [6000.0], [3500.0])
    ex = examples.make_synthetic(model=half_space)
    picks = ex.catalog.picks
    out = real.associate(
        picks.drop(columns="event_id"),
        ex.inventory,
        (6000.0, 3500.0),
        search_radius=40_000.0,
    )

    def groups(table):
        """The pick ids of each event, as a set of sets."""
        table = table.dropna(subset=["event_id"])
        by_event = table.groupby("event_id")["resource_id"]
        return {frozenset(ids) for _, ids in by_event}

    _expect(
        groups(out.picks) == groups(picks),
        "the picks are not grouped as their true events",
    )
    origins = out.origins.set_index("event_id")
    # each found event under the id of the true event whose picks it holds
    true_event = picks.set_index("resource_id")["event_id"]
    first = (
        out.picks.dropna(subset=["event_id"]).groupby("event_id")["resource_id"].first()
    )
    origins.index = true_event.loc[first.loc[origins.index]].to_numpy()
    errors = _location_errors(origins, ex.truth)
    _expect(errors.max() < 1000.0, f"an event {errors.max():.0f} m from the truth")
    return f"{len(out.events)} events as the truth, max error {errors.max():.0f} m"


def _check_hypoinverse(data: _Data) -> str:
    origins = _preferred(data.located)
    errors = _location_errors(origins, data.example.truth)
    _expect((origins["program"] == "hypoinverse").all(), "an event was not located")
    _expect(errors.max() < 100.0, f"an event {errors.max():.0f} m from the truth")
    return f"located {len(errors)} events, max error {errors.max():.0f} m"


def _check_nonlinloc(data: _Data) -> str:
    import seis.locate.nonlinloc as nll

    ex = data.example
    truth = ex.truth[:3]  # (three events: the grid search takes time)
    catalog = ex.catalog.select(truth["event_id"])
    origins = _preferred(nll.locate(catalog, ex.inventory, ex.model))
    errors = _location_errors(origins, truth)
    _expect((origins["program"] == "nonlinloc").all(), "an event was not located")
    _expect(errors.max() < 250.0, f"an event {errors.max():.0f} m from the truth")
    return f"located {len(errors)} events, max error {errors.max():.0f} m"


def _check_growclust(data: _Data) -> str:
    import seis.locate.growclust as grow
    from seis import locate

    ex = data.example
    start = _perturbed(data.located)
    dt = locate.catalog_differential_times(start)
    origins = _preferred(
        grow.relocate(start, ex.inventory, ex.model, differential_times=dt, fill_cc=1.0)
    )
    moved = ex.truth[
        ex.truth["event_id"].isin(origins.index[origins["program"] == "growclust"])
    ]
    _expect(len(moved) >= len(ex.truth) - 3, f"{len(moved)} of 12 events relocated")
    errors = _location_errors(origins, moved)
    _expect(errors.max() < 100.0, f"an event {errors.max():.0f} m from the truth")
    return (
        f"relocated {len(moved)} of {len(ex.truth)} events moved 300 m, "
        f"max error {errors.max():.0f} m"
    )


def _check_hypodd(data: _Data) -> str:
    import seis.locate.hypodd as hdd

    ex = data.example
    start = _perturbed(data.located)
    dt = hdd.ph2dt_differential_times(start, ex.inventory)
    origins = _preferred(
        hdd.relocate(start, ex.inventory, ex.model, differential_times=dt)
    )
    n = int((origins["program"] == "hypodd").sum())
    errors = _location_errors(origins, ex.truth)
    _expect(n == len(errors), f"{n} of {len(errors)} events relocated")
    _expect(errors.max() < 100.0, f"an event {errors.max():.0f} m from the truth")
    return f"relocated {n} events moved 300 m, max error {errors.max():.0f} m"


def _check_velocity(data: _Data) -> str:
    from seis import locate

    ex = data.example
    start = ex.model.assign(vp=1.04 * ex.model["vp"], vs=0.96 * ex.model["vs"])
    model, *_ = locate.invert_velocity_model(
        ex.catalog, ex.inventory, start, n_trials=0
    )
    _expect(
        (model["vp_resolution"] > 0.1).tolist() == [True, True, False, False],
        "the picks say something of other layers than the upper two",
    )
    off = np.abs(model[["vp", "vs"]] / ex.model[["vp", "vs"]] - 1.0)
    wrong = float(off[:2].max(None))
    _expect(wrong < 0.02, f"a velocity {100 * wrong:.1f} % from the truth")
    return f"two layers within {100 * wrong:.1f} % from a model 4 % off"


def _check_hash(data: _Data) -> str:
    import seis.source.hash as hash
    from seis import core, source

    ex = data.example
    result = hash.focal_mechanisms(data.located, ex.inventory, ex.model)
    fm = core.to_tables(result).focal_mechanisms
    fm = fm[fm["preferred"]]
    _expect(len(fm) == len(ex.truth), f"{len(fm)} of {len(ex.truth)} mechanisms")
    angles = source.kagan_angle(  # from the example's mechanism
        30.0, 60.0, 90.0, *(fm[k].to_numpy() for k in ("strike_1", "dip_1", "rake_1"))
    )
    worst = float(np.max(angles))
    _expect(worst < 30.0, f"a mechanism {worst:.0f} deg from the truth")
    return f"{len(fm)} mechanisms within {worst:.0f} deg of 30/60/90"


def _check_isola(data: _Data) -> str:
    import pandas as pd

    import seis.source.isola as isola
    from seis import core, greens, source
    from seis.greens import hspec96

    model = pd.DataFrame(
        {
            "top": [0.0, 4000.0],
            "vp": [5000.0, 6200.0],
            "vs": [2900.0, 3600.0],
            "density": [2500.0, 2800.0],
            "qp": [300.0, 600.0],
            "qs": [150.0, 300.0],
        }
    )
    stations = pd.DataFrame(
        {
            "network": "XX",
            "station": ["A", "B", "C", "D"],
            "latitude": [0.3, 0.0, -0.3, 0.0],
            "longitude": [0.0, 0.3, 0.0, -0.3],
            "elevation": 0.0,
        }
    )
    depths = [6000.0, 8000.0, 10000.0]
    store = hspec96.compute(  # the stations are 33.1 to 33.4 km away
        model,
        source_depths=depths,
        distances=[33000.0, 33250.0, 33500.0],
        sampling_rate=1.0,
        duration=110.0,
    )
    event = {"event_id": ["event"], "time": ["2024-01-01"], "depth": [8000.0]}
    event |= {"latitude": [0.0], "longitude": [0.0]}
    truth = source.double_couple_tensor(30.0, 60.0, 90.0, 1e15)
    src = greens.source(0.0, 0.0, 8000.0, "2024-01-01", moment_tensor=truth)
    spool = greens.seismograms(store, src, stations, quantity="velocity")
    out = isola.moment_tensors(
        core.EventTables(events=pd.DataFrame(event)),
        stations,
        None,
        spool,
        store=store,
        freqmin=0.02,
        freqmax=0.15,
        depths=depths,
        window_length=90.0,
        time_shift_min=-2.0,
        time_shift_max=2.0,
        n_samples=100,
        n_bootstrap=5,
    )
    mechanisms = out.focal_mechanisms
    _expect(len(mechanisms) == 1, f"{len(mechanisms)} moment tensors")
    (mt,) = mechanisms["moment_tensor"].iloc[0]
    plane = mechanisms[["strike_1", "dip_1", "rake_1"]].iloc[0]
    angle = float(source.kagan_angle(30.0, 60.0, 90.0, *plane))
    depth = out.origins.set_index("resource_id")["depth"][mt.derived_origin_id.id]
    _expect(depth == 8000.0, f"centroid at {depth:.0f} m")
    _expect(angle < 5.0, f"the tensor {angle:.1f} deg from the truth")
    _expect(
        mt.variance_reduction > 99.0,
        f"variance reduction {mt.variance_reduction:.1f} %",
    )
    return (
        f"centroid at 8 km, {angle:.1f} deg from 30/60/90, "
        f"VR {mt.variance_reduction:.1f} %"
    )


def _check_satsi(data: _Data) -> str:
    import seis.source.satsi as satsi

    # Faults that slip along their shear traction: S1 north, S2 down, S3 east.
    rng = np.random.default_rng(0)
    strike, dip = rng.uniform(0, 360, 40), rng.uniform(20, 90, 40)
    (sin, cos), (sin_d, cos_d) = (
        (np.sin(a), np.cos(a)) for a in (np.radians(strike), np.radians(dip))
    )
    along = np.stack([cos, sin, 0 * sin], axis=1)
    down = np.stack([-sin * cos_d, cos * cos_d, sin_d], axis=1)
    traction = np.cross(down, along) * [-1.0, 0.0, -0.4]  # phi = 0.4
    rake = np.degrees(
        np.arctan2(-(traction * down).sum(axis=1), (traction * along).sum(axis=1))
    )
    out = satsi.stress_tensor_arrays(
        strike, dip, rake, fault_plane_probability=1.0, n_bootstrap=200
    )
    error = min(out["s1_azimuth"] % 180, -out["s1_azimuth"] % 180)
    _expect(max(error, out["s1_plunge"]) < 10.0, f"S1 {error:.0f} deg from north")
    _expect(abs(out["phi"] - 0.4) < 0.1, f"phi {out['phi']:.2f}, not 0.4")
    return f"S1 {error:.1f} deg from the truth, phi {out['phi']:.2f} (truth 0.4)"


def _check_spectra(data: _Data) -> str:
    from seis import source

    src = data.source
    spec = source.spectra(src.catalog, src.waveforms)
    fits = source.fit_spectra(src.catalog, src.inventory, src.model, spec)
    params = source.source_parameters(fits).set_index("event_id")
    truth = src.truth.set_index("event_id")
    params = params.loc[truth.index]
    mw = np.abs(params["mw"].to_numpy() - truth["mw"].to_numpy()).max()
    fc = np.abs(params["fc"].to_numpy() / truth["fc"].to_numpy() - 1).max()
    _expect(np.isfinite([mw, fc]).all(), "Mw or fc not finite")
    _expect(mw < 0.1, f"Mw off by {mw:.2f}")
    _expect(fc < 0.1, f"corner frequency off by {fc:.0%}")
    return f"{len(params)} events: Mw within {mw:.2f}, fc within {fc:.0%}"


def _check_magnitudes(data: _Data) -> str:
    from seis import source

    src = data.source
    wa = source.wood_anderson(src.waveforms)
    cat = source.local_magnitudes(src.catalog, src.inventory, wa)
    found = cat.magnitudes.query("magnitude_type == 'ML'").set_index("event_id")["mag"]
    _expect(len(found) == len(src.truth), f"{len(found)} of {len(src.truth)} ML")
    ml = found.loc[src.truth["event_id"]].to_numpy()
    mw = src.truth["mw"].to_numpy()  # 2.5 and 3.5
    _expect(np.isfinite(ml).all(), "ML not finite")
    off = float(np.abs(ml - mw).max())
    step = float(np.diff(ml)[0])
    _expect(off < 1.0, f"ML {off:.2f} from Mw")
    _expect(0.5 < step < 2.0, f"ML grows by {step:.2f} for 1 unit of Mw")
    peaks = source.peak_ground_motion(src.waveforms)["peak"].to_numpy()
    true = np.concatenate([np.abs(p.data).max(axis=1) for p in src.waveforms])
    _expect(np.array_equal(peaks, true), "PGV is not the largest sample")
    d = ml - mw
    return (
        f"ML {d.min():+.2f} to {d.max():+.2f} from Mw 2.5 and 3.5 (different "
        f"scales), {len(peaks)} PGV exact"
    )


def _check_catalog(data: _Data) -> str:
    from seis import catalog

    # The quantiles of the law of b = 1 from 0.95 on, in a mixed order: most
    # events are at 1.0, to which 0.2 is added.
    ranks = np.random.default_rng(0).permutation(5000)
    hours = pd.to_timedelta(np.arange(5000), "h")
    events = pd.DataFrame(
        {
            "event_id": [f"event {i}" for i in range(5000)],
            "time": pd.Timestamp("2024-01-01") + hours,
            "latitude": 0.0,
            "longitude": 0.0,
            "magnitude": 0.95 - np.log10(1 - (ranks + 0.5) / 5000),
        }
    )
    mc = catalog.completeness_magnitude({"events": events})
    _expect(mc == 1.2, f"complete from {mc}, not 1.2")
    b = catalog.b_value({"events": events}, mc)["b_value"]
    _expect(abs(b - 1.0) < 0.01, f"b {b:.3f}, not 1")
    plus = catalog.b_positive({"events": events})["b_value"]
    _expect(abs(plus - 1.0) < 0.1, f"b-positive {plus:.3f}, not 1")

    # A main shock, two aftershocks, an event far away, and one after two years.
    days = pd.to_timedelta([0.0, 0.5, 1.2, 1.3, 800.0], "D")
    events = pd.DataFrame(
        {
            "event_id": [f"event {i}" for i in range(5)],
            "time": pd.Timestamp("2024-01-01") + days,
            "latitude": [35.0, 35.01, 35.0, 37.0, 35.2],
            "longitude": -117.0,
            "magnitude": [5.5, 3.0, 2.5, 3.5, 3.0],
        }
    )
    source = {"events": events}
    for name, found in {
        "windows": catalog.decluster(source, method="windows"),
        "links": catalog.decluster(source, method="links", completeness_magnitude=2.0),
        "neighbours": catalog.decluster(source, settings={"threshold": 1e-5}),
    }.items():
        clusters = found["cluster_id"].tolist()
        _expect(clusters == [0, 0, 0, 1, 2], f"clusters by {name}: {clusters}")

    # A fault that strikes north and dips 45 degrees to the east.
    north, east = np.random.default_rng(0).uniform(-200, 200, (2, 100))
    fault = pd.DataFrame(
        {
            "event_id": [f"event {i}" for i in range(100)],
            "time": pd.Timestamp("2024-01-01"),
            "latitude": north / 111e3,
            "longitude": east / 111e3,
            "depth": 5000 + east,
        }
    )
    errors = {"horizontal_uncertainty": 5.0, "depth_uncertainty": 5.0}
    planes = catalog.event_planes(
        {"events": fault}, max_separation=150.0, n_trials=100, **errors
    )
    dip = planes["dip"].median()
    _expect(abs(dip - 45.0) < 1.0, f"a fault with a dip of {dip:.1f}, not 45")
    faults, _ = catalog.fault_planes({"events": fault}, n_trials=50, **errors)
    of_each = faults["n_events"].tolist()
    one = len(of_each) == 1 and of_each[0] >= 95
    _expect(one, f"faults with {of_each} events, not one with 95 to 100")

    # A catalog of the ETAS model, and the model that fits it.
    region = [(35, -120), (35, -116), (38, -116), (38, -120)]
    model = {"background_rate": 0.2, "k": 0.2, "alpha": 1.3, "c": 600, "p": 1.1}
    model |= {"tau": 1e8, "d": 1e6, "gamma": 1.0, "q": 1.7, "b_value": 1.0}
    model |= {"reference_magnitude": 2.95}
    simulated, _ = catalog.simulate_etas(model, region, "2010-01-01", "2015-01-01")
    parameters, _ = catalog.fit_etas(simulated, 3.0, region)
    k = parameters.set_index("parameter").loc["k"]
    held = k["lower"] < 0.2 < k["upper"]
    _expect(held, f"k from {k['lower']:.2f} to {k['upper']:.2f}, not 0.2")
    b_values = f"b {b:.3f} and {plus:.3f} (truth 1)"
    found = f"3 clusters, a dip of {dip:.1f} (45), k {k['value']:.2f} (0.2)"
    return f"complete from {mc}, {b_values}, {found}"


#: The checks in the order of the documentation's tasks.
CHECKS: tuple[tuple[str, Callable[[_Data], str]], ...] = (
    ("example data", _check_examples),
    ("waveform processing", _check_processing),
    ("patches", _check_patches),
    ("response removal", _check_response),
    ("cross-correlation dt", _check_correlation),
    ("trim_to and cluster", _check_cluster),
    ("dv/v", _check_dvv),
    ("local slopes", _check_slopes),
    ("seis.io round trips", _check_io),
    ("STA/LTA and Baer picks", _check_classic),
    ("FilterPicker", _check_filterpicker),
    ("polarity", _check_polarity),
    ("deep-learning picks", _check_model_pick),
    ("SeisBench conversions", _check_seisbench),
    ("TauP travel times", _check_taup),
    ("surface-wave dispersion", _check_surface),
    ("Green's functions", _check_greens),
    ("subspace detection", _check_detect),
    ("waves in a section", _check_specfem2d),
    ("Octo association", _check_octo),
    ("REAL association", _check_real),
    ("Hypoinverse location", _check_hypoinverse),
    ("NonLinLoc location", _check_nonlinloc),
    ("GrowClust relocation", _check_growclust),
    ("HypoDD relocation", _check_hypodd),
    ("velocity model", _check_velocity),
    ("HASH mechanisms", _check_hash),
    ("ISOLA moment tensor", _check_isola),
    ("SATSI stress tensor", _check_satsi),
    ("spectra, Mw and fc", _check_spectra),
    ("ML and PGV", _check_magnitudes),
    ("catalog statistics", _check_catalog),
)


def _short(error: BaseException) -> str:
    """The first line of an error, with its type unless it is a wrong
    result, at most 100 characters."""
    text = str(error).strip().splitlines()
    line = f"{type(error).__name__}: {text[0]}" if text else type(error).__name__
    if isinstance(error, _SelfTestFailed):
        line = text[0]
    return line if len(line) <= 100 else line[:97] + "..."


def _os_name() -> str:
    """The operating system's name and release, with the machine: e.g.
    ``Ubuntu 24.04 x86_64``, ``macOS 15.1 arm64`` or ``Windows 11 AMD64``;
    not the kernel build that `platform.platform()` gives on Linux."""
    system, machine = platform.system(), platform.machine()
    if system == "Darwin":
        name = f"macOS {platform.mac_ver()[0]}"
    elif system == "Linux":
        try:
            release = platform.freedesktop_os_release()
        except OSError:  # (no os-release file: the kernel's release)
            release = {"NAME": "Linux", "VERSION_ID": platform.release()}
        name = f"{release.get('NAME', 'Linux')} {release.get('VERSION_ID', '')}"
    else:
        name = f"{system} {platform.release()}"
    return " ".join(f"{name} {machine}".split())


def _versions() -> dict[str, str]:
    from importlib.metadata import PackageNotFoundError, version

    import seis

    try:
        obspy = version("obspy")
    except PackageNotFoundError:
        obspy = "not installed"

    return {
        "seis": seis.__version__,
        "Python": platform.python_version(),
        "numpy": np.__version__,
        "ObsPy": obspy,
        "platform": _os_name(),
    }


def _threads() -> int | None:
    """The threads of seis's pool, or None if it cannot start."""
    try:
        from seis._seis.common import _testing

        return int(_testing._pool_threads())
    except Exception:
        return None


def _print(text: str) -> None:
    """Print ``text``, replacing what the console cannot show."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(text.encode(encoding, "replace").decode(encoding), flush=True)


def test(*, verbose: bool = True) -> pd.DataFrame:
    """
    Run short checks of seis's programs and report what works.

    A quick check of an installation, in a few seconds, without the test suite:
    each check runs one program on the example data (`seis.examples`) or on
    synthetic signals, through the public API, and compares the result with the
    known truth. The result lists the checks. That of SeisBench's conversions
    is skipped without SeisBench. Nothing is downloaded, so the deep-learning
    pickers run with a network set by hand in place of trained weights, and no
    original program runs.

    A failed check does not stop the others and raises nothing: it is
    reported with its error. The full test suite is not installed with
    seis; how to run it: <https://seisbrain.github.io/seis/developers/tests.html>.

    Parameters
    ----------
    verbose : bool, default True
        Print each check as it finishes, then the total time, the versions
        of seis, Python, numpy and ObsPy, the platform and seis's thread
        count. Printing only: the result is the same.

    Returns
    -------
    pandas.DataFrame
        One row per check: ``check`` (its name), ``status`` (``"ok"``,
        ``"FAILED"`` or ``"skipped"``), ``duration`` (s), ``detail`` (a
        one-line summary, or the short error) and ``error`` (the full
        traceback of a failed check, else empty). ``attrs`` holds
        ``"duration"`` (the total, s), ``"versions"`` and ``"threads"`` (seis's
        thread count, None if its thread pool cannot start).

    Examples
    --------
    The installation works if no check failed:

    ```python
    from seis import test

    result = test.test()
    assert (result.status != "FAILED").all()
    ```

    In a CI job or a shell script, ``seis test`` runs the same checks and
    exits with status 1 if one failed.
    """
    data = _Data()
    rows = []
    width = max(len(name) for name, _ in CHECKS)
    if verbose:
        _print(f"seis self-test: {len(CHECKS)} checks, one small case each\n")
        _print(f"{'check':<{width}}  {'status':<7}  {'time':>6}  detail")
    start = time.perf_counter()
    for name, check in CHECKS:
        t0 = time.perf_counter()
        error = ""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                detail, status = check(data), "ok"
        except _SelfTestSkipped as skip:
            detail, status = str(skip), "skipped"
        except Exception as exc:
            detail, status = _short(exc), "FAILED"
            error = traceback.format_exc()
        duration = time.perf_counter() - t0
        rows.append((name, status, duration, detail, error))
        if verbose:
            _print(f"{name:<{width}}  {status:<7}  {duration:5.2f}s  {detail}")
    total = time.perf_counter() - start
    result = pd.DataFrame(rows, columns=list(COLUMNS))
    result.attrs.update(duration=total, versions=_versions(), threads=_threads())
    if verbose:
        counts = result["status"].value_counts()
        _print(
            f"\n{len(result)} checks in {total:.1f} s: {counts.get('ok', 0)} ok, "
            f"{counts.get('FAILED', 0)} FAILED, {counts.get('skipped', 0)} skipped"
        )
        versions = [f"{k} {v}" for k, v in result.attrs["versions"].items()]
        threads = result.attrs["threads"]
        versions[-1] = result.attrs["versions"]["platform"]
        versions.append(f"{threads} threads" if threads else "threads unknown")
        _print(" | ".join(versions))
        _print(f"Run the full test suite: {TESTS_URL}")
    return result


def main() -> int:
    """``seis test``: run `test()`; 1 if a check failed, else 0."""
    result = test()
    return int((result["status"] == "FAILED").any())


__all__ = ["test"]
