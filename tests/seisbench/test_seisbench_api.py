"""seis.pick.seisbench with stand-ins shaped like SeisBench's objects (CI has no
SeisBench or torch; tests/oracle_tests/test_seisbench.py runs a real model)."""

from __future__ import annotations

import subprocess
import sys
import types

import numpy as np
import obspy
import pandas as pd
import pytest
from obspy import UTCDateTime

import seis
import seis.associate.octo as octo
from seis import core, examples
from seis.core import tables as T
from seis.core._schema import PICK_SCHEMA
from seis.pick import model_detection, seisbench
from seis.warnings import ChannelSkippedWarning

COLUMNS = [c for c in PICK_SCHEMA if c != "event_id"] + list(seisbench.EXTRA_COLUMNS)
T0 = UTCDateTime(2024, 1, 1)
#: Columns that differ between two tables of the same picks.
NEW = ["resource_id", "creation_time"]


class Pick:
    """`seisbench.util.Pick`'s attributes."""

    def __init__(
        self,
        trace_id,
        start_time=None,
        end_time=None,
        peak_time=None,
        peak_value=None,
        phase=None,
        polarity=None,
    ):
        self.trace_id = trace_id
        self.start_time = start_time
        self.end_time = end_time
        self.peak_time = peak_time
        self.peak_value = peak_value
        self.phase = phase
        self.polarity = polarity


class Detection:
    """`seisbench.util.Detection`'s attributes (no peak time or phase)."""

    def __init__(self, trace_id, start_time, end_time, peak_value=None):
        self.trace_id = trace_id
        self.start_time = start_time
        self.end_time = end_time
        self.peak_value = peak_value


class Model:
    """A SeisBench model: ``annotate`` gives one probability trace per
    input trace, ``classify`` a ``ClassifyOutput`` (a namespace) of
    ``outputs``; both record their arguments."""

    def __init__(self, **outputs):
        self.outputs = outputs
        self.calls = []

    def annotate(self, stream, **kwargs):
        self.calls.append(("annotate", stream, kwargs))
        out = obspy.Stream()
        for tr in stream:
            header = tr.stats.copy()
            header.channel = "PhaseNet_P"
            out += obspy.Trace(np.linspace(0, 1, tr.stats.npts, dtype="f4"), header)
        return out

    def classify(self, stream, **kwargs):
        self.calls.append(("classify", stream, kwargs))
        return types.SimpleNamespace(creator="PhaseNet", **self.outputs)


@pytest.fixture
def fake_seisbench(monkeypatch):
    """A SeisBench module for `pick()` and `characteristic()` to find."""
    module = types.SimpleNamespace(__version__="0.13.0")
    monkeypatch.setitem(sys.modules, "seisbench", module)
    return module


@pytest.fixture
def stream():
    header = dict(network="XX", station="A", channel="HHZ", sampling_rate=100.0)
    header["starttime"] = T0
    return obspy.Stream([obspy.Trace(np.zeros(500), header=header)])


def sample_picks():
    return [
        Pick("XX.B.", T0 + 4.9, T0 + 5.3, T0 + 5.0, 0.6, "S", "D"),
        Pick("XX.A.00", T0 + 1.9, T0 + 2.4, T0 + 2.0, 0.9, "P", "U"),
        Pick("XX.A.00.HHZ", T0 + 2.9, T0 + 3.2, T0 + 3.0, 0.5, "P", "N"),
    ]


def test_picks_table():
    picks = seisbench.picks_table(sample_picks())
    assert list(picks.columns) == COLUMNS
    T.conform(picks.assign(event_id="smi:local/e"), "picks")
    assert picks["time"].tolist() == [pd.Timestamp((T0 + s).ns) for s in (2, 3, 5)]
    assert picks["start_time"].tolist() == [
        pd.Timestamp((T0 + s).ns) for s in (1.9, 2.9, 4.9)
    ]
    assert picks["end_time"].tolist() == [
        pd.Timestamp((T0 + s).ns) for s in (2.4, 3.2, 5.3)
    ]
    assert picks["strength"].tolist() == [0.9, 0.5, 0.6]
    assert picks["network"].tolist() == ["XX"] * 3
    assert picks["station"].tolist() == ["A", "A", "B"]
    assert picks["location"].tolist() == ["00", "00", ""]
    assert picks["channel"].tolist() == ["", "HHZ", ""]
    assert picks["phase_hint"].tolist() == ["P", "P", "S"]
    assert picks["polarity"].tolist() == ["positive", "undecidable", "negative"]
    assert (picks["method_id"] == "smi:local/seis/method/seisbench").all()
    assert (picks["evaluation_mode"] == "automatic").all()
    assert (picks["evaluation_status"] == "preliminary").all()
    assert picks["uncertainty"].isna().all()


def test_picks_without_optional_values():
    """Polarity models (Equipol, RPNet) give picks with a peak time only;
    a pick may also lack the peak time."""
    picks = seisbench.picks_table([Pick("XX.A.", peak_time=T0), Pick("XX.B.", T0 + 1)])
    assert picks["time"].tolist() == [pd.Timestamp(T0.ns), pd.Timestamp((T0 + 1).ns)]
    assert picks["start_time"].isna().tolist() == [True, False]
    assert picks["end_time"].isna().all()
    assert picks["strength"].isna().all()
    assert picks["phase_hint"].tolist() == ["", ""]
    assert picks["polarity"].tolist() == ["", ""]


def test_mixed_missing_values():
    """EQTransformer-Polarity gives a polarity to P picks only; pandas
    must not turn the missing ones into NaN. Missing times may be NaT."""
    picks = seisbench.picks_table(
        [
            Pick("XX.A.", peak_time=T0, phase="P", polarity="U"),
            Pick("XX.A.", peak_time=T0 + 1, phase="S"),
            Pick("XX.B.", start_time=pd.NaT, peak_time=T0 + 2, polarity="D"),
        ]
    )
    assert picks["polarity"].tolist() == ["positive", "", "negative"]
    assert picks["phase_hint"].tolist() == ["P", "S", ""]
    assert picks["start_time"].isna().all()


def test_time_out_of_range():
    with pytest.raises(ValueError):
        seisbench.picks_table([Pick("XX.A.", peak_time=UTCDateTime(3000, 1, 1))])


@pytest.mark.parametrize("trace_id", ["XX", "XX.A", "XX.A.00.HHZ.x", ""])
def test_bad_trace_id(trace_id):
    with pytest.raises(ValueError, match=r"NET\.STA\.LOC"):
        seisbench.picks_table([Pick(trace_id, peak_time=T0)])


def test_unknown_polarity():
    with pytest.raises(ValueError, match="unknown SeisBench polarity 'up'"):
        seisbench.picks_table([Pick("XX.A.", peak_time=T0, polarity="up")])


def test_empty():
    full = seisbench.picks_table(sample_picks())
    for table in (seisbench.picks_table([]), seisbench.detections_table([])):
        assert table.empty
        assert list(table.columns) == COLUMNS
        assert table.dtypes.equals(full.dtypes)


def test_detections_table():
    detections = seisbench.detections_table(
        [Detection("XX.B.", T0 + 7, T0 + 20, 0.8), Detection("XX.A.", T0 + 6, T0 + 9)]
    )
    assert list(detections.columns) == COLUMNS
    assert detections["station"].tolist() == ["A", "B"]
    assert detections["time"].equals(detections["start_time"])
    assert detections["end_time"].tolist() == [
        pd.Timestamp((T0 + s).ns) for s in (9, 20)
    ]
    assert detections["strength"].tolist()[1] == 0.8
    assert np.isnan(detections["strength"][0])
    assert (detections["phase_hint"] == "").all()


def test_annotations(stream):
    plain = obspy.Stream([obspy.Trace(np.ones(10, dtype="f4"))])
    plain[0].stats.channel = "PhaseNet_P"
    cf = seisbench.annotations(plain)
    assert isinstance(cf, seis.Spool)
    assert cf[0].get_array("seed_channel").to_pylist() == ["PhaseNet_P"]
    with pytest.raises(TypeError, match="obspy Stream"):
        seisbench.annotations(plain[0])


def test_characteristic(fake_seisbench, stream):
    model = Model()
    cf = seisbench.characteristic(model, stream, batch_size=4, overlap=100)
    ((name, given, kwargs),) = model.calls
    assert (name, kwargs) == ("annotate", {"batch_size": 4, "overlap": 100})
    # SeisBench gets a plain ObsPy Stream with writable copies of the data.
    assert type(given) is obspy.Stream and type(given[0]) is obspy.Trace
    assert given[0].data.flags.writeable
    assert not np.shares_memory(given[0].data, stream[0].data)
    assert isinstance(cf, seis.Spool)
    assert cf[0].get_array("seed_channel").to_pylist() == ["PhaseNet_P"]
    assert list(seisbench.characteristic(model, stream[0])) == list(cf)


def test_characteristic_of_patches(fake_seisbench, stream):
    """The outputs of one instrument and interval are the channels of a
    patch."""
    model = Model()

    def annotate(given, **kwargs):
        assert type(given) is obspy.Stream and given[0].data.flags.writeable
        out = obspy.Stream()
        for name in ("PhaseNet_P", "PhaseNet_S"):
            out += Model.annotate(model, given)
            out[-1].stats.channel = name
        return out

    model.annotate = annotate
    [cf] = seisbench.characteristic(model, seis.spool(stream))
    assert cf.shape == (2, 500)
    assert cf.get_array("seed_channel").to_pylist() == ["PhaseNet_P", "PhaseNet_S"]
    assert cf.get_array("station").to_pylist() == ["A", "A"]
    np.testing.assert_array_equal(cf.data[0], np.linspace(0, 1, 500, dtype="f4"))
    with pytest.raises(TypeError):
        seisbench.characteristic(model, np.zeros(3))


def test_waveforms_without_samples(fake_seisbench, stream):
    """Nothing to give a model: an empty result, as of seis's own models."""
    patch = seis.Patch.from_obspy(stream[:1])
    nothing = patch.select(time=("2030-01-01", "2030-01-02"))
    assert nothing.shape == (1, 0)
    for given in (nothing, seis.spool([nothing]), obspy.Stream()):
        model = Model(picks=[])
        assert seisbench.pick(model, given).empty
        assert not len(seisbench.characteristic(model, given))
        assert [len(args[1]) for args in model.calls] == [0, 0]


def test_masked_samples_split_a_trace(fake_seisbench, stream):
    """SeisBench reads what is under a mask."""
    tr = stream[0]
    data = np.ma.masked_array(tr.data, np.zeros(len(tr), bool))
    data[100:200] = np.ma.masked
    model = Model(picks=[])
    seisbench.pick(model, obspy.Trace(data, tr.stats))
    [(_, given, *_)] = model.calls
    assert [len(one) for one in given] == [100, len(tr) - 200]


def test_channels_of_a_patch(fake_seisbench, stream):
    """Those a model cannot tell apart are refused or left out."""
    two = seis.Patch.from_obspy([stream[0], stream[0]])
    bare = seis.spool(stream)[0]
    time = {"time": bare.get_coord("time")}
    bare = seis.Patch(bare.data, time, bare.dims)
    for function in (seisbench.pick, seisbench.characteristic):
        with pytest.raises(ValueError, match="several channels of a patch"):
            function(Model(picks=[]), two)
        model = Model(picks=[])
        with pytest.warns(ChannelSkippedWarning, match="1 channel"):
            function(model, bare)
        assert len(model.calls[0][1]) == 0


def test_pick(fake_seisbench, stream):
    model = Model(picks=sample_picks())
    picks = seisbench.pick(model, stream, P_threshold=0.2, S_threshold=0.1)
    ((name, given, kwargs),) = model.calls
    assert (name, kwargs) == ("classify", {"P_threshold": 0.2, "S_threshold": 0.1})
    assert type(given) is obspy.Stream
    expected = seisbench.picks_table(sample_picks())
    pd.testing.assert_frame_equal(picks.drop(columns=NEW), expected.drop(columns=NEW))


@pytest.mark.parametrize("rate", [100.0, None])
def test_a_clock_that_drifts(fake_seisbench, rate):
    """Two files whose steps were fitted to their records, 20 and 30 parts in
    a million slow: SeisBench gets the 100 Hz that they state and one time
    along both, and the results have the recorded times."""
    patches = []
    start = np.datetime64("2024-01-01T00:00:00", "ns")
    for k, step in enumerate((10_000_200, 10_000_300)):
        patch = seis.Patch.from_timeseries(
            np.arange(20_000.0) + k,
            start=start,
            step=np.timedelta64(step, "ns"),
            channel=["XX.A..HHZ"],
        ).update_attrs(sample_rate=100.0)
        patches.append(patch)
        start = patch.get_array("time")[-1] + np.timedelta64(step, "ns")
    model = Model(picks=[])
    model.sampling_rate = rate
    seisbench.pick(model, seis.Spool(patches))
    given = model.calls[0][1]
    assert [tr.stats.sampling_rate for tr in given] == [100.0, 100.0]
    assert given[1].stats.starttime.ns - given[0].stats.starttime.ns == 200 * 10**9
    at = 12_345
    for trace, patch in zip(given, patches, strict=True):
        peak, true = trace.times("utcdatetime")[at], patch.get_array("time")[at]
        assert abs(peak.ns - int(true.astype(np.int64))) > 10**6
        # (one without a time keeps none)
        picks = [Pick("XX.A.", peak, peak, peak, 0.9, "P"), Pick("XX.A.", phase="S")]
        model.outputs["picks"] = picks
        model.outputs["detections"] = [Detection("XX.A.", peak, peak)]
        table = seisbench.pick(model, seis.Spool(patches))
        timed = table["phase_hint"] == "P"
        assert timed.sum() == 1 and table.loc[~timed, "time"].isna().all()
        found = model_detection(seis.Spool(patches), model)
        for name in ("time", "start_time", "end_time"):
            for times in (table.loc[timed, name], found[name]):
                off = times.to_numpy() - true
                assert len(off) == 1 and abs(off[0]) <= np.timedelta64(2, "ns")
    found = seisbench.characteristic(model, seis.Spool(patches))
    for patch, want in zip(found, patches, strict=True):
        off = patch.get_array("time") - want.get_array("time")
        assert np.abs(off).max() <= np.timedelta64(5, "ns")


def test_pick_without_picks(fake_seisbench, stream):
    with pytest.raises(ValueError, match="Model gives no picks; for detections"):
        seisbench.pick(Model(detections=[]), stream)


@pytest.mark.parametrize("module", [None, types.SimpleNamespace(__version__="0.4.2")])
def test_missing_seisbench(monkeypatch, stream, module):
    monkeypatch.setitem(sys.modules, "seisbench", module)
    for function in (seisbench.pick, seisbench.characteristic):
        with pytest.raises(ImportError, match=r"pip install 'seis\[seisbench\]'"):
            function(Model(picks=[]), stream)


def test_no_torch_on_import():
    code = (
        "import sys, seis.pick.seisbench, seis.associate.octo; "
        "print('torch' in sys.modules, 'seisbench' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["False", "False"]


def test_picks_associate():
    """The table goes to octo.associate as it is: the example's P and S
    picks as SeisBench picks give its events."""
    ex = examples.load()
    known = core.to_tables(ex.catalog).picks
    picks = [
        Pick(
            f"{r.network}.{r.station}.{r.location}",
            peak_time=UTCDateTime(r.time.value / 1e9),
            peak_value=0.9,
            phase=r.phase_hint,
        )
        for r in known.itertuples()
    ]
    events = octo.associate(seisbench.picks_table(picks), ex.inventory, ex.model)
    assert len(events.events) == len(ex.truth)
    assert len(events.picks) == len(known)
