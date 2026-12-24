"""The pickers on patches, spools and files: as on ObsPy streams."""

from __future__ import annotations

import warnings
from functools import partial

import numpy as np
import obspy
import pandas as pd
import pytest
from pick_helpers import RATE, T0, of_one, onset_signal, three_component, trace
from seis._seis import pick as _pick
from shared import in_parts_of

import seis
from seis import pick
from seis.core import _lanes
from seis.warnings import MissingWaveformWarning

PICKERS = {
    "trigger": lambda w, picks: pick.trigger(w, phases={"Z": "P", "N": "S"}),
    "filterpicker": lambda w, picks: pick.filterpicker(w),
    "baer": lambda w, picks: pick.baer(w),
    "ar_aic": lambda w, picks: pick.ar_aic(w),
    "refine": pick.refine,
    "polarity": pick.polarity,
}
#: those that take the channels of some components only
BY_COMPONENT = ("trigger", "filterpicker", "baer")


def network(dtype=np.float32) -> obspy.Stream:
    """Two stations of three components, the second starting later."""
    return obspy.Stream(
        trace("HH" + letter, data.astype(dtype), station=code, start=T0 + k * 0.37)
        for k, code in enumerate("AB")
        for letter, data in zip("ZNE", three_component(k), strict=True)
    )


def gappy() -> obspy.Stream:
    st = network(np.float64)
    for k, tr in enumerate(st):
        tr.data = np.ma.masked_array(tr.data, mask=np.zeros(len(tr), bool))
        tr.data[700 + k : 900] = np.ma.masked
    return st


def same_table(a: pd.DataFrame, b: pd.DataFrame):
    """The same picks, but for what each call makes new."""
    new = ["resource_id", "creation_time"]
    a, b = (t.drop(columns=new, errors="ignore") for t in (a, b))
    pd.testing.assert_frame_equal(a, b, check_exact=True)


@pytest.mark.parametrize("name", PICKERS)
class TestSamePicks:
    def check(self, name, stream, waveforms):
        picks = pick.filterpicker(stream).assign(phase_hint="P", polarity=None)
        want = PICKERS[name](stream, picks)
        assert len(want)
        if name == "refine":
            assert (want["time"] != picks["time"]).any()
        if name == "polarity":
            assert want["polarity"].notna().any()
        same_table(PICKERS[name](waveforms, picks), want)

    @pytest.mark.parametrize("make", [network, gappy])
    def test_spool(self, name, make):
        # (a patch refuses masked samples; ObsPy splits them in a stream)
        self.check(name, make(), seis.spool(make().split()))

    def test_one_patch(self, name):
        """The three components of a station as rows of one patch."""
        st = network()[:3]
        patch = seis.Patch.from_obspy(st)
        assert patch.shape == (3, 6000)
        self.check(name, st, patch)
        self.check(name, st, patch.transpose("time", "seed_id"))

    @pytest.mark.parametrize("size", [1, 4_000])
    def test_in_parts(self, name, size, monkeypatch):
        """The same picks however few lanes go to a kernel at once."""
        st = gappy()
        picks = pick.filterpicker(st).assign(phase_hint="P", polarity=None)
        want = PICKERS[name](st, picks)
        count = in_parts_of(size, monkeypatch)
        same_table(PICKERS[name](st, picks), want)
        # (`ar_aic()` still takes all at once)
        assert 1 < len(count) <= 12 or name == "ar_aic"

    def test_files(self, name, tmp_path):
        st, path = network(), tmp_path / "a.mseed"
        st.write(path, "MSEED")
        self.check(name, st, path)


@pytest.mark.parametrize("name", ["filterpicker", "baer", "refine", "polarity"])
@pytest.mark.parametrize("size", [_lanes.PART, 1])
@pytest.mark.parametrize("picked", ["E", "EA", "EAC", "EDCBA"])
def test_errors_name_the_trace(name, size, picked, monkeypatch):
    """By its codes, the first of two, and the same whichever traces are
    picked and however few lanes go to a kernel at once."""
    st = obspy.Stream(
        trace("HH" + c, x, station=station)
        for k, station in enumerate("ABCDEF")
        for c, x in zip("ZNE", three_component(k), strict=True)
    ).sort(["station", "channel"])
    bad = "E" if "C" not in picked or name == "polarity" else "C"
    for tr in st.select(channel="HHZ"):
        if tr.stats.station in (bad, "E"):
            if name == "polarity":  # (it takes NaN; the window is too short)
                tr.stats.sampling_rate = 1.0
            else:
                tr.data[3000:] = np.nan
    time = pd.Timestamp((T0 + 3000 / RATE).datetime)
    picks = pick.trigger(st[2:3]).iloc[[0] * len(picked)]
    picks = picks.assign(station=list(picked), time=time, method_id="")
    call = PICKERS[name]
    if name == "polarity":
        call = partial(pick.polarity, method="sign", window_length=0.05)
    elif name in ("filterpicker", "baer"):  # (of every vertical trace)
        st = st.select(station=f"[{picked}]")
    in_parts_of(size, monkeypatch)
    with pytest.raises(ValueError, match=rf"^trace XX\.{bad}\.\.HHZ: "):
        call(st, picks)


@pytest.mark.parametrize("rate", [99.98, 66.7])
def test_a_recording_in_a_file(rate, tmp_path):
    """Its records, whose starts are written to the microsecond, are one
    recording: a picker does not start anew at each."""
    st = obspy.Stream(
        trace("HH" + c, (x * 1000).astype(np.int32), rate=rate)
        for c, x in zip("ZNE", three_component(3), strict=True)
    )
    path = tmp_path / "a.mseed"
    st.write(path, "MSEED", reclen=512)
    read = obspy.read(path)
    picks = pick.trigger(read).assign(phase_hint="P", polarity=None)
    for function in PICKERS.values():
        got, want = function(path, picks), function(read, picks)
        assert len(got) == len(want) > 0
        assert ((got["time"] - want["time"]).abs() <= pd.Timedelta("2us")).all()
        same_table(got.assign(time=0, end_time=0), want.assign(time=0, end_time=0))


class TestCharacteristic:
    X = np.stack([onset_signal(1, n=2000, at=1500), onset_signal(2, n=2000, at=900)])

    def patch(self, dims=("distance", "time")):
        time = seis.get_coord(start="2024-01-01", step=1 / RATE, shape=2000)
        coords = {"distance": [5.0, 15.0], "time": time}
        attrs = {"data_units": "m/s", "station": "A"}
        patch = seis.Patch(self.X, coords, ("distance", "time"), attrs)
        return patch.transpose(*dims)

    @pytest.mark.parametrize("dims", [("distance", "time"), ("time", "distance")])
    def test_patch(self, dims):
        patch = self.patch(dims)
        cf = pick.characteristic(patch, method="classic", sta=0.1, lta=1.0)
        assert isinstance(cf, seis.Patch) and cf.dims == dims
        want = [
            of_one("characteristic", x, "classic", sta=0.1, lta=1.0) for x in self.X
        ]
        np.testing.assert_array_equal(cf.transpose("distance", "time").data, want)
        for name in dims:
            np.testing.assert_array_equal(
                cf.get_coord(name).values, patch.get_coord(name).values
            )

    def test_no_samples(self):
        """The channels of a patch without samples stay."""
        three = seis.Patch.from_obspy(network(np.int32)[:3])
        for patch in (three, three.transpose("time", "seed_id")):
            empty = patch.select(time=(0, 0), samples=True)
            none = patch.select(time=("2000-01-01", "2000-01-02"))
            for given in (empty, none):
                cf = pick.characteristic(given)
                assert cf.shape == given.shape and 0 in cf.shape
                assert cf.data.dtype == np.float64
                codes = cf.get_array("channel").to_pylist()
                assert codes == ["HHZ", "HHN", "HHE"]
        time = np.array([], dtype="M8[ns]")
        line = seis.Patch(np.array([], dtype=np.int32), {"time": time}, ("time",))
        assert pick.characteristic(line).data.dtype == np.float64

    def test_units(self):
        """The functions are ratios, but carl's, which has the units of the
        samples."""
        for method in _pick.METHODS:
            attrs = dict(pick.characteristic(self.patch(), method=method).attrs)
            assert attrs["station"] == "A"
            assert attrs.get("data_units") == ("m/s" if method == "carl" else None)

    def test_spool(self):
        st = gappy()
        cf = pick.characteristic(seis.spool(st.split()))
        assert isinstance(cf, seis.Spool)
        want, got = pick.characteristic(st).to_obspy(), _lanes.lanes(cf)
        assert len(want) == 2 * len(st)
        assert got.ids == [tr.id for tr in want]
        assert got.start.tolist() == [tr.stats.starttime.ns for tr in want]
        for k, tr in enumerate(want):
            np.testing.assert_array_equal(got.samples(k), tr.data)


def test_components_that_start_apart():
    """ar_aic() measures the span its components share, and counts from
    its start."""
    z, n, e = three_component(5)
    late = obspy.Stream(
        [
            trace("HHZ", z),
            trace("HHN", n[120:], start=T0 + 1.2),
            trace("HHE", e[40:-30], start=T0 + 0.4),
        ]
    )
    shared = obspy.Stream(
        trace("HH" + c, x[120:-30], start=T0 + 1.2)
        for c, x in zip("ZNE", (z, n, e), strict=True)
    )
    picks = pick.ar_aic(late)
    same_table(picks, pick.ar_aic(shared))
    cut = (x[120:-30] for x in (z, n, e))
    want = _pick.ar_aic(*([x] for x in cut), np.array([RATE]))
    at = [(t - (T0 + 1.2).ns) / 1e7 for t in picks["time"].astype("int64")]
    assert picks["phase_hint"].tolist() == ["P", "S"]
    assert at == [want["p"][0], want["s"][0]]
    assert picks["channel"][1] == ["HHN", "HHE"][want["s_component"][0] - 1]


def test_no_time_all_components_share():
    z, n, e = three_component(4)
    apart = [trace("HHZ", z), trace("HHN", n[:2000]), trace("HHE", e, start=T0 + 20)]
    with pytest.warns(
        MissingWaveformWarning, match="no time they all share: XX.A..HHZ"
    ):
        assert pick.ar_aic(apart).empty


@pytest.mark.parametrize("data", [np.frombuffer(b"on", "S1"), np.ones(9)])
def test_log_channels_are_left_out(data):
    """They have no rate, as that of an RT130; one warning names them, but
    where a component is picked that they are not of."""
    st = network()
    logs = [trace(channel, data, rate=0.0) for channel in ("LOG", "LOG", "ACE")]
    picks = pick.filterpicker(st).assign(phase_hint="P", polarity=None)
    for name, function in PICKERS.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = function([logs[0], *st, *logs[1:]], picks)
        said = [] if name in BY_COMPONENT else ["XX.A..LOG, XX.A..ACE"]
        assert [w.category for w in caught] == len(said) * [MissingWaveformWarning]
        assert [str(w.message).split(": ")[-1] for w in caught] == said
        same_table(got, function(st, picks))


def test_rows_of_the_same_codes():
    """A pick does not say which of two channels of the same codes it is
    on."""
    x = onset_signal(1, at=2200)
    time = seis.get_coord(start="2024-01-01", step=1 / RATE, shape=len(x))
    attrs = {"station": "A", "channel": "HHZ"}
    patch = seis.Patch([x, -x], {"time": time}, ("distance", "time"), attrs)
    picks = pick.filterpicker(patch)
    assert set(picks["polarity"]) == {"positive", "negative"}
    for function in (pick.refine, pick.polarity):
        with pytest.raises(ValueError, match=r"several channels .* codes \.A\.\.HHZ"):
            function(patch, picks)
        # rows that hold no pick do not matter
        assert function(patch, picks[:0]).empty
    one = patch.select(distance=1, samples=True)
    got = pick.polarity(one, pick.refine(one, picks[:1]), overwrite=True)
    assert got["polarity"].tolist() == ["negative"]


def nodes(order, **coords) -> list[seis.Patch]:
    """Two three-component nodes, the second 2 s later: patches of the rows
    ``order`` (node, component) each."""
    patches = []
    for rows in order:
        data = [np.roll(three_component(4)[c], 200 * node) for node, c in rows]
        time = seis.get_coord(start="2024-01-01", step=1 / RATE, shape=len(data[0]))
        own = {"channel": (("channel",), ["HH" + "ZNE"[c] for _, c in rows])}
        own |= {
            k: (("channel",), [v[node] for node, _ in rows]) for k, v in coords.items()
        }
        patches.append(seis.Patch(data, {"time": time} | own, ("channel", "time")))
    return patches


@pytest.mark.parametrize(
    "order",
    [
        [[(node, c) for node in (0, 1) for c in range(3)]],
        [[(node, c) for node in (0, 1)] for c in range(3)],
        [[(0, 0)], [(0, 1), (1, 1)], [(0, 2)]],
    ],
    ids=["a patch", "a patch per component", "horizontals only"],
)
def test_two_instruments_of_the_same_codes(order):
    """`ar_aic()` paired the second vertical with the horizontals of the
    first."""
    with pytest.raises(ValueError, match=r"several channels .* codes \.\.\.HH[ZN]"):
        pick.ar_aic(nodes(order))
    picks = pick.ar_aic(nodes(order, station="AB"))
    want = pick.ar_aic(nodes([[(0, 0), (0, 1), (0, 2)]]))
    assert want["phase_hint"].tolist() == ["P", "S"]
    for k, code in enumerate(sorted(set(picks["station"]))):
        got = picks[picks["station"] == code]
        assert got["phase_hint"].tolist() == ["P", "S"]
        late = (got["time"].to_numpy() - want["time"].to_numpy()) / np.timedelta64(
            1, "s"
        )
        np.testing.assert_allclose(late, 2.0 * k, atol=0.011)


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"rate": -1.0}, r"^from_obspy: XX\.A\.\.LDO: a sampling rate of -1\.0 Hz"),
        ({"dtype": complex}, r"^patch 0 \(XX\.A\.\.LDO\): its samples are complex"),
        (
            {"start": obspy.UTCDateTime(1600, 1, 1)},
            r"^from_obspy: XX\.A\.\.LDO: .* exceeds the datetime64",
        ),
    ],
)
def test_a_trace_that_cannot_be_used(change, why):
    """It is named, and does not stop what picks another component."""
    change, st = dict(change), network()
    broken = trace("LDO", np.ones(500, change.pop("dtype", np.float64)), **change)
    with pytest.raises(ValueError, match=why):
        pick.ar_aic([broken, *st])
    for name in BY_COMPONENT:
        picks = PICKERS[name](st, None)
        assert len(picks)
        for given in ([broken, *st], obspy.Stream([broken, *st])):
            same_table(PICKERS[name](given, None), picks)
    with pytest.raises(ValueError, match="none of component Z"):
        pick.trigger(broken)
    with pytest.raises(ValueError, match=why):
        pick.trigger(broken, phases={"O": "P"})


@pytest.mark.parametrize("picker", [pick.trigger, pick.filterpicker, pick.baer])
def test_channels_without_codes(picker):
    """A cable has no components: nothing is picked unless asked for."""
    x = onset_signal(1, at=2200)
    time = seis.get_coord(start="2024-01-01", step=1 / RATE, shape=len(x))
    cable = seis.Patch([x, x, x], {"time": time}, ("distance", "time"))
    with (
        pytest.warns(MissingWaveformWarning, match=r"^3 channel\(s\) left out"),
        pytest.raises(ValueError, match="no channel to pick"),
    ):
        picker(cable)
    with pytest.warns(MissingWaveformWarning, match=r'phases=\{"": "P"\}$'):
        assert set(picker([trace("", x), trace("HHZ", x)])["channel"]) == {"HHZ"}
    picks = picker(cable, phases={"": "P"})  # (no warning)
    assert len(picks) % 3 == 0 and set(picks["phase_hint"]) == {"P"}


def test_parts_keep_the_rate():
    """ObsPy's split() rounds 93 Hz to 92.99999999999999 Hz."""
    x = np.ma.masked_array(onset_signal(6), mask=np.zeros(6000, bool))
    x[1000:1100] = np.ma.masked
    cf = pick.characteristic(trace("HHZ", x, rate=93.0))
    assert [patch.tr.sampling_rate for patch in cf] == [93.0, 93.0]
