"""`seis.waveform.rotate()` against ObsPy's rotation, on patches, spools and
streams."""

from __future__ import annotations

import warnings

import numpy as np
import obspy
import obspy.signal.rotate
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from obspy.core.inventory import Channel, Inventory, Network, Station

import seis
import seis.waveform as wf
from seis import synthetic
from seis.core import geo
from seis.synthetic import wholespace
from seis.warnings import MissingWaveformWarning

T0 = obspy.UTCDateTime("2024-01-01")
#: Orientations (azimuth, dip) of a sensor turned and tilted in its hole, of
#: the three arms of an STS-2, and of one set up to north.
TILTED = {"Z": (20.0, -85.0), "1": (57.0, 3.0), "2": (148.0, -4.0)}
ARMS = {"U": (270.0, -35.3), "V": (30.0, -35.3), "W": (150.0, -35.3)}
NORTH = {"Z": (0.0, -90.0), "N": (0.0, 0.0), "E": (90.0, 0.0)}


def trace(code, n=400, start=0.0, rate=100.0, dtype="float64", seed=None):
    """Noise of one channel from ``start`` s after `T0` on."""
    rng = np.random.default_rng(sum(code.encode()) if seed is None else seed)
    names = ("network", "station", "location", "channel")
    header = dict(zip(names, code.split("."), strict=True))
    header |= {"sampling_rate": rate, "starttime": T0 + start}
    return obspy.Trace((1e3 * rng.standard_normal(n)).astype(dtype), header)


def station(name="A", letters="ZNE", **options) -> list[obspy.Trace]:
    return [trace(f"XX.{name}..HH{c}", **options) for c in letters]


def inventory(*stations, **epoch) -> Inventory:
    """Stations (name, orientation of each component)."""

    def channel(letter, azimuth, dip):
        at = dict(latitude=0.0, longitude=0.0, elevation=0.0, depth=0.0)
        return Channel(f"HH{letter}", "", **at, azimuth=azimuth, dip=dip, **epoch)

    return Inventory(
        [
            Network(
                "XX",
                [
                    Station(
                        name, 0.0, 0.0, 0.0, [channel(c, *a) for c, a in of.items()]
                    )
                    for name, of in stations
                ],
            )
        ]
    )


def channels(waveforms) -> dict[str, np.ndarray]:
    """The samples of each channel of patches or of a stream, by its codes."""
    if not isinstance(waveforms, obspy.Stream):
        waveforms = seis.spool(waveforms).to_obspy()
    assert len({tr.id for tr in waveforms}) == len(waveforms)
    return {tr.id: tr.data for tr in waveforms}


def same(found, expected, rtol=1e-12):
    found, expected = channels(found), channels(expected)
    assert sorted(found) == sorted(expected)
    for code, samples in expected.items():
        scale = np.abs(samples).max()
        np.testing.assert_allclose(found[code], samples, rtol=0, atol=rtol * scale)


@pytest.mark.parametrize("back_azimuth", [0.0, 33.3, 90.0, 271.0, 360.0, -45.0])
def test_horizontals_are_obspys(back_azimuth):
    """Any kind of input gives what ObsPy's rotation gives, and the way back
    the records."""
    traces = obspy.Stream(station())
    expected = traces.copy().rotate("NE->RT", back_azimuth % 360.0)
    patch = seis.Patch.from_obspy(traces)
    for given_ in (patch, seis.Spool([patch]), seis.Spool.from_obspy(traces), traces):
        found = wf.rotate(given_, "NE->RT", back_azimuth=back_azimuth)
        assert type(found) is (seis.Patch if given_ is patch else seis.Spool)
        same(found, expected)
        same(wf.rotate(found, "RT->NE", back_azimuth=back_azimuth), traces)


def test_a_source_to_the_north():
    """The example of the conventions: R points south, T west."""
    traces = obspy.Stream(station(letters="NE"))
    found = channels(wf.rotate(traces, "NE->RT", back_azimuth=0.0))
    np.testing.assert_allclose(found["XX.A..HHR"], -traces[0].data, atol=1e-10)
    np.testing.assert_allclose(found["XX.A..HHT"], -traces[1].data, atol=1e-10)


def test_synthetics():
    """Synthetics in Z, N and E, rotated with the back azimuth of each
    station, are those made in Z, R and T."""
    store = wholespace.compute(
        velocity_p=5000.0,
        velocity_s=2900.0,
        density=2700.0,
        source_depths=[3000.0],
        receiver_depths=[0.0],
        distances=np.arange(0.0, 6001.0, 500.0),
        sampling_rate=20.0,
    )
    source = synthetic.source(
        10.0, 20.0, 3000.0, T0, moment_tensor=1e15 * np.arange(6.0)
    )
    lat, lon = np.array([10.02, 10.0, 9.98]), np.array([20.0, 20.03, 20.01])
    stations = pd.DataFrame(
        {"network": "XX", "station": list("ABC"), "latitude": lat, "longitude": lon}
    ).assign(elevation=0.0)
    back = geo.gps2dist_azimuth(10.0, 20.0, lat, lon)[2]
    zne, zrt = (
        synthetic.seismograms(store, source, stations, components=c)
        for c in ("ZNE", "ZRT")
    )
    back = pd.Series(back, index=["XX.A", "XX.B", "XX.C"])
    same(wf.rotate(zne, "NE->RT", back_azimuth=back), zrt, rtol=1e-9)
    same(wf.rotate(zrt, "RT->NE", back_azimuth=dict(back)), zne, rtol=1e-9)


def test_codes_and_coordinates():
    """The codes change, and the ids made of them; the rest stays."""
    patch = seis.Patch.from_obspy(obspy.Stream(station()))
    found = wf.rotate(patch, "NE->RT", back_azimuth=30.0)
    assert found.dims == patch.dims and found.shape == patch.shape
    assert found.get_array("channel").tolist() == ["HHZ", "HHR", "HHT"]
    if "source_id" in patch.coords:
        ids = found.get_array("source_id").tolist()
        assert [name[-1] for name in ids] == list("ZRT")
        assert [name[:-1] for name in ids] == [
            name[:-1] for name in patch.get_array("source_id").tolist()
        ]
    np.testing.assert_array_equal(found.get_array("time"), patch.get_array("time"))
    np.testing.assert_array_equal(found.data[0], patch.data[0])
    # a patch of each channel: the code along no dimension, or as an attr
    lone = seis.Spool.from_obspy(obspy.Stream(station(letters="NE")))
    named = [
        seis.Patch(
            patch.data.reshape(-1),
            {"time": patch.get_coord("time")},
            ("time",),
            {"network": "XX", "station": "A", "channel": f"HH{c}"},
        )
        for patch, c in zip(lone, "NE", strict=True)
    ]
    for spool in (lone, seis.Spool(named)):
        same(
            wf.rotate(spool, "NE->RT", back_azimuth=30.0),
            obspy.Stream(station(letters="NE")).rotate("NE->RT", 30.0),
        )


@pytest.mark.parametrize("dtype", ["float32", "float64", "int16", "int32"])
def test_types(dtype):
    """float32 and 16-bit integers give float32, others float64."""
    traces = obspy.Stream(station(letters="NE", dtype=dtype))
    found = wf.rotate(traces, "NE->RT", back_azimuth=30.0)
    single = dtype in ("float32", "int16")
    assert {tr.data.dtype for tr in found} == {np.dtype("f4" if single else "f8")}
    for tr in traces:
        tr.data = tr.data.astype("float64")
    same(found, traces.rotate("NE->RT", 30.0), rtol=1e-6 if single else 1e-12)


class TestOrientations:
    @pytest.mark.parametrize("of", [TILTED, ARMS], ids=["tilted", "arms"])
    def test_obspys(self, of):
        traces = obspy.Stream(station(letters=of))
        inv = inventory(("A", of))
        args = [x for tr in traces for x in (tr.data, *of[tr.stats.channel[-1]])]
        rotated = obspy.signal.rotate.rotate2zne(*args)
        expected = obspy.Stream(station())
        for tr, samples in zip(expected, rotated, strict=True):
            tr.data = samples
        for given_ in (traces, seis.Patch.from_obspy(traces)):
            same(wf.rotate(given_, "->ZNE", stations=inv), expected, rtol=1e-9)
        table = pd.DataFrame(
            {
                "network": "XX",
                "station": "A",
                "channel": [f"HH{c}" for c in of],
                "latitude": 0.0,
                "longitude": 0.0,
                "elevation": 0.0,
                "azimuth": [a for a, _ in of.values()],
                "dip": [d for _, d in of.values()],
            }
        )
        same(wf.rotate(traces, "->ZNE", stations=table), expected, rtol=1e-9)
        model = seis.Inventory.from_table(table)
        same(wf.rotate(traces, "->ZNE", stations=model), expected, rtol=1e-9)

    @given(
        st.lists(st.floats(0.0, 360.0), min_size=3, max_size=3),
        st.lists(st.floats(-90.0, 90.0), min_size=3, max_size=3),
    )
    def test_movement_comes_back(self, azimuth, dip):
        """Three channels of any directions give the movement that made their
        records, or are left out where they lie in one plane."""
        zne = np.random.default_rng(0).standard_normal((3, 50))
        a, d = np.radians(azimuth), np.radians(dip)
        axes = np.array([-np.sin(d), np.cos(d) * np.cos(a), np.cos(d) * np.sin(a)]).T
        traces = obspy.Stream(station(letters="123", n=50))
        for tr, samples in zip(traces, axes @ zne, strict=True):
            tr.data = samples
        inv = inventory(
            ("A", dict(zip("123", zip(azimuth, dip, strict=True), strict=True)))
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            found = channels(wf.rotate(traces, "->ZNE", stations=inv))
        with np.errstate(divide="ignore"):  # (numpy's, of angles near 0)
            volume = abs(np.linalg.det(axes))
        if volume <= 0.01:
            assert not found and len(caught) == 1
        else:
            got = np.array([found[f"XX.A..HH{c}"] for c in "ZNE"])
            np.testing.assert_allclose(got, zne, atol=1e-10)

    def test_aligned_records_stay(self):
        """What points up, north and east as its code says stays as it is,
        whole and not read: also alone."""
        traces = [trace("XX.A..HHZ", n=500), *station(letters="NE")]
        traces += [trace("XX.B..HHZ")]
        inv = inventory(("A", NORTH), ("B", NORTH))
        spool = seis.Spool.from_obspy(obspy.Stream(traces))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            same(wf.rotate(spool, "->ZNE", stations=inv), obspy.Stream(traces))
        # beside turned horizontals too, which are cut to the common stretch
        inv = inventory(("A", NORTH | {"N": (10.0, 0.0), "E": (100.0, 0.0)}))
        with pytest.warns(MissingWaveformWarning, match=r"1 record.*XX\.B\.\.HHZ"):
            found = channels(wf.rotate(spool, "->ZNE", stations=inv))
        assert {code[-1]: len(x) for code, x in found.items()} == {
            "Z": 500,
            "N": 400,
            "E": 400,
        }
        np.testing.assert_array_equal(found["XX.A..HHZ"], traces[0].data)

    @pytest.mark.parametrize("patches", ["one", "each"])
    @pytest.mark.parametrize(
        ("lengths", "missing"),
        [((300, 300), ""), ((2000, 300), ""), ((2000, 2000), "2")],
    )
    def test_a_vertical_stays_whole(self, lengths, missing, patches):
        """It needs no horizontals: whether they are short or have no
        orientation, it is as it was without them."""
        z = trace("XX.A..HHZ", n=2000)
        pair = [trace(f"XX.A..HH{c}", n=n) for c, n in zip("12", lengths, strict=True)]
        if patches == "one":
            pair = [tr.slice(endtime=T0 + min(lengths) / 100.0 - 0.01) for tr in pair]
        stream = obspy.Stream([z, *pair])
        of = {"Z": (77.0, -90.0), "1": (30.0, 0.0), "2": (120.0, 0.0)}
        if missing:
            of[missing] = (None, None)
        inv = inventory(("A", of))
        given_ = seis.Spool.from_obspy(stream)
        if patches == "one":
            given_ = seis.Spool([given_[0], seis.Patch.from_obspy(stream[1:])])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            found = channels(wf.rotate(given_, "->ZNE", stations=inv))
        np.testing.assert_array_equal(found.pop("XX.A..HHZ"), z.data)
        if missing:
            assert not found and len(caught) == 1
            assert "2 record(s) left out: the inventory has no one orientation" in str(
                caught[0].message
            )
        else:
            assert not caught
            assert [len(x) for x in found.values()] == [300, 300]

    @pytest.mark.parametrize("overlap", [0, 1, 50])
    @pytest.mark.parametrize("patches", ["one", "each"])
    def test_days_that_share_samples(self, overlap, patches):
        """As requests up to 24:00:00 give them: the verticals stay as they
        are, and north and east have no time twice."""
        days = [
            obspy.Stream(station(letters="Z12", start=k * (400 - overlap) / 100.0))
            for k in range(3)
        ]
        whole = obspy.Stream(station(letters="Z12", n=3 * 400 - 2 * overlap))
        for tr in (tr for k, day in enumerate(days) for tr in day):
            long = whole.select(id=tr.id)[0]
            tr.data = long.slice(tr.stats.starttime, tr.stats.endtime).data
        inv = inventory(("A", {"Z": (0.0, -90.0), "1": (30.0, 0.0), "2": (120.0, 0.0)}))
        given_ = (
            [seis.Patch.from_obspy(day) for day in days]
            if patches == "one"
            else [seis.Patch.from_obspy(tr) for day in days for tr in day]
        )
        found = wf.rotate(seis.Spool(given_), "->ZNE", stations=inv).to_obspy()
        for tr, day in zip(found.select(component="Z"), days, strict=True):
            assert tr.stats.starttime == day[0].stats.starttime
            np.testing.assert_array_equal(tr.data, day[0].data)
        level = found.select(component="[NE]")
        assert not level.get_gaps()
        expected = wf.rotate(whole, "->ZNE", stations=inv)
        same(level.merge(), expected.to_obspy().select(component="[NE]"))

    def test_epochs(self):
        """The orientation is that of the record's time; a record over a
        change of it is left out, and one over a change of the epoch alone is
        not."""
        turned = {"Z": (0.0, -90.0), "1": (30.0, 0.0), "2": (120.0, 0.0)}
        traces = obspy.Stream(station(letters="Z12"))
        change = T0 + 2.0

        def epochs(after):
            """``turned`` up to the change, then ``after``."""
            first = inventory(("A", turned), end_date=change)
            return first + inventory(("A", after), start_date=change)

        with pytest.warns(
            MissingWaveformWarning, match="cut the records at the change"
        ):
            assert not len(wf.rotate(traces, "->ZNE", stations=epochs(TILTED)))
        expected = wf.rotate(traces, "->ZNE", stations=inventory(("A", turned)))
        same(wf.rotate(traces, "->ZNE", stations=epochs(turned)), expected)
        early = traces.slice(T0, change - 0.01)
        same(
            wf.rotate(early, "->ZNE", stations=epochs(TILTED)),
            expected.to_obspy().slice(T0, change - 0.01),
        )

    @pytest.mark.parametrize("n", [1, 2, 400])
    def test_a_sample_beyond_the_change(self, n):
        """A day that starts 3 ms before the change of its first midnight, or
        ends with the first sample after its last, has one orientation."""
        turned = {"Z": (0.0, -90.0), "1": (30.0, 0.0), "2": (120.0, 0.0)}
        old, new = (inventory(("A", of)) for of in (turned, TILTED))
        early, late = station(letters="Z12", n=n), station(letters="Z12", n=n)
        for tr in early:  # (its last sample is at the change)
            tr.stats.starttime = T0 - (n - 1) / 100.0
        for tr in late:
            tr.stats.starttime = T0 - 0.003
        inv = inventory(("A", turned), end_date=T0) + inventory(
            ("A", TILTED), start_date=T0
        )
        if n > 1:  # (one sample is in the epoch of its time)
            for traces, own in ((early, old), (late, new)):
                found = wf.rotate(traces, "->ZNE", stations=inv)
                same(found, wf.rotate(traces, "->ZNE", stations=own))
        for tr in early:
            tr.stats.starttime = T0
        same(
            wf.rotate(early, "->ZNE", stations=inv),
            wf.rotate(early, "->ZNE", stations=new),
        )

    def test_a_channel_listed_twice(self):
        """For one epoch with other angles: which is right is not known."""
        of = {"Z": (0.0, -90.0), "1": (30.0, 0.0), "2": (120.0, 0.0)}
        for one, count in ((75.0, 2), (30.0, 0)):
            inv = inventory(("A", of), ("A", of | {"1": (one, 0.0)}))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                found = wf.rotate(station(letters="Z12"), "->ZNE", stations=inv)
            assert len(found) == 3 - count
            assert [
                f"{count} record(s) left out" in str(w.message) for w in caught
            ] == [True] * bool(count)

    def test_in_one_plane(self):
        of = {"Z": (0.0, -90.0), "1": (30.0, 0.0), "2": (210.0, 0.0)}
        with pytest.warns(MissingWaveformWarning, match=r"2 record.*in one plane"):
            found = wf.rotate(
                station(letters="Z12"), "->ZNE", stations=inventory(("A", of))
            )
        assert [tr.id for tr in found.to_obspy()] == ["XX.A..HHZ"]

    def test_a_station_whose_codes_change(self):
        """Z12 up to a day, ZNE after it: both are rotated."""
        turned = {"Z": (0.0, -90.0), "1": (30.0, 0.0), "2": (120.0, 0.0)}
        new = {"N": (10.0, 0.0), "E": (100.0, 0.0)}
        traces = station(letters="Z12") + station(start=10.0)
        inv = inventory(("A", turned | new))
        found = wf.rotate(obspy.Stream(traces), "->ZNE", stations=inv)
        for start, part in ((T0, traces[:3]), (T0 + 10.0, traces[3:])):
            own = [tr for tr in found.to_obspy() if tr.stats.starttime == start]
            same(
                obspy.Stream(own), wf.rotate(obspy.Stream(part), "->ZNE", stations=inv)
            )

    def test_codes_that_change_beside_one_vertical(self):
        """The vertical goes with the old horizontals, then with the new."""
        new = {"N": (10.0, 0.0), "E": (100.0, 0.0)}
        z = trace("XX.A..HHZ", n=800)
        old, late = station(letters="12"), station(letters="NE", start=4.0)
        inv = inventory(("A", TILTED | new))
        found = wf.rotate(obspy.Stream([z, *old, *late]), "->ZNE", stations=inv)
        assert len(found) == 6
        for start, horizontals in ((T0, old), (T0 + 4.0, late)):
            own = [tr for tr in found.to_obspy() if tr.stats.starttime == start]
            part = obspy.Stream([z.slice(start, start + 3.99), *horizontals])
            same(obspy.Stream(own), wf.rotate(part, "->ZNE", stations=inv))

    @pytest.mark.parametrize("seconds", [2.0, -2.0])
    def test_an_epoch_of_part_of_a_record(self, seconds):
        """A record is left out, but for half a sample at its ends."""
        traces = obspy.Stream(station(letters="Z12"))
        name = "start_date" if seconds > 0 else "end_date"
        end = T0 if seconds > 0 else traces[0].stats.endtime
        inv = inventory(("A", TILTED), **{name: end + seconds})
        with pytest.warns(MissingWaveformWarning, match="no one orientation"):
            assert not len(wf.rotate(traces, "->ZNE", stations=inv))
        inv = inventory(("A", TILTED), **{name: end + seconds / 500.0})
        assert len(wf.rotate(traces, "->ZNE", stations=inv)) == 3

    def test_without_orientation(self):
        traces = station(letters="Z12") + station("B", letters="Z12")
        missing = {"Z": (0.0, -90.0), "1": (None, None), "2": (90.0, 0.0)}
        inv = inventory(("A", missing))
        with pytest.warns(MissingWaveformWarning, match=r"5 record\(s\)"):
            found = wf.rotate(
                seis.Spool(map(seis.Patch.from_obspy, traces)), "->ZNE", stations=inv
            )
        assert isinstance(found, seis.Spool)
        assert list(channels(found)) == ["XX.A..HHZ"]


class TestTimes:
    def test_common_stretch(self):
        """Only what both horizontals cover is rotated, in each stretch; the
        vertical stays whole."""
        north = [trace("XX.A..HHN", n=1000)]
        east = [
            trace("XX.A..HHE", n=300, start=1.0),
            trace("XX.A..HHE", n=900, start=6.0, seed=3),
        ]
        z = trace("XX.A..HHZ", n=1200)
        spool = seis.Spool.from_obspy(obspy.Stream([*north, *east, z]))
        found = wf.rotate(spool, "NE->RT", back_azimuth=40.0).to_obspy()
        assert len(found) == 5
        assert len(found.select(component="Z")[0]) == 1200
        for first, count, part in ((100, 300, east[0]), (600, 400, east[1])):
            start = T0 + first / 100.0
            own = obspy.Stream([north[0].slice(start, start + (count - 1) / 100), part])
            own = obspy.Stream(
                tr.slice(start, start + (count - 1) / 100.0) for tr in own
            )
            expected = own.copy().rotate("NE->RT", 40.0)
            got = obspy.Stream(
                tr for tr in found if tr.stats.starttime == start and len(tr) == count
            )
            assert len(got) == 2
            same(got, expected)

    def test_gaps(self):
        """Gaps of a trace (masked samples) split it."""
        traces = obspy.Stream(station(letters="NE"))
        masked = traces.copy()
        mask = np.zeros(400, dtype=bool)
        mask[100:150] = True
        masked[0].data = np.ma.masked_array(masked[0].data, mask)
        found = wf.rotate(masked, "NE->RT", back_azimuth=40.0)
        whole = traces.rotate("NE->RT", 40.0)
        found = found.to_obspy()
        assert sorted(len(tr) for tr in found) == [100, 100, 250, 250]
        for tr in found:
            first = round((tr.stats.starttime - T0) * 100)
            (same_channel,) = whole.select(id=tr.id)
            np.testing.assert_allclose(
                tr.data, same_channel.data[first : first + len(tr)], atol=1e-9
            )

    @pytest.mark.parametrize("kind", ["spool", "stream"])
    def test_grids_half_a_sample_apart(self, kind):
        """The nearest samples go together, at the times of the first
        component."""
        traces = [trace("XX.A..HHN"), trace("XX.A..HHE", start=0.0049)]
        stream = obspy.Stream(traces)
        given_ = seis.Spool.from_obspy(stream) if kind == "spool" else stream
        found = wf.rotate(given_, "NE->RT", back_azimuth=40.0).to_obspy()
        assert all(tr.stats.starttime == T0 for tr in found)
        traces[1].stats.starttime = T0
        same(found, stream.rotate("NE->RT", 40.0))

    def test_halfway_between_samples(self):
        """A record cut in two pairs its samples as the whole does."""
        north = trace("XX.A..HHN")
        east = trace("XX.A..HHE", start=0.005)
        cut = [east.slice(endtime=T0 + 1.005), east.slice(T0 + 1.015)]
        whole, parts = (
            wf.rotate(obspy.Stream([north, *rest]), "NE->RT", back_azimuth=40.0)
            for rest in ([east], cut)
        )
        assert len(parts) == 4
        same(parts.to_obspy().merge(), whole)

    def test_horizontals_on_both_sides(self):
        """Of the vertical's samples, each less than half a sample away."""
        traces = station(letters="Z12")
        expected = wf.rotate(traces, "->ZNE", stations=inventory(("A", TILTED)))
        traces[1].stats.starttime += 0.004
        traces[2].stats.starttime -= 0.004
        found = wf.rotate(traces, "->ZNE", stations=inventory(("A", TILTED)))
        found = found.to_obspy()
        assert all(tr.stats.starttime == T0 for tr in found)
        same(found, expected)

    @pytest.mark.parametrize("kind", [obspy.Stream, seis.Spool.from_obspy])
    def test_overlaps(self, kind):
        """No time is there twice: the record that begins first is taken."""
        north = trace("XX.A..HHN", n=1000)
        early = trace("XX.A..HHE", n=500)
        late = trace("XX.A..HHE", n=600, start=4.0, seed=3)
        within = trace("XX.A..HHE", n=100, start=1.0, seed=4)
        with pytest.warns(MissingWaveformWarning, match=r"1 record\(s\).*HHE"):
            found = wf.rotate(
                kind(obspy.Stream([north, early, late, within])),
                "NE->RT",
                back_azimuth=40.0,
            )
        found = found.to_obspy()
        assert sorted(len(tr) for tr in found) == [500, 500, 500, 500]
        assert not found.get_gaps()
        east = early.copy()
        east.data = np.concatenate([early.data, late.data[100:]])
        expected = obspy.Stream([north, east]).rotate("NE->RT", 40.0)
        same(found.merge(), expected)

    def test_rates(self):
        """Rates that differ in their last digits are one, other ones not."""
        near = [trace("XX.A..HHN"), trace("XX.A..HHE", rate=100.00001)]
        found = wf.rotate(obspy.Stream(near), "NE->RT", back_azimuth=40.0)
        found = found.to_obspy()
        assert {tr.id[-1] for tr in found} == set("RT")
        assert {tr.stats.sampling_rate for tr in found} == {100.0}
        other = [trace("XX.A..HHN"), trace("XX.A..HHE", rate=50.0)]
        with pytest.warns(
            MissingWaveformWarning, match=r"2 record\(s\) left out: no NE"
        ):
            assert not len(wf.rotate(obspy.Stream(other), "NE->RT", back_azimuth=40.0))
        # (over a million samples these rates drift apart by two samples)
        far = [
            trace(f"XX.A..HH{c}", n=2_000_000, rate=r)
            for c, r in (("N", 100.0), ("E", 100.0001))
        ]
        with pytest.warns(MissingWaveformWarning, match=r"2 record\(s\)"):
            wf.rotate(obspy.Stream(far), "NE->RT", back_azimuth=40.0)

    def test_without_partner(self):
        traces = [*station(), trace("XX.B..HHN"), trace("XX.C..HHZ")]
        with pytest.warns(MissingWaveformWarning) as caught:
            found = wf.rotate(obspy.Stream(traces), "NE->RT", back_azimuth=40.0)
        assert len(caught) == 1 and "XX.B..HHN" in str(caught[0].message)
        assert sorted(tr.id for tr in found.to_obspy()) == [
            "XX.A..HHR",
            "XX.A..HHT",
            "XX.A..HHZ",
            "XX.C..HHZ",
        ]

    def test_every_record_is_counted(self):
        traces = [trace("XX.A..HHN", start=10.0 * k) for k in range(24)]
        with pytest.warns(
            MissingWaveformWarning, match=r"^23 record\(s\).*or an earlier record"
        ):
            wf.rotate([*traces, trace("XX.A..HHE")], "NE->RT", back_azimuth=1.0)

    def test_horizontals_of_other_names(self):
        """1 and 2 stay, with a warning of what to do first."""
        traces = [*station(), *station("B", "Z12"), *station("C", "Z1")]
        with pytest.warns(MissingWaveformWarning) as caught:
            found = wf.rotate(traces, "NE->RT", back_azimuth={"XX.A": 40.0})
        assert len(caught) == 1
        message = str(caught[0].message)
        assert message.startswith("1 instrument(s) left as they are: rotate them with")
        assert message.endswith("XX.B..HH[12]")
        assert len(found) == 8

    def test_bands_are_apart(self):
        """Locations, bands and instruments are not mixed."""
        codes = ["XX.A.00.HHN", "XX.A.10.HHE", "XX.A.00.BHE", "XX.A.00.HNE"]
        with pytest.warns(MissingWaveformWarning, match=r"4 record\(s\)"):
            assert not len(
                wf.rotate(obspy.Stream(map(trace, codes)), "NE->RT", back_azimuth=1.0)
            )

    def test_patch_left_empty(self):
        patch = seis.Patch.from_obspy(trace("XX.A..HHN"))
        with pytest.warns(MissingWaveformWarning):
            found = wf.rotate(patch, "NE->RT", back_azimuth=1.0)
        assert isinstance(found, seis.Patch) and found.size == 0


class TestPatches:
    def test_records_that_stay_are_not_read(self, tmp_path):
        """Also where other channels of their patch are left out."""
        obspy.Stream(station("A", "Z") + station("B", "Z") + station("C", "Z")).write(
            tmp_path / "z.mseed", "MSEED"
        )
        spool = seis.spool(tmp_path / "z.mseed")
        assert len(spool) == 1
        inv = inventory(("A", NORTH), ("B", NORTH))
        with pytest.warns(MissingWaveformWarning, match=r"XX\.C\.\.HHZ"):
            found = wf.rotate(spool, "->ZNE", stations=inv)
        assert found[0].get_array("station").tolist() == ["A", "B"]
        assert not found[0]._raw.is_loaded
        expected = spool[0].data[:2]
        np.testing.assert_array_equal(found[0].data, expected)

    def test_codes_as_attrs(self):
        """Those of a patch of one channel without a dimension for it."""

        def scalar(tr):
            array = seis.Patch.from_obspy(tr).to_xarray().isel(seed_id=0)
            return seis.Patch.from_xarray(array)

        spool = seis.Spool(map(scalar, station(letters="NE")))
        found = wf.rotate(spool, "NE->RT", back_azimuth=40.0)
        for patch, code in zip(found, "RT", strict=True):
            assert patch.attrs["channel"] == f"HH{code}"
            assert patch.attrs["seed_id"] == f"XX.A..HH{code}"
            assert patch.attrs["source_id"] == f"FDSN:XX_A__H_H_{code}"


class TestRefused:
    def test_arguments(self):
        traces = obspy.Stream(station())
        with pytest.raises(ValueError, match="method: must be one of NE->RT"):
            wf.rotate(traces, "ZNE->LQT", back_azimuth=1.0)
        with pytest.raises(ValueError, match="takes back_azimuth, and not stations"):
            wf.rotate(traces, "NE->RT")
        with pytest.raises(ValueError, match="takes stations, and not back_azimuth"):
            wf.rotate(traces, "->ZNE", back_azimuth=1.0, stations=inventory())
        with pytest.raises(TypeError, match=r"^stations: must be a path, .* got list$"):
            wf.rotate(traces, "->ZNE", stations=[inventory()])
        with pytest.raises(ValueError, match=r"back_azimuth: none for XX\.A"):
            wf.rotate(traces, "NE->RT", back_azimuth={"XX.B": 1.0})
        for angle in (np.nan, "N", {"XX.A": None}):
            with pytest.raises(ValueError, match=r"^back_azimuth: .* for XX\.A, not a"):
                wf.rotate(traces, "NE->RT", back_azimuth=angle)
        table = pd.DataFrame({"network": ["XX"], "station": "A", "elevation": 0.0})
        with pytest.raises(ValueError, match="stations: there is no column azimuth, d"):
            table = table.assign(latitude=0.0, longitude=0.0)
            wf.rotate(traces, "->ZNE", stations=table)

    def test_units(self):
        north, east = map(seis.Patch.from_obspy, station(letters="NE"))
        spool = seis.Spool(
            [north.update_attrs(data_units="m/s"), east.update_attrs(data_units="m")]
        )
        with pytest.raises(
            ValueError, match=r"XX\.A\.\.HHN is in m ?/ ?s and XX\.A\.\.HHE in m:"
        ):
            wf.rotate(spool, "NE->RT", back_azimuth=1.0)

    def test_codes_that_are_there(self):
        """Two channels would have them, unless at other times."""
        patch = seis.Patch.from_obspy(obspy.Stream(station(letters="NERT")))
        with pytest.raises(ValueError, match=r"has XX\.A\.\.HHR beside XX\.A\.\.HHN"):
            wf.rotate(patch, "NE->RT", back_azimuth=1.0)
        traces = station(letters="NE") + station(letters="RT", start=9.0)
        assert len(wf.rotate(obspy.Stream(traces), "NE->RT", back_azimuth=1.0)) == 4

    def test_codes_of_several_channels(self):
        patch = seis.Patch.from_obspy(obspy.Stream(station(letters="NNE")))
        with pytest.raises(ValueError, match="several channels of a patch"):
            wf.rotate(patch, "NE->RT", back_azimuth=1.0)
