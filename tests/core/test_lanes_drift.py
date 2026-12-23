"""
A clock that drifts moves the times of the samples and nothing else.

The reader spreads what the clock of a recording went from the rate that its
file states over its samples, so the labels of such a patch have a step of
their own. What a channel is, what joins, and the filters and windows made for
a rate go by the rate stated (`_lanes.Lanes.rate`).
"""

from __future__ import annotations

import io

import numpy as np
import obspy
import pandas as pd
import pytest

import seis
import seis.waveform as wf
from seis import core, examples, pick, source
from seis.core import _lanes

T0 = obspy.UTCDateTime("2024-01-01")


def steady(second: float) -> float:
    return 0.0


def jump(second: float) -> float:
    """A clock set 0.3 of a sample later after 30 s."""
    return 0.003 if second >= 30.0 else 0.0


def drift(second: float) -> float:
    """A clock that loses 20 parts in a million."""
    return 20e-6 * second


def record(path, data, clock, *, start=0.0, code="XX.A..HHZ", rate=100.0, zero=T0):
    """
    Add a channel to a miniSEED file in records of 100 samples, each at the
    time of ``clock`` (its delay, s) for the seconds its recorder counted
    after ``zero``.
    """
    names = ("network", "station", "location", "channel")
    header = dict(zip(names, code.split("."), strict=True), sampling_rate=rate)
    with open(path, "ab") as file:
        for first in range(0, len(data), 100):
            second = start + first / rate
            header["starttime"] = zero + second + clock(second)
            part = io.BytesIO()
            trace = obspy.Trace(data[first : first + 100], header)
            trace.write(part, "MSEED", reclen=1024, encoding="FLOAT32")
            file.write(part.getvalue())
    return path


def noise(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n).astype("f4")


def stretch(data, rate, *, start=0.0, code="XX.A..HHZ") -> seis.Patch:
    """A patch that states ``rate`` (Hz), ``start`` s after `T0`."""
    return seis.Patch.from_timeseries(
        data,
        start=np.datetime64((T0 + start).ns, "ns"),
        step=1 / rate,
        channel=code,
    ).update_attrs(sample_rate=rate)


def steps(spool) -> set:
    return {patch.get_coord("time").step_exact for patch in spool}


class TestContents:
    def test_a_gap_after_a_jump(self, tmp_path):
        path = tmp_path / "day.mseed"
        record(path, noise(6000), jump)
        record(path, noise(3000), jump, start=70.0)
        spool = seis.spool(path)
        assert len(steps(spool)) == 2
        (channel,) = spool.get_channels().itertuples()
        assert (channel.sampling_rate, channel.n_records) == (100.0, 2)
        (gap,) = spool.get_gaps().itertuples()
        assert gap.sampling_rate == 100.0
        assert gap.duration == pytest.approx(10.0, abs=1e-4)

    def test_files_of_which_some_jump(self, tmp_path):
        for k in range(4):
            start = 1000.0 * k
            clock = (lambda s, t=start: jump(s - t)) if k in (0, 2) else steady
            record(tmp_path / f"{k}.mseed", noise(6000), clock, start=start)
        spool = seis.spool(sorted(tmp_path.glob("*.mseed")))
        assert len(steps(spool)) == 2
        assert spool.get_channels()["n_records"].tolist() == [4]
        gaps = spool.get_gaps()["duration"]
        np.testing.assert_allclose(gaps, [940.0] * 3, rtol=0, atol=0.004)


class TestChunk:
    @pytest.mark.parametrize(
        ("clock", "spans"),
        [
            (drift, [(0, 36_000), (30_000, 78_000)]),
            (jump, [(0, 10_000), (2_500, 15_000)]),
            (drift, [(0, 36_000), (36_000, 78_000)]),
        ],
        ids=["overlap", "windows", "next"],
    )
    def test_files_join(self, tmp_path, clock, spans):
        """With every sample once, within an interval of its time."""
        data = noise(spans[-1][1])
        for k, (first, last) in enumerate(spans):
            at = {"start": first / 100.0}
            record(tmp_path / f"{k}.mseed", data[first:last], clock, **at)
        spool = seis.spool(sorted(tmp_path.glob("*.mseed")))
        assert len(steps(spool)) == 2
        (patch,) = spool.chunk(time=None)
        np.testing.assert_array_equal(patch.data[0], data)
        assert patch.attrs["sample_rate"] == 100.0
        second = np.arange(0, len(data), 100) / 100.0
        true = [(T0 + s + clock(s)).ns for s in second]
        labels = patch.get_coord("time").values.astype("i8")[::100]
        assert abs(labels - true).max() < 1e7
        assert _lanes.lanes(patch).rate.tolist() == [100.0]

    def test_rates_that_differ_stay_apart(self, tmp_path):
        """However near they are, as each file states its own."""
        for k, rate in enumerate((100.0, 99.99)):
            path = tmp_path / f"{k}.mseed"
            record(path, noise(500), steady, start=5.0 * k, rate=rate)
        spool = seis.spool(sorted(tmp_path.glob("*.mseed")))
        assert len(spool.chunk(time=None)) == 2

    def test_measured_rates(self):
        """A digitizer that measures its rate states it record by record:
        these are of one file of 2000. The records of a channel join, and its
        rate is the one that most have."""
        one = (20.0, 19.999956130981445, 19.999975204467773, 20.0)
        others = (20.000026702880859, 19.999956130981445)
        parts = [
            stretch(noise(1000, k), rate, start=50.0 * k, code=code)
            for code, rates in (("XX.A..BHZ", one), ("XX.B..BHZ", others))
            for k, rate in enumerate(rates)
        ]
        spool = seis.Spool(parts)
        assert [p.shape for p in spool.chunk(time=None)] == [(1, 4000), (1, 2000)]
        channels = spool.get_channels()
        assert list(channels["sampling_rate"]) == [20.0, 19.999956130981445]
        assert list(channels["n_records"]) == [4, 2]
        assert len(spool.get_gaps()) == 0

    @pytest.mark.parametrize("other", [99.9995, 100.0, 100.0012])
    def test_the_rates_of_another_channel(self, other):
        """They do not decide what is one rate in this one."""
        parts = [
            stretch(noise(2000), 100.0),
            stretch(noise(2000), 100.0008, start=20.0),
            stretch(noise(2000), other, code="XX.B..HHZ"),
        ]
        shapes = [p.shape for p in seis.Spool(parts).chunk(time=None)]
        assert sorted(shapes) == [(1, 2000), (1, 4000)]

    def test_patches_without_codes(self):
        """Each keeps the rate that it states, but for its last digits."""
        parts = [
            seis.Patch(
                noise(1000),
                {"time": stretch(noise(1000), rate, start=s).coords["time"]},
                ("time",),
                {"sample_rate": rate},
            )
            for rate, s in ((1000.0, 0.0), (500.0, 100.0), (500.001, 102.0))
        ]
        joined = seis.Spool(parts).chunk(time=None)
        assert [p.shape for p in joined] == [(1000,), (2000,)]
        assert [p.attrs["sample_rate"] for p in joined] == [1000.0, 500.0]
        assert _lanes.lanes(joined).rate.tolist() == [1000.0, 500.0]


class TestStatedRate:
    @pytest.fixture
    def patch(self, tmp_path):
        (patch,) = seis.spool(record(tmp_path / "a.mseed", noise(36_000), drift))
        return patch

    def test_lanes(self, patch):
        lanes = _lanes.lanes(patch)
        assert lanes.rate.tolist() == [100.0]
        assert lanes.speed[0] == pytest.approx(1 - 20e-6, abs=1e-7)
        assert lanes.step[0] == pytest.approx(
            float(patch.coords["time"].step_exact * 10**9)
        )

    def test_decimated(self, patch):
        out = patch.decimate(time=4)
        assert out.attrs["sample_rate"] == 25.0
        lanes = _lanes.lanes(out)
        assert lanes.rate.tolist() == [25.0]
        assert lanes.speed[0] == pytest.approx(1 - 20e-6, abs=1e-7)

    @pytest.mark.parametrize("rate", [50.0, 99.0])
    def test_resampled(self, patch, rate):
        """The new samples are where the times say."""
        out = patch.resample(time=1 / rate)
        assert out.attrs["sample_rate"] == pytest.approx(rate, rel=1e-12)
        lanes = _lanes.lanes(out)
        assert lanes.rate[0] == pytest.approx(rate, rel=1e-12)
        assert lanes.speed.tolist() == [1.0]

    def test_filtered(self, patch):
        assert patch.pass_filter(time=(1, 10)).attrs["sample_rate"] == 100.0

    def test_other_samples_with_old_attrs(self, patch):
        """The attr of other samples says nothing."""
        time = seis.get_coord(start=np.datetime64("2024-01-01"), step=0.02, shape=9)
        new = seis.Patch(noise(9), {"time": time}, ("time",), patch.attrs)
        lanes = _lanes.lanes(new)
        assert (lanes.rate.tolist(), lanes.speed.tolist()) == ([50.0], [1.0])
        # (a whole number, as of a patch made by hand)
        whole = _lanes.lanes(new.update_attrs(sample_rate=50))
        assert (whole.rate.tolist(), whole.speed.tolist()) == ([50.0], [1.0])


class TestTimes:
    """Where a time is in a recording whose clock went six samples off."""

    @pytest.fixture
    def lanes(self, tmp_path):
        # (100 parts in a million, over ten minutes)
        path = record(tmp_path / "a.mseed", noise(60_000), lambda s: 1e-4 * s)
        return _lanes.lanes(seis.spool(path))

    @pytest.mark.parametrize("second", [0.0, 300.0, 590.0])
    def test_the_sample_at_a_time(self, lanes, second):
        time = (T0 + 1.0001 * second).ns
        at = ("XX", "A", "", "HHZ", time)
        lane, index = lanes.find(at, "Z")
        assert (lane, index) == (0, pytest.approx(100.0 * second, abs=0.05))
        assert lanes.since(time, 0) == pytest.approx(second, abs=5e-4)
        label = lanes.times([round(index)], [0]).astype("i8")[0]
        assert abs(label - time) < 1e6

    def test_windows(self, lanes):
        picks = pd.DataFrame(
            {
                "event_id": "e",
                "network": "XX",
                "station": "A",
                "location": "",
                "channel": "HHZ",
                "phase_hint": "P",
                "time": [pd.Timestamp((T0 + 1.0001 * 590.0).ns)],
            }
        )
        (window,) = wf.trim_to(lanes.waveforms(), picks, pre=1.0, post=2.0)
        np.testing.assert_array_equal(window.data[0], lanes.samples(0)[58_900:59_201])


class TestSource:
    """Picks on the same samples give the same amplitudes, though the clock
    went four samples off in 80 s."""

    @pytest.fixture(scope="class")
    def events(self, tmp_path_factory):
        """The spool and the catalog, on time and late."""
        data = examples.make_source(n_events=1, n_stations=3, seed=3)
        traces = data.waveforms.to_obspy()
        folder = tmp_path_factory.mktemp("source")
        zero = traces[0].stats.starttime
        out = []
        for drift in (0.0, 5e-4):
            path = folder / f"{drift}.mseed"
            for trace in traces:
                samples = trace.data.astype("f4")
                late = lambda second, drift=drift: drift * second  # noqa: E731
                record(path, samples, late, code=trace.id, zero=zero)
            catalog = core.to_catalog(data.catalog)
            for pick_ in catalog[0].picks:
                after = (pick_.time - zero) * drift
                catalog = catalog.substitute(
                    pick_, pick_.replace(time=pick_.time + after)
                )
            out.append((seis.spool(path), catalog))
        assert len(steps(out[1][0]) | steps(out[0][0])) == 2
        return data.inventory, out

    @pytest.mark.parametrize("phase", ["P", "S"])
    def test_spectra(self, events, phase):
        want, found = (
            source.spectra(catalog, spool, phase=phase) for spool, catalog in events[1]
        )
        assert found.shape == want.shape and want.shape[0] == 12
        np.testing.assert_allclose(found.data, want.data, rtol=1e-9)
        for name in ("noise", "weight", "snr"):
            ours, theirs = (spec.get_array(name) for spec in (found, want))
            np.testing.assert_allclose(ours, theirs, rtol=1e-9, err_msg=name)

    def test_local_magnitudes(self, events):
        inventory, pairs = events
        want, found = (
            source.local_magnitudes(catalog, inventory, source.wood_anderson(spool))[0]
            for spool, catalog in pairs
        )
        amplitudes = [
            [a.generic_amplitude for a in e.amplitudes] for e in (want, found)
        ]
        assert len(amplitudes[0]) == 6
        np.testing.assert_allclose(amplitudes[1], amplitudes[0], rtol=1e-9)


@pytest.fixture
def components(tmp_path):
    """Three that begin or end elsewhere, as the records of most files do,
    with one clock: a P onset after 25 s and an S onset after 40 s."""
    onset = np.zeros(6000)
    onset[2500:] += 8.0
    onset[4000:] += 30.0
    paths = {}
    for name, clock in (("steady", steady), ("jump", jump)):
        paths[name] = tmp_path / f"{name}.mseed"
        for k, (c, n) in enumerate((("Z", 5600), ("N", 6000), ("E", 5900))):
            data = (noise(6000, k) * (1.0 + onset)).astype("f4")[:n]
            record(paths[name], data, clock, code=f"XX.A..HH{c}")
    return paths


class TestComponents:
    def test_common(self, components):
        spool = seis.spool(components["jump"])
        assert len(steps(spool)) == 3
        assert _lanes.lanes(spool).common([0, 1, 2]) == ([0, 0, 0], 5600)

    def test_rotate(self, components, recwarn):
        out = [
            wf.rotate(seis.spool(components[name]), "NE->RT", back_azimuth=33.0)
            for name in ("steady", "jump")
        ]
        want, found = (
            {tuple(p.coords["channel"].values.to_pylist()): p for p in x} for x in out
        )
        assert found.keys() == want.keys()
        for key, patch in found.items():
            np.testing.assert_array_equal(patch.data, want[key].data)
        assert not recwarn.list

    def test_ar_aic(self, components, recwarn):
        want, found = (pick.ar_aic(seis.spool(components[n])) for n in components)
        assert found["phase_hint"].tolist() == want["phase_hint"].tolist() == ["P", "S"]
        off = (found["time"] - want["time"]).dt.total_seconds()
        assert (off.abs() <= 0.003).all()
        assert not recwarn.list

    @pytest.mark.parametrize("rate", [None, 100.0])
    def test_isola(self, components, rate):
        from seis.source.isola import _catalog

        lanes = _lanes.lanes(seis.spool(components["jump"]))
        (comps,) = lanes.by_instrument.values()
        origin = (T0 + 45.0).ns
        found = _catalog._select(lanes, comps, rate, origin, 800, None, False, None)
        assert found is not None
        rate, n, _, trio = found
        assert (rate, n) == (100.0, 800)
        assert len({first for _, first, _ in trio}) == 1

    def test_cluster(self, tmp_path):
        paths = []
        for k in range(4):
            path = tmp_path / f"{k}.mseed"
            start, clock = 1000.0 * k, steady if k % 2 else jump
            data = noise(6000) + 0.1 * noise(6000, k + 1)
            later = lambda s, t=start, clock=clock: clock(s - t)  # noqa: E731
            paths.append(record(path, data, later, start=start))
        spool = seis.spool(paths)
        assert len(steps(spool)) == 2
        found = wf.cluster(spool)
        assert found.pairs.attrs["sampling_rate"] == 100.0
        assert (found.pairs.data > 0.9).all()
        assert len(wf.trim_to(spool, found, pre=-1.0, post=50.0)) == 4

    @pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2), (2, 1, 0)])
    def test_cluster_whatever_the_order(self, order):
        """The second rate is as good as each of the others, which are not as
        good as one another."""
        parts = [stretch(noise(500), 100.0 + 0.0008 * k) for k in order]
        with pytest.raises(ValueError, match="must share one sampling rate"):
            wf.cluster(seis.Spool(parts))
        assert len(wf.cluster(seis.Spool(parts[:2])).traces) == 2
