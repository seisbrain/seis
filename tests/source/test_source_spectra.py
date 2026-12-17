"""seis.source.spectra: windows, spectra of synthetic Brune pulses and
the Dataset."""

from __future__ import annotations

import numpy as np
import pytest
from obspy import Stream
from source_helpers import FC, T_STAR, dataset, s_spectra

from seis import source
from seis.core import tables as T
from seis.core import to_obspy
from seis.source import core


def brune_displacement(f, m0_over_c, fc, t_star):
    return m0_over_c / (1 + (f / fc) ** 2) * np.exp(-np.pi * f * t_star)


def test_dataset_layout():
    spec = s_spectra()
    assert spec.attrs["phase"] == "S"
    assert spec.signal.dims == ("spectrum", "frequency")
    # Three components and one combined spectrum per station and event.
    assert spec.sizes["spectrum"] == 2 * 8 * 4
    combined = spec.where(spec.combined, drop=True)
    assert set(combined.channel.values) == {"HHH"}
    assert (spec.signal_end - spec.signal_start == np.timedelta64(5, "s")).all()
    noise = spec.noise_end - spec.noise_start
    assert (noise == np.timedelta64(5, "s")).all()
    assert (spec.noise_end <= spec.signal_start).all()
    f = spec.frequency.values
    np.testing.assert_allclose(np.diff(np.log10(f)), 0.04, rtol=1e-9)
    assert f[0] == pytest.approx(0.5) and f[-1] <= 30.0


def test_combined_spectrum_shape_follows_brune():
    """The combined S spectrum is a Brune spectrum (up to the 1/r scale):
    its ratio to the true shape is flat within a few percent."""
    spec = s_spectra()
    d = dataset()
    events = list(d.truth.event_id)
    for k in np.flatnonzero(spec.combined.values):
        e = events.index(str(spec.event_id.values[k]))
        f = spec.frequency.values
        shape = brune_displacement(f, 1.0, FC[e], T_STAR)
        ratio = spec.signal.values[k] / shape
        band = (f >= 1.0) & (f <= 15.0)
        assert np.ptp(np.log10(ratio[band])) < 0.05
        assert spec.snr.values[k] > 10
        weight = spec.weight.values[k]
        assert np.nanmax(weight) == 1.0 and np.nanmin(weight) > 0


def test_p_windows_end_at_the_s_pick():
    d = dataset()
    spec = source.spectra(d.catalog, d.stream, phase="P")
    assert spec.attrs["phase"] == "P"
    s = source.spectra(d.catalog, d.stream)
    # Same stations; P windows end at most at the S pick.
    assert spec.sizes["spectrum"] == s.sizes["spectrum"]
    assert (spec.signal_end.values <= s.pick_time.values).all()


def test_windows():
    ns = 1_000_000_000
    # S with P: the pre-time is at most half the S-P time.
    assert core._windows("S", 10 * ns, 11 * ns, 0, 5.0, 1.0, 6.0) == (
        int(10.5 * ns),
        int(15.5 * ns),
        4 * ns,
        9 * ns,
    )
    # S without P: the noise ends at the origin.
    assert core._windows("S", None, 11 * ns, 2 * ns, 5.0, 1.0, 6.0) == (
        10 * ns,
        15 * ns,
        -3 * ns,
        2 * ns,
    )
    # P without S lasts the window length; P with S ends at the S pick.
    assert core._windows("P", 10 * ns, None, 0, 5.0, 1.0, 6.0)[:2] == (9 * ns, 14 * ns)
    assert core._windows("P", 10 * ns, 12 * ns, 0, 5.0, 1.0, 6.0)[:2] == (
        9 * ns,
        12 * ns,
    )
    # S close after P: the P window still reaches the S pick (SourceSpec's
    # would end at 9.75 s, before P).
    assert core._windows("P", 10 * ns, int(10.5 * ns), 0, 5.0, 1.0, 6.0)[:2] == (
        9 * ns,
        int(10.5 * ns),
    )
    # No pick of the phase: no window.
    assert core._windows("S", 10 * ns, None, 0, 5.0, 1.0, 6.0) is None
    assert core._windows("P", None, 10 * ns, 0, 5.0, 1.0, 6.0) is None


def test_missing_and_short_traces_warn():
    d = dataset()
    st = Stream([tr.copy() for tr in d.stream if tr.stats.station != "S000"])
    cut = st.select(station="S001")
    for tr in cut:
        tr.data = tr.data[:2000]  # ends before the S window
    with (
        pytest.warns(source.MissingWaveformWarning, match="S000"),
        pytest.warns(source.SpectrumSkippedWarning, match="S001"),
    ):
        spec = source.spectra(d.catalog, st)
    assert "S000" not in spec.station.values
    assert "S001" not in spec.station.values


def test_gappy_traces_are_split_and_the_covering_segment_used():
    d = dataset()
    tr = d.stream.select(station="S002", channel="HHN")[0].copy()
    early = tr.slice(tr.stats.starttime, tr.stats.starttime + 10)
    st = Stream([early, *d.stream.select(station="S002")])
    events = T.to_tables(d.catalog).events.event_id.iloc[:1]
    cat = to_obspy(d.catalog)
    cat.events = [e for e in cat.events if str(e.resource_id) in set(events)]
    with pytest.warns(source.MissingWaveformWarning):
        spec = source.spectra(cat, st)
    # One spectrum per channel and the combined one: the early segment is
    # not used.
    assert spec.sizes["spectrum"] == 4
    masked = d.stream.select(station="S002").copy().merge()
    masked += masked.select(channel="HHN")[0].copy()
    with pytest.warns(source.MissingWaveformWarning):
        assert source.spectra(cat, masked.merge(method=1)).sizes["spectrum"] == 4


def test_single_trace_input():
    d = dataset()
    tr = d.stream.select(station="S003", channel="HHE")[0]
    with (
        pytest.warns(source.MissingWaveformWarning),
        pytest.warns(source.SpectrumSkippedWarning, match="status 1"),
    ):
        spec = source.spectra(d.catalog, tr)
    assert set(spec.channel.values) == {"HHE", "HHH"}


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        (dict(phase="Q"), "phase"),
        (dict(window_length=0.0), "window_length"),
        (dict(signal_pre_time=-1.0), "signal_pre_time"),
        (dict(noise_pre_time=np.nan), "noise_pre_time"),
        (dict(freq_min=10.0, freq_max=5.0), "freq"),
        (dict(motion="jerk"), "motion"),
    ],
)
def test_bad_parameters_raise_before_reading(kw, match):
    with pytest.raises(ValueError, match=match):
        source.spectra(None, None, **kw)


def test_unknown_keyword():
    with pytest.raises(TypeError, match="win_length"):
        source.spectra(None, None, win_length=5.0)


def test_events_without_origin_are_skipped():
    d = dataset()
    tables = T.to_tables(d.catalog)
    tables = T.EventTables(**{**tables.as_dict(), "origins": tables.origins.iloc[1:]})
    with pytest.warns(source.EventSkippedWarning):
        spec = source.spectra(tables, d.stream)
    assert len(set(spec.event_id.values)) == 1


def test_stations_without_a_pick_of_the_phase_have_no_spectrum():
    d = dataset()
    tables = T.to_tables(d.catalog)
    picks = tables.picks[tables.picks.phase_hint == "P"]
    tables = T.EventTables(**{**tables.as_dict(), "picks": picks})
    spec = source.spectra(tables, d.stream)
    assert spec.sizes["spectrum"] == 0 and spec.sizes["frequency"] > 0
