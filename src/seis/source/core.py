"""
Earthquake source parameters and magnitudes: displacement spectra, Brune
fits, event averages, peak ground motion and local magnitudes.

Every quantity is in SI base units (m, s, m/s, kg/m³, N·m, J, Pa, Hz;
angles in degrees). The methods follow SourceSpec (Satriano, 2024);
`seis.source` documents each formula and difference.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from functools import partial
from itertools import pairwise, product
from types import MappingProxyType
from typing import Any, cast

import numpy as np
import pandas as pd

from seis._patch import Patch, get_coord
from seis._seis import common
from seis._seis import source as _src
from seis.citations import cite
from seis.citations._bib import OBSPY
from seis.core import _lanes, _warn
from seis.core import tables as T
from seis.core._checks import floats, not_negative, positive
from seis.core._mechanism import tensor_from_planes
from seis.core._params import Defaults, reject_unknown
from seis.core.velocity import _check_density, _checked_1d, velocity_at
from seis.source import _catalog as C
from seis.warnings import (
    ChannelSkippedWarning,
    ClippedWarning,
    EnergyFailedWarning,
    FewStationsWarning,
    FitFailedWarning,
    MagnitudeFailedWarning,
    PoorFitWarning,
    ResponseWarning,
    SpectrumSkippedWarning,
)

# Citations shared by the functions that use the same equations
# (docs/about/source.qmd).
_CITE_SPECTRUM = ("prieto2004", "brune1970", "boatwright1980")
_CITE_MOMENT = ("hanks1979", "iaspei2013")
_CITE_ENERGY_MAGNITUDE = ("choy1995", "choy2012", "digiacomo2010")
_CITE_FIT = (
    "satriano2024sourcespec",
    *_CITE_SPECTRUM,
    "aki2002",
    "boore1984",
    *_CITE_MOMENT,
    "kaneko2014",
    "madariaga1976",
    "eshelby1957",
    "lancieri2012",
    "boatwright2002",
    "boatwright1984",
    "boatwright1986",
    "dibona1988",
    "ide2001",
    "wyss1968",
    *_CITE_ENERGY_MAGNITUDE,
)
_CITE_LOCAL = ("hutton1987", "bakun1984", "iaspei2013")

#: Samples on a record's flat top that make it clipped: the default
#: ``clip_samples`` (`clipped_traces()`).
CLIP_SAMPLES = 10

#: Full scale of a 24-bit digitizer (counts), and how far from it, as a share
#: of it, a record lies that is stuck there (`_at_full_scale()`).
_FULL_SCALE = 2.0**23
_FULL_SCALE_BAND = 0.05
#: A noisy plateau (`clipped_traces()`) reaches within this share of a
#: record's range of its extreme, and stays within twice it, ...
_FLAT_BAND = 0.01
#: ... for at least this many samples, ...
_FLAT_RUN = 5
#: ... with a spread at most this many times its noise (median absolute
#: deviations of the samples and of their second differences over sqrt(6):
#: a constant plus noise, not a curve), ...
_FLAT_NOISE = 1.5
#: ... for at least this share of its half cycle (between the samples at
#: or beyond the median around it), ...
_FLAT_SHARE = 0.25
#: ... and for this share, unless it has steep shoulders: the samples
#: beside it at least this many ``_FLAT_BAND`` below its median level,
#: for a run of at least ``_FLAT_STEEP_RUN`` samples (beside a shorter
#: one, any fast wave is steep).
_FLAT_STRONG = 0.4
_FLAT_STEEP = 2.5
_FLAT_STEEP_RUN = 8

#: Former names of keywords of `spectra()` and `fit_spectra()`.
_REPLACED = {
    "freq_min": "use freqmin",
    "freq_max": "use freqmax",
    "energy_freq_min": "use energy_freqmin",
    "energy_freq_max": "use energy_freqmax",
    "radiation_p": "use p_radiation",
    "radiation_s": "use s_radiation",
}

DEFAULTS = Defaults(
    {
        **{k: v for k, v in _src.DEFAULTS.items() if k != "phase"},
        "clip_samples": CLIP_SAMPLES,
        "min_snr": 2.0,
    }
)
"""
Defaults of the parameters left ``None``, from the Rust binding: the
windows (``window_length``, ``signal_pre_time``, ``noise_pre_time``, s),
the spectra (``taper_halfwidth``, ``smooth_width`` in decades,
``freqmin``, ``freqmax`` in Hz, ``motion``), the fits (``density`` in
kg/m³, ``free_surface``, ``p_radiation``, ``s_radiation``,
``geometric_spreading``, ``spreading_exponent``, ``spreading_cutoff`` in
m, ``weighting``, ``radius_constant``, ``t_star_min``, ``t_star_max`` in
s, ``fc_min``, ``fc_max`` in Hz, the shape ``n`` and ``gamma``,
``mw_variability``, ``max_misfit``, ``energy_freqmin``,
``energy_freqmax`` in Hz), the averages (``n_iqr``) and local
magnitudes (``distance_correction``, ``ml_window_length`` in s,
``min_snr``, the least amplitude over that of the noise), and
``clip_samples``, the samples on a flat top that make a record clipped
(`clipped_traces()`). ``phase`` is the default phase of
`spectra()`.
"""

PHASE = "S"
"""The phase of `spectra()` by default."""

SPECTRUM_STATUS = MappingProxyType(dict(_src.SPECTRUM_STATUS))
"""Status codes of `spectra()` windows (0 is success)."""
STATUS = MappingProxyType(dict(_src.FIT_STATUS))
"""Status codes of `fit_spectra()` (0 is success)."""
ENERGY_STATUS = MappingProxyType(dict(_src.ENERGY_STATUS))
"""
Status codes of the radiated energy of `fit_spectra()` (its
``energy_status`` column; 0 is success).
"""
LOCAL_STATUS = MappingProxyType(dict(_src.LOCAL_STATUS))
"""Status codes of `local_magnitudes()` amplitudes (0 is success)."""
LIMITS = MappingProxyType(dict(_src.LIMITS))
"""Size limits of the inputs."""

#: What to do about samples that are no ground motion.
_REMOVE = "remove the instrument response (remove_response(output=...))"

#: Seconds after which the start of a record no longer rings in its simulated
#: Wood-Anderson record (its natural period is 0.8 s).
_WA_EDGE = 1.0

#: Below this number of stations the sites of an ML's stations don't average out.
_FEW_STATIONS = 3

#: Below this median ``snr`` of its fits, noise lowers the stress drop of an
#: event by 10 % (fc of 3 Hz) to a half (14 Hz) or more (`source_parameters()`).
LOW_SNR = 5.0

_SPECTRA = ("taper_halfwidth", "smooth_width", "freqmin", "freqmax", "motion")
_FIT = (
    "free_surface",
    "p_radiation",
    "s_radiation",
    "geometric_spreading",
    "spreading_exponent",
    "spreading_cutoff",
    "weighting",
    "radius_constant",
    "t_star_min",
    "t_star_max",
    "fc_min",
    "fc_max",
    "n",
    "gamma",
    "mw_variability",
    "max_misfit",
    "energy_freqmin",
    "energy_freqmax",
)
#: Fit results with lower and upper uncertainties.
_BOUNDED = (
    "mw",
    "fc",
    "t_star",
    "m0",
    "radius",
    "stress_drop",
    "quality_factor",
    "apparent_stress",
)
#: Event averages: the column and whether it is averaged in log10.
_AVERAGED = (
    ("mw", False),
    ("m0", True),
    ("fc", True),
    ("t_star", False),
    ("radius", True),
    ("stress_drop", True),
    ("quality_factor", False),
    ("energy", True),
    ("apparent_stress", True),
)


# ------------------------------------------------------------------ helpers


def _n_iqr(value) -> float | None:
    """The outlier limit of the Rust summaries: None (keep all) for inf."""
    k = float(DEFAULTS.value("n_iqr", value))
    if np.isnan(k) or k < 0:
        raise ValueError(f"n_iqr must be non-negative, not {value!r}")
    return None if np.isinf(k) else k


def _broadcast(values) -> tuple[tuple[int, ...], list[np.ndarray]]:
    """The broadcast shape of ``values`` and each value broadcast to it,
    flattened; refused beyond ``LIMITS["max_rows"]`` values before any is
    materialized."""
    shape = np.broadcast_shapes(*(v.shape for v in values))
    size = math.prod(shape)
    if size > LIMITS["max_rows"]:
        raise ValueError(
            f"the inputs broadcast to {size} values, more than {LIMITS['max_rows']}"
        )
    return shape, [
        np.ascontiguousarray(np.broadcast_to(v, shape).ravel()) for v in values
    ]


def _elementwise(function, *arrays):
    """``function`` of float64 arrays of one shape, of that shape (a float
    for scalars)."""
    shape, flat = _broadcast([np.asarray(a, dtype=np.float64) for a in arrays])
    out = np.asarray(function(*flat)).reshape(shape)
    return float(out) if out.ndim == 0 else out


def _clip_samples(value) -> int:
    """``clip_samples`` checked: an integer of at least 0 (0: no check)."""
    value = DEFAULTS.value("clip_samples", value)
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 0:
        raise ValueError(f"clip_samples must be an integer >= 0, not {value!r}")
    return int(value)


def _extremes(records) -> tuple[float, float]:
    """The largest and the smallest finite sample of a channel's records
    (minus and plus infinity without one)."""
    top, bottom = -np.inf, np.inf
    for x in records:
        finite = x[np.isfinite(x)]
        if len(finite):
            top = max(top, float(finite.max()))
            bottom = min(bottom, float(finite.min()))
    return top, bottom


def _full_scale_side(values: np.ndarray, extremes: tuple[float, float]) -> int:
    """
    The side, 1 or -1, on which a record is stuck at the full scale of a
    24-bit digitizer, else 0: its finite samples ``values`` are whole numbers
    (raw counts) with their median within `_FULL_SCALE_BAND` of it, and the
    ``extremes`` of its channel are not beyond (its digitizer would have more
    bits).
    """
    low, high = (_FULL_SCALE * (1.0 + s * _FULL_SCALE_BAND) for s in (-1, 1))
    if not low <= max(extremes[0], -extremes[1]) <= high or not len(values):
        return 0
    median = np.median(values)
    if abs(median) < low or not np.array_equal(values, np.rint(values)):
        return 0
    return 1 if median > 0 else -1


def _at_full_scale(data: np.ndarray, side: int) -> int:
    """The finite samples at full scale on ``side`` (`_full_scale_side()`), 0
    for 0."""
    level = _FULL_SCALE * (1.0 - _FULL_SCALE_BAND)
    return int(((side * data >= level) & np.isfinite(data)).sum()) if side else 0


def _flat_samples(
    data: np.ndarray,
    extremes: tuple[float, float] | None = None,
    *,
    stretch: bool = False,
) -> int:
    """
    The flat-top samples of ``data`` (`clipped_traces()`), non-finite ones
    being gaps: those at its largest or smallest value (within 1e-9 of the
    peak, for records scaled by a gain), or, if more, those in noisy
    plateaus at either (`_plateaus()`); 0 for a constant record or one
    without valid samples.
    With ``extremes``, the largest and smallest values of the whole record
    that ``data`` is a window of, a plateau is found only among the
    samples within 2 % of the record's range of the record's extreme on
    its side: a digitizer saturates only there, and a quiet window's
    broad noisy trough is no clip. In a ``stretch`` of the record the
    samples at its largest or smallest value count only there too, those
    of a constant one as well.
    """
    data = np.asarray(data, dtype=np.float64)
    valid = np.isfinite(data)
    values = data if valid.all() else data[valid]
    if not len(values):
        return 0
    hi, lo = values.max(), values.min()
    floor = (-np.inf, -np.inf)
    if extremes is not None:
        top, bottom = extremes
        near = 2.0 * _FLAT_BAND * (top - bottom)
        floor = (top - near, -(bottom + near))
    if hi == lo and not stretch:  # a dead (constant) record is not clipped
        return 0
    tol = 1e-9 * max(abs(hi), abs(lo))
    sides = (values >= hi - tol, hi >= floor[0]), (values <= lo + tol, -lo >= floor[1])
    exact = max(at.sum() if near or not stretch else 0 for at, near in sides)
    median = float(np.median(values))
    band = _FLAT_BAND * (hi - lo)
    return int(
        max(
            exact,
            _plateaus(data, valid, median, hi - median, band, 1.0, floor[0]),
            _plateaus(data, valid, median, median - lo, band, -1.0, floor[1]),
        )
    )


def _channel_flats(lanes: _lanes.Lanes) -> list[int]:
    """
    The flat-top samples of each lane (`_flat_samples()`), judged at the
    extremes of all the lanes of its channel, since full scale belongs to
    the channel, or those of a lane stuck at full scale
    (`_at_full_scale()`). A flat top that a gap divides counts whole on both
    sides: the samples at full scale that end one lane and begin the next.
    """
    flat = [0] * len(lanes)
    for channel in lanes.by_channel:
        extremes = _extremes(map(lanes.samples, channel))
        if not extremes[0] > extremes[1] and not _full_scale_side(
            np.array(extremes[:1]), extremes
        ):
            continue  # constant below full scale, or without a finite sample
        for k in channel:
            x = lanes.samples(k)
            stuck = _at_full_scale(x, _full_scale_side(x[np.isfinite(x)], extremes))
            flat[k] = max(stuck, _flat_samples(x, extremes, stretch=True))
        tol = 1e-9 * max(map(abs, extremes))
        for a, b in pairwise(sorted(channel, key=lanes.start.item)):
            if lanes.start[b] <= lanes.end[a]:
                continue
            for level in extremes:
                end = _leading(lanes.samples(a)[::-1], level, tol)
                begin = _leading(lanes.samples(b), level, tol)
                if end and begin:
                    flat[a] = max(flat[a], end + begin)
                    flat[b] = max(flat[b], end + begin)
    return flat


def _leading(x: np.ndarray, level: float, tol: float) -> int:
    """How many samples ``x`` begins with that lie at ``level``."""
    at = np.abs(np.asarray(x, dtype=np.float64) - level) <= tol
    return len(at) if at.all() else int(np.argmin(at))


def _plateaus(data, valid, median, top, band, sign, floor=-np.inf) -> int:
    """
    The samples of ``data`` in noisy plateaus at its extreme on one side
    (``sign`` 1: the largest value, ``top`` above the median; -1: the
    smallest): runs of valid samples within two ``band`` of it that reach
    within one, of at least `_FLAT_RUN` samples, whose spread is at most
    `_FLAT_NOISE` times their noise (a constant plus noise; a smooth
    peak's spread is its curve; both robust to the few samples of the
    approach), and that last at least `_FLAT_STRONG` of their half
    cycle, or `_FLAT_SHARE` of it between steep shoulders; a half cycle
    the record's ends cut is unknown, and counts none. None where the
    extreme is within four ``band`` of the median: that side has no
    excursion (a quiet baseline below one-sided peaks, or a record
    saturated most of the time, which only its samples at the extreme
    can show). Only samples at or beyond ``floor`` (times ``sign``) make
    runs.
    """
    if top <= 4.0 * band:
        return 0
    enter = sign * median + top - band
    stay = max(enter - band, floor)
    # (Compared with the sign, not on a negated copy of a long record.)
    above = (data >= stay if sign > 0 else data <= -stay) & valid
    edges = np.flatnonzero(np.diff(above, prepend=False, append=False))
    starts, ends = edges[::2], edges[1::2]
    keep = ends - starts >= _FLAT_RUN
    n, beyond, flat = len(data), None, 0
    for s, e in zip(starts[keep].tolist(), ends[keep].tolist(), strict=True):
        run = sign * data[s:e]
        if run.max() < enter:
            continue
        d2 = np.diff(run, 2)
        noise = np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6.0)
        level = np.median(run)
        if not np.median(np.abs(run - level)) <= _FLAT_NOISE * noise:
            continue
        if beyond is None:  # (a gap inside a half cycle does not end it)
            beyond = valid & (data <= median if sign > 0 else data >= median)
        length = e - s
        # (A half cycle longer than length / _FLAT_SHARE fails anyway, so
        # each search stops there: the work is linear in the record.)
        room = int(length / _FLAT_SHARE) - length
        first, after = _next(beyond, s - 1, -1, room), _next(beyond, e, 1, room)
        half = after - first - 1
        if length < _FLAT_SHARE * half:
            continue
        if first < 0 or after >= n:
            continue  # a half cycle the record's ends cut (a step): unknown
        # (Both neighbours exist, the half cycle being closed; a gap is none.)
        steep = (
            length >= _FLAT_STEEP_RUN
            and valid[s - 1]
            and valid[e]
            and level - max(sign * data[s - 1], sign * data[e]) >= _FLAT_STEEP * band
        )
        if steep or length >= _FLAT_STRONG * half:
            flat += length
    return flat


def _next(stop: np.ndarray, start: int, step: int, room: int) -> int:
    """The first index from ``start`` on (``step`` 1) or back (-1) at
    which ``stop`` is True, among the ``room + 1`` samples from there;
    else the index just past them, or ``len(stop)`` (-1) at the end.
    Searched in growing chunks: a short half cycle costs little."""
    n, i, size = len(stop), start, 64
    last = start + step * room
    while 0 <= i < n and step * (last - i) >= 0:
        k = min(size, step * (last - i) + 1)
        back = stop[max(i - k + 1, 0) : i + 1][::-1]
        chunk = stop[i : i + k] if step > 0 else back
        hit = np.flatnonzero(chunk)
        if len(hit):
            return i + step * int(hit[0])
        i += step * len(chunk)
        size *= 2
    return i


def _warn_clipped(names: list[str], clip_samples: int, what: str) -> None:
    _warn.warn_events(
        ClippedWarning,
        f"flat-topped (at least {clip_samples} samples at or near their "
        f"largest or smallest value: clipped?) left out{what}",
        names,
        noun="record(s)",
        count=len(names),
    )


def clipped_traces(waveforms, *, clip_samples=None) -> pd.DataFrame:
    """
    Find flat-topped (clipped) records.

    A digitizer that saturates holds its full-scale value, so a clipped
    record has a flat top, where an unclipped one has a peak. A record's
    flat-top samples (``flat_samples``) are the largest of four counts:
    its samples at its largest or at its smallest value (within 1e-9 of
    it, the larger of the two), its samples in noisy plateaus near its
    largest value, those near its smallest, and those at full scale of a
    record that is stuck there.

    Full scale belongs to the channel, so each side counts only where it
    comes within 2 % of the range of all the channel's records in
    ``waveforms`` of their extreme: quiet noise of a few counts before a loud
    stretch is not clipped. Where one record ends at that extreme and the
    channel's next begins at it, a gap divided the flat top, and its
    samples on both sides count in both. Records are of one channel by
    their codes; one without codes is judged alone. Give records of
    different full scales (another digitizer or gain, or scaled by
    themselves) in separate calls: those that saturate at a lower level
    are not found beside louder ones.

    A record stuck at full scale for most of its length has no peak to
    compare with. It is found for 24-bit digitizers only: whole numbers
    (raw counts) whose median lies within 5 % of 8,388,608 or -8,388,608
    counts, of a channel without a sample beyond that. All its samples in
    that band count, also those of a constant record.

    A noisy plateau is a run of at least 5 valid samples that comes
    within 1 % of the record's range of the extreme and stays within 2 %
    (NaN ends a run). It is a constant plus
    noise: the median absolute deviation of its samples is at most 1.5
    times that of their second differences over sqrt(6), where a smooth
    peak's spread is its curve. And it lasts at least 40 % of its half
    cycle (the samples between those at or beyond the median around it;
    gaps inside count, the record's ends cut it and leave it unknown), or
    at least 25 % between steep shoulders if it has at least 8 samples:
    the samples beside it are at least 2.5 % of the range below its
    median. A side whose extreme lies within 4 % of the range of the
    median has no plateaus (no excursion).

    The test is a heuristic. It misses plateaus with noise above about
    1 % of their level, or with noise that is not white (filtered noise,
    whose second differences are small); plateaus that a spike or an
    overshoot beyond them sets more than 1 % of the range below the
    record's extreme; mild clips (true amplitude within about 10 % of
    full scale, a limit that depends on the sampling rate and the
    wave's shape) unless their samples sit exactly at full scale; noisy
    plateaus of fewer than 5 samples (clipped signals above about a tenth
    of the sampling rate); and noisy plateaus on the median's side (a
    record saturated most of the time) at another level than 24 bits, or
    after the counts were scaled or their mean was taken off. It can take a
    channel of a digitizer with more bits, whose offset happens to lie
    there, for a stuck one, and a noisy smooth wave
    whose top stays within 2 % of its peak for 40 % of its half cycle (a
    flat-topped wave, such as ``tanh(3 sin(2 pi f t))`` sampled 50 times
    a cycle) for a clipped one; a sine with a third harmonic of a ninth
    of its amplitude, the flattest such sum, is not. Run it on the raw
    records (counts): removing the response (a deconvolution with a
    high-pass) bends the flat tops, so response-removed records hide most
    clipping.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        Records, best the raw counts: a stream, or a `seis.Patch` or
        `seis.Spool` (anything `seis.spool()` reads).
    clip_samples : int, default 10
        Flat-top samples that make a record clipped (`DEFAULTS`); 0 marks
        none.

    Returns
    -------
    pandas.DataFrame
        One row per contiguous stretch of a channel, in the order of
        ``waveforms``: per trace, or per channel of each patch. A trace with
        gaps (masked samples) is split at them, each stretch a record with
        a row of its own. ``network``, ``station``, ``location``, ``channel``,
        ``starttime``, ``patch`` (the place of the row's patch in
        ``seis.spool(waveforms)``, from 0), ``flat_samples`` (flat-top samples, the
        larger count) and ``clipped``.

    Notes
    -----
    The records of a quiet channel (a few counts), or of a slow one
    without noise (whose peak spans samples of one value), can also sit at
    their extreme for many samples, and a record constant but for a few
    spikes sits at its median extreme. `wood_anderson()` leaves the records
    this finds clipped out, and `spectra()` applies the test to each signal
    window, both with a `ClippedWarning`. In a window, the 1 % and 2 %
    bands are of the window's range, the samples at its extreme count
    wherever that lies, and a noisy plateau is found only among the samples
    within 2 % of the channel's whole range (all its records given)
    of the channel's extreme on that side: a quiet window's broad noisy
    trough is no clip. SourceSpec detects clipping from the shape of the
    amplitude distribution instead (About source parameters).

    Examples
    --------
    ```python
    from seis import examples, source

    data = examples.make_source(n_events=1, n_stations=2)
    table = source.clipped_traces(data.waveforms)  # a row for each channel
    print(table["clipped"].sum(), "of", len(table), "clipped")  # 0 of 6 clipped
    ```
    """
    n = _clip_samples(clip_samples)
    lanes = _lanes.lanes(waveforms)
    flat = _channel_flats(lanes)
    return pd.DataFrame(
        {
            **{c: pd.array(v, dtype="str") for c, v in lanes.codes().items()},
            "starttime": pd.to_datetime(lanes.start, unit="ns"),
            "patch": lanes.patch,
            "flat_samples": np.array(flat, dtype=np.int64),
            "clipped": np.array([n > 0 and f >= n for f in flat], dtype=bool),
        }
    )


# -------------------------------------------------------------- conversions


@cite(*_CITE_MOMENT)
def moment_magnitude(m0):
    r"""
    Moment magnitude of seismic moments (IASPEI, 2013).

    Parameters
    ----------
    m0 : float or array_like
        Seismic moments (N·m).

    Returns
    -------
    float or numpy.ndarray
        The moment magnitudes; NaN for moments that are not positive.

    Notes
    -----
    The IASPEI (2013, eq. 7a) standard form of Hanks & Kanamori (1979):

    $$
    M_w = \tfrac{2}{3} \left( \log_{10} M_0 - 9.1 \right),
    $$

    with $M_0$ in N·m. Hanks & Kanamori's eq. 7,
    $M_w = \tfrac{2}{3} \log_{10} M_0 - 10.7$ with $M_0$ in dyn·cm, has 9.05
    in place of 9.1 in N·m, so its $M_w$ is 0.033 higher.

    Examples
    --------
    >>> from seis import source
    >>> round(source.moment_magnitude(1.0e15), 3)
    3.933
    """
    return _elementwise(_src.moment_magnitude, m0)


@cite(*_CITE_MOMENT)
def seismic_moment(mw):
    """
    Seismic moment of moment magnitudes, the inverse of
    `moment_magnitude()`.

    Parameters
    ----------
    mw : float or array_like
        Moment magnitudes.

    Returns
    -------
    float or numpy.ndarray
        The seismic moments (N·m).

    Notes
    -----
    $$
    M_0 = 10^{1.5 M_w + 9.1}
    $$

    in N·m (IASPEI, 2013, eq. 7a).
    """
    return _elementwise(_src.seismic_moment, mw)


@cite(*_CITE_ENERGY_MAGNITUDE)
def energy_magnitude(energy):
    r"""
    Energy magnitude of radiated energies (Choy & Boatwright, 1995).

    Parameters
    ----------
    energy : float or array_like
        Radiated energies (J).

    Returns
    -------
    float or numpy.ndarray
        The energy magnitudes; NaN for energies that are not positive.

    Notes
    -----
    $$
    M_e = \tfrac{2}{3} \left( \log_{10} E_R - 4.4 \right),
    $$

    with $E_R$ in J: Choy & Boatwright's (1995) regression
    $\log_{10} E_R = 4.4 + 1.5 M_s$ with $M_e$ in place of $M_s$
    (Choy & Boatwright, 2012, NMSOP-2 IS 3.6, eqs. 9–11), as the GFZ and the
    NEIC use it (Di Giacomo et al., 2010, eq. 3). The NEIC's earlier
    $\tfrac{2}{3} \log_{10} E_R - 2.9$ (their eq. 2) rounds the constant 2.933
    to 2.9 and so gives an Me 0.033 higher.
    """
    return _elementwise(_src.energy_magnitude, energy)


@cite(*_CITE_SPECTRUM)
def source_spectrum(frequency, mw, fc, t_star, *, n=None, gamma=None):
    r"""
    The source spectrum with whole-path attenuation, in moment-magnitude
    units as the fits use it.

    The default, $n = 2$ and $\gamma = 1$, is Brune's; $n = 2$ and
    $\gamma = 2$ is Boatwright's, with a sharper corner. Without attenuation
    (`t_star=0`) the moment falls as $f^{-n}$ above the corner and is
    $M_0 / 2^{1/\gamma}$ at it.

    Parameters
    ----------
    frequency : float or array_like
        Frequencies (Hz).
    mw : float or array_like
        Moment magnitude of the plateau.
    fc : float or array_like
        Corner frequency (Hz).
    t_star : float or array_like
        Attenuation time t* (s).
    n : float, optional
        High-frequency fall-off (default 2).
    gamma : float, optional
        Corner sharpness γ (default 1).

    Returns
    -------
    float or numpy.ndarray
        The spectrum in magnitude units, of the broadcast shape.

    Notes
    -----
    The moment spectrum

    $$
    M_0(f) = \frac{M_0}{\left[ 1 + (f/f_c)^{\gamma n} \right]^{1/\gamma}}
    \, e^{-\pi f t^*}
    $$

    (the source term is eq. 5 of Prieto et al., 2004; $\gamma = 1$ is
    Brune, 1970, and $\gamma = 2$ Boatwright, 1980), returned as its
    `moment_magnitude()`:

    $$
    M_w(f) = M_w - \frac{2}{3\gamma} \log_{10}\!\left[ 1 + (f/f_c)^{\gamma n} \right]
    - \frac{2}{3} \, \pi f t^* \log_{10} e,
    $$

    with $f$ and $f_c$ in Hz and $t^*$ in s.

    Examples
    --------
    >>> from seis import source
    >>> brune = source.source_spectrum(5.0, 3.0, 5.0, 0.0)
    >>> boatwright = source.source_spectrum(5.0, 3.0, 5.0, 0.0, gamma=2.0)
    >>> round(3.0 - brune, 4), round(3.0 - boatwright, 4)  # (2/3) log10(2) / γ
    (0.2007, 0.1003)
    """
    params = DEFAULTS.collect(locals(), ["n", "gamma"])
    _src.check_fit_params(**params)
    return _elementwise(
        lambda *a: _src.source_magnitude(*a, **params), frequency, mw, fc, t_star
    )


@cite("aki2002")
def radiation_pattern(strike, dip, rake, takeoff, azimuth) -> pd.DataFrame:
    """
    Absolute far-field radiation pattern coefficients of a double couple
    (Aki & Richards, 2002, eqs. 4.84-4.86, as in Lay & Wallace, 1995).

    Parameters
    ----------
    strike, dip, rake : float or array_like
        Nodal plane (degrees).
    takeoff : float or array_like
        Take-off angle from downward vertical (degrees).
    azimuth : float or array_like
        Source-to-station azimuth (degrees).

    Returns
    -------
    pandas.DataFrame
        Columns ``p``, ``sv``, ``sh`` and ``s`` (the root of the summed
        squares of SV and SH), one row per broadcast element.
    """
    _, flat = _broadcast(
        [
            np.atleast_1d(np.asarray(a, dtype=np.float64))
            for a in (strike, dip, rake, takeoff, azimuth)
        ]
    )
    return pd.DataFrame(_src.radiation_pattern(*flat))


@cite("kagan1991")
def kagan_angle(strike_1, dip_1, rake_1, strike_2, dip_2, rake_2):
    """
    Kagan angles between double-couple focal mechanisms: the smallest
    rotation that takes one to the other (Kagan, 1991).

    Parameters
    ----------
    strike_1, dip_1, rake_1 : float or array_like
        Either nodal plane of the first mechanisms (degrees).
    strike_2, dip_2, rake_2 : float or array_like
        Either nodal plane of the second mechanisms (degrees), broadcast
        against the first.

    Returns
    -------
    float or numpy.ndarray
        The angles (degrees, 0 to 120), of the broadcast shape (a float for
        scalars); NaN where an input is not finite.

    Notes
    -----
    The angle is the smallest of the rotations between the frames (fault
    normal, slip, null axis) of the two mechanisms over the four equivalent
    frames of the second (HASH's MECH_ROT, which HASH uses to compare
    mechanisms; Kagan, 1991, Geophys. J. Int. 106, 709-716). It does not
    depend on the nodal plane given. Pairs run in parallel in Rust.

    Examples
    --------
    ```python
    from seis import source

    source.kagan_angle(30.0, 60.0, 90.0, 210.0, 30.0, 90.0)  # its other plane: 0
    source.kagan_angle(0.0, 45.0, 90.0, 0.0, 45.0, -90.0)  # thrust and normal: 90.0
    ```
    """
    return _elementwise(
        common.kagan_angle, strike_1, dip_1, rake_1, strike_2, dip_2, rake_2
    )


@cite("silver1982", "vavrycuk2001", "aki2002", *_CITE_MOMENT)
def decompose_moment_tensor(moment_tensor) -> pd.DataFrame:
    r"""
    Decompose moment tensors into their isotropic, CLVD and double-couple
    parts, scalar moment, moment magnitude, nodal planes and principal axes.

    Parameters
    ----------
    moment_tensor : array_like
        Shape (6,) or (..., 6): the elements ``(m_rr, m_tt, m_pp, m_rt,
        m_rp, m_tp)`` in N·m, QuakeML's order with r up, t south, p east
        ([Conventions](../about/conventions.qmd)).

    Returns
    -------
    pandas.DataFrame
        One row per tensor (the leading dimensions flattened in C order):
        ``scalar_moment`` (N·m), ``moment_magnitude``, the fractions
        ``iso``, ``clvd`` and ``double_couple``, the nodal planes
        ``strike_1``, ``dip_1``, ``rake_1``, ``strike_2``, ``dip_2``,
        ``rake_2`` and the principal axes ``t_azimuth``, ``t_plunge``,
        ``t_length``, ``p_*``, ``n_*`` (degrees, the plunge below the
        horizontal; length N·m), the columns of the focal-mechanism table
        (`seis.core.tables.EventTables`). A row is NaN where the tensor is
        zero or not finite.

    Raises
    ------
    ValueError
        If the last dimension is not 6.

    Notes
    -----
    The scalar moment is Silver & Jordan's (1982),
    $M_0 = \sqrt{\sum_{ij} M_{ij}^2 / 2}$, and the moment magnitude
    `moment_magnitude()` of it. With the eigenvalues
    $m_1 \ge m_2 \ge m_3$, the isotropic part
    $M_\mathrm{iso} = (m_1 + m_2 + m_3)/3$ and the deviatoric ones
    $m_i^* = m_i - M_\mathrm{iso}$, the fractions are Vavryčuk's (2001):

    $$
    c_\mathrm{iso} = \frac{M_\mathrm{iso}}{|M_\mathrm{iso}| + |m^*|_\mathrm{max}},
    \quad
    c_\mathrm{clvd} = 2\varepsilon\,(1 - |c_\mathrm{iso}|),
    \quad
    c_\mathrm{dc} = 1 - |c_\mathrm{iso}| - |c_\mathrm{clvd}|,
    $$

    with $\varepsilon = -m^*_\mathrm{min} / |m^*|_\mathrm{max}$, the
    deviatoric eigenvalue smallest in magnitude over the largest in
    magnitude. The signed ``iso`` and ``clvd`` say an explosion (positive)
    from an implosion and which way the CLVD points; their absolute
    values and ``double_couple`` sum to 1. The nodal planes and axes are
    those of the best double couple, from the eigenvectors of the T (the
    largest eigenvalue), P (the smallest) and N axes (Aki & Richards, 2002):
    plane 1 has the normal $(t + p)/\sqrt{2}$ and the slip
    $(t - p)/\sqrt{2}$, where both axes point down, so it does not dip more
    than plane 2. Tensors run in parallel in Rust.

    Examples
    --------
    ```python
    from seis import source

    # A left-lateral strike-slip of 1e15 N·m on a vertical fault striking north.
    parts = source.decompose_moment_tensor([0.0, 0.0, 0.0, 0.0, 0.0, -1e15])
    print(parts[["scalar_moment", "double_couple", "strike_1", "dip_1", "rake_1"]])
    ```
    """
    m = np.asarray(moment_tensor, dtype=np.float64)
    if m.ndim == 0 or m.shape[-1] != 6:
        raise ValueError(
            "moment_tensor must have a last dimension of 6 (m_rr, m_tt, m_pp, "
            f"m_rt, m_rp, m_tp), not shape {m.shape}"
        )
    rows = np.ascontiguousarray(m.reshape(-1, 6))
    return pd.DataFrame(_src.decompose_moment_tensors(rows))


@cite(*_CITE_LOCAL)
def local_magnitude(amplitude, distance, *, distance_correction=None):
    r"""
    Local magnitude of peak Wood-Anderson amplitudes.

    The amplitudes are those of `wood_anderson()`, at its static
    magnification of 2080 (Uhrhammer & Collins, 1990).

    Parameters
    ----------
    amplitude : float or array_like
        Peak (zero-to-peak) Wood-Anderson displacement (m).
    distance : float or array_like
        Hypocentral distance (m).
    distance_correction : str, optional
        The $-\log_{10} A_0$ curve: ``"hutton_boore_1987"`` (default;
        $a = 1.110$, $b = 0.00189$ /km, $c = 3.0$; Hutton & Boore, 1987,
        southern California), ``"bakun_joyner_1984"`` ($a = 1.0$,
        $b = 0.00301$ /km, $c = 3.0$; central California, as ObsPy's
        ``estimate_magnitude``) or ``"iaspei_2013"`` (the IASPEI standard;
        within 0.001 of ``"hutton_boore_1987"``). See Notes.

    Returns
    -------
    float or numpy.ndarray
        The local magnitudes; NaN where the amplitude or distance is not
        positive.

    Notes
    -----
    The formulas keep their published units: $A$ the zero-to-peak
    Wood-Anderson amplitude in mm and $r$ the hypocentral distance in km
    (``amplitude`` and ``distance`` are given in m and converted). Hutton &
    Boore (1987, eqs. 1 and 3, without station corrections) and Bakun &
    Joyner (1984):

    $$
    M_L = \log_{10} A + a \log_{10}\!\left( \frac{r}{100} \right) + b \, (r - 100) + c.
    $$

    IASPEI (2013, eq. 1), with $A_{\mathrm{nm}}$ the amplitude in nm at a
    static magnification of 1 (the amplitude divided by 2080):

    $$
    M_L = \log_{10} A_{\mathrm{nm}} + 1.11 \log_{10} r + 0.00189 \, r - 2.09.
    $$

    Its constant is Hutton & Boore's at a magnification of 2080 (−2.091).
    """
    params = DEFAULTS.collect(locals(), ["distance_correction"])
    _src.check_local_params(**params)
    return _elementwise(
        lambda a, d: _src.local_magnitude(a, d, **params), amplitude, distance
    )


# ------------------------------------------------------------------ spectra


def _windows(phase: str, p, s, origin, window_length, pre, noise_pre):
    """
    Signal and noise windows (ns) of a station from its P and S pick times
    and the origin time (``int`` ns, None where missing): SourceSpec's
    ``_define_signal_and_noise_windows``. None without the phase's pick.
    """
    win = round(window_length * C.NS)
    pre_ns = round(pre * C.NS)
    if phase == "S":
        if s is None:
            return None
        s_pre = pre_ns if p is None else min(pre_ns, (s - p) // 2)
        start = s - s_pre
        end = start + win
    else:
        if p is None:
            return None
        start = p - pre_ns
        # Up to the S pick (SourceSpec's `s - pre + s_pre` ends before P
        # when S follows P by less than twice the pre-pick time).
        end = start + win if s is None else min(start + win, max(s, p + 1))
    # The noise ends at most where the P window starts (at the origin
    # without a P pick).
    if p is None:
        noise_end = origin
    else:
        noise_end = min(p - round(noise_pre * C.NS) + (end - start), p - pre_ns)
    return start, end, noise_end - (end - start), noise_end


def _measured(lanes: _lanes.Lanes, k: int, first: int, n: int) -> bool:
    """Whether the kernels measure ``n`` samples of a lane from ``first`` on: not
    with a missing one, or with more than a quarter beyond the ends."""
    begin, stop = max(first, 0), min(first + n, int(lanes.npts[k]))
    inside = stop - begin
    return 0 < inside == lanes.finite(k, begin, stop) and (n - inside) * 4 <= n


def _spectra_record(lanes: _lanes.Lanes, pick: int, w: tuple, k: int) -> tuple:
    """What puts the records of one channel in order for `spectra()`: first those
    of which both windows ``w`` (`_windows()`) are measured, then those with the
    most of them, then those at a rate that each component of the instrument has
    among its first: only at one rate are they combined."""

    def windows(k: int) -> tuple:
        s, e, a, b = (lanes.since(t, k) for t in w)
        # (the samples as in spectrum.rs: the noise as many as the signal, to its end)
        signal, n, noise, m = (
            math.floor(t * lanes.rate[k] + 0.5) for t in (s, e - s, a, b - a)
        )
        both = [_measured(lanes, k, i, n + 1) for i in (signal, noise + m - n)]
        return not all(both), -lanes.held(k, (min(w), max(w)))

    net, sta, loc, channel = map(str, lanes.codes(k).values())
    shared = True
    for component in lanes.by_instrument[net, sta, loc, channel[:-1]].values():
        keys = {i: windows(i) for i in component if lanes.holds(i, pick)}
        first = min(keys.values(), default=None)
        rates = [lanes.rate[i] for i, key in keys.items() if key == first]
        shared &= not rates or lanes.rate[k] in rates
    return *windows(k), not shared


def _spectra_rows(tables, lanes, phase, window_length, pre, noise_pre):
    """The rows of `spectra()`: one per channel of each picked station."""
    refs = C.origins(tables)
    picks = C.station_picks(tables, refs)
    picked = picks.loc[picks[f"{phase.lower()}_time"].notna(), "event_id"]
    a, other = ("an", "P") if phase == "S" else ("a", "S")
    _warn.skip_events(
        f"without {a} {phase} pick (phase={other!r} takes {other} picks)",
        refs.index[~refs.index.isin(picked)],
    )
    origin_ns = refs["time"].to_numpy().astype("datetime64[ns]").view(np.int64)
    origin_of = dict(zip(refs.index, origin_ns, strict=True))
    rows, missing = [], []
    groups: dict[tuple, int] = {}

    def ns(value):
        return None if pd.isna(value) else int(pd.Timestamp(value).value)

    for pk in cast(Iterable[Any], picks.itertuples(index=False)):
        p, s = ns(pk.p_time), ns(pk.s_time)
        w = _windows(phase, p, s, origin_of[pk.event_id], window_length, pre, noise_pre)
        if w is None:
            continue
        positions = lanes.by_station.get((pk.network, pk.station))
        if not positions:
            missing.append(f"{pk.network}.{pk.station}")
            continue
        pick = s if phase == "S" else p
        key = partial(_spectra_record, lanes, pick, w)
        found, without = lanes.covering(positions, pick, (min(w), max(w)), key)
        missing += [f"{code} ({pk.event_id})" for code in without]
        for i in found:
            codes = lanes.codes(i)
            *site, channel = codes.values()
            instrument = (pk.event_id, *site, channel[:-1])
            rows.append(
                dict(
                    event_id=pk.event_id,
                    **codes,
                    lane=i,
                    group=groups.setdefault(instrument, len(groups)),
                    pick_time=pick,
                    times=w,
                    relative=[lanes.since(t, i) for t in w],
                )
            )
    C.warn_missing_waveforms(missing)
    return rows


@cite("satriano2024sourcespec")
def spectra_arrays(
    traces,
    sampling_rate,
    trace,
    signal_start,
    signal_end,
    noise_start,
    noise_end,
    group,
    *,
    taper_halfwidth=None,
    smooth_width=None,
    freqmin=None,
    freqmax=None,
    motion=None,
) -> dict[str, np.ndarray]:
    """
    Displacement spectra of windows of traces, as arrays.

    The method of `spectra()` on raw windows: each row is a window of one
    trace, its noise window as long as the signal window and ending at
    ``noise_end``; the rows of one ``group`` (one instrument) are combined
    into one more spectrum, the root of their summed squares.

    Parameters
    ----------
    traces : sequence of numpy.ndarray
        1-D float64 traces of ground motion (``motion``), in m, m/s or
        m/s²; read without a copy.
    sampling_rate : array_like
        Sampling rate of each trace (Hz).
    trace : numpy.ndarray
        int64 index of each row's trace.
    signal_start, signal_end, noise_start, noise_end : numpy.ndarray
        float64 window bounds of each row (s from the trace's first
        sample).
    group : numpy.ndarray
        int64 group (instrument) of each row, -1 for none.
    taper_halfwidth : float, optional
        Fraction of each window tapered at each end (default 0.05).
    smooth_width : float, optional
        Width of the smoothing window (decades of frequency, default 0.2);
        the grid step is a fifth of it.
    freqmin, freqmax : float, optional
        Frequency band of the spectra (Hz, default 0.5 and 30).
    motion : str, optional
        ``"displacement"``, ``"velocity"`` (default) or ``"acceleration"``.

    Returns
    -------
    dict of numpy.ndarray
        ``frequency`` (Hz); ``signal``, ``noise`` (m·s) and ``weight``,
        2-D (spectra by frequencies; the rows, then one per group); and
        per spectrum ``snr``, ``row`` (-1 for combined spectra),
        ``group``, ``status`` (`SPECTRUM_STATUS`) and ``n_samples``.
    """
    params = DEFAULTS.collect(locals(), _SPECTRA)
    traces = [np.asarray(t, dtype=np.float64) for t in traces]
    return _src.spectra(
        traces,
        np.asarray(sampling_rate, dtype=np.float64),
        np.asarray(trace, dtype=np.int64),
        np.asarray(signal_start, dtype=np.float64),
        np.asarray(signal_end, dtype=np.float64),
        np.asarray(noise_start, dtype=np.float64),
        np.asarray(noise_end, dtype=np.float64),
        np.asarray(group, dtype=np.int64),
        **params,
    )


@cite("satriano2024sourcespec")
def spectra(
    catalog,
    waveforms,
    *,
    phase=None,
    window_length=None,
    signal_pre_time=None,
    noise_pre_time=None,
    taper_halfwidth=None,
    smooth_width=None,
    freqmin=None,
    freqmax=None,
    motion=None,
    clip_samples=None,
    **kwargs,
) -> Patch:
    """
    Signal and noise displacement spectra of the picked phase at every
    station, as SourceSpec computes them.

    For each event's reference origin and each station with a pick of
    ``phase`` (its first listed), the window of every channel of the station
    starts ``signal_pre_time`` before the pick (for S at most half the
    S-P time) and lasts ``window_length`` (a P window ends at the S
    pick). The noise window, as long, ends ``noise_pre_time`` before the
    P pick plus its length, and at most where a P window would start (at
    the origin time without a P pick). Each window is tapered, its
    amplitude spectrum ``|DFT| Δt`` integrated to displacement, cut to
    ``[freqmin, freqmax]``, smoothed in log frequency and sampled on a
    common log-spaced grid; the channels of an instrument (location and
    the first two letters of the channel code) are combined into one
    more spectrum (the root of the summed squares, channel ``<band><instrument>H``),
    the one `fit_spectra()` fits. Select the components to combine with
    `seis.Spool.select()` first (SourceSpec's default combines all three).
    An event without a pick of ``phase`` is left out with an
    `EventSkippedWarning`, a channel of which no record holds the pick with a
    `MissingWaveformWarning`, and an instrument with a flat-topped (clipped)
    signal window with a `ClippedWarning` (`clipped_traces()`; check the raw records
    too, as removing the response hides most clipping).

    Parameters
    ----------
    catalog : obspy.core.event.Catalog, pydantic catalog or EventTables
        Events with picks.
    waveforms : obspy.Stream, Patch or Spool
        Ground motion in SI units (``motion``), the instrument response
        removed (e.g. ``spool.remove_response(inventory, output="VEL")``; a
        ``pre_filt`` whose second and third corner lie inside ``freqmin`` to
        ``freqmax`` gives a `ResponseWarning`): a
        `seis.Patch` or `seis.Spool`, or anything `seis.spool()` reads, such
        as a stream.
    phase : str, optional
        ``"S"`` (default) or ``"P"``.
    window_length : float, optional
        Signal window length (s, default 5).
    signal_pre_time : float, optional
        Window start before the pick (s, default 1).
    noise_pre_time : float, optional
        Noise window start before the P pick (s, default 6).
    taper_halfwidth : float, optional
        Fraction of each window tapered at each end (default 0.05).
    smooth_width : float, optional
        Smoothing window (decades, default 0.2); the grid step is a fifth.
    freqmin, freqmax : float, optional
        Frequency band (Hz, default 0.5 and 30).
    motion : str, optional
        The waveforms' ground motion: ``"displacement"`` (m),
        ``"velocity"`` (m/s, default) or ``"acceleration"`` (m/s²).
    clip_samples : int, optional
        Flat-top samples of a signal window (`clipped_traces()`; a noisy
        plateau only near the extremes of the channel's whole record) that
        make it clipped (default 10; 0: no check).
    **kwargs
        Unknown keywords raise ``TypeError``.

    Returns
    -------
    Patch
        The signal's displacement amplitude (m·s) with the dimensions
        ``spectrum`` (its number) and ``frequency`` (Hz), NaN outside a
        spectrum's band. The coordinates ``noise`` (m·s) and ``weight``
        (SourceSpec's noise weighting, 0 to 1) lie along both dimensions:
        ``spec.get_array("noise")`` is an array like ``spec.data``. Along
        ``spectrum`` are ``event_id``, ``network``, ``station``,
        ``location``, ``channel``, ``combined``, ``snr`` (mean spectral
        signal-to-noise ratio), ``n_samples``, ``pick_time`` and the window
        bounds ``signal_start``, ``signal_end``, ``noise_start``,
        ``noise_end`` (``datetime64[ns]``, UTC). The attr ``phase`` is the
        phase. ``spec.select(station="S01")`` takes the spectra of a station,
        ``spec.select(combined=spec.get_array("combined"))`` the combined
        ones. Windows without a spectrum are left out with a
        `SpectrumSkippedWarning`.

    Examples
    --------
    >>> from seis import source
    >>> from seis import examples
    >>> data = examples.make_source(n_events=1, n_stations=4)
    >>> spec = source.spectra(data.catalog, data.waveforms)
    >>> int(spec.get_array("combined").sum())
    4
    """
    reject_unknown("spectra", kwargs, _REPLACED)
    params = DEFAULTS.collect(locals(), _SPECTRA)
    _src.check_spectra_params(**params)
    phase = PHASE if phase is None else phase
    if phase not in ("P", "S"):
        raise ValueError(f"phase must be 'P' or 'S', not {phase!r}")
    window_length = positive(
        "window_length", DEFAULTS.value("window_length", window_length)
    )
    pre = not_negative(
        "signal_pre_time", DEFAULTS.value("signal_pre_time", signal_pre_time)
    )
    noise_pre = not_negative(
        "noise_pre_time", DEFAULTS.value("noise_pre_time", noise_pre_time)
    )
    clip = _clip_samples(clip_samples)
    T.check_input(catalog)
    tables = T.to_tables(catalog)
    lanes = _lanes.lanes(waveforms)
    rows = _spectra_rows(tables, lanes, phase, window_length, pre, noise_pre)
    used = [r["lane"] for r in rows]
    lanes.check_codes(used)
    _check_motion(lanes, used, motion)
    band = DEFAULTS.value("freqmin", freqmin), DEFAULTS.value("freqmax", freqmax)
    _check_band(lanes, used, *band)
    if clip:
        rows = _unclipped(rows, lanes, clip)
    rel = np.array([r["relative"] for r in rows], dtype=np.float64).reshape(-1, 4)
    lanes, lane = lanes.used([r["lane"] for r in rows])
    out = _src.spectra(
        lanes.data,
        lanes.rate,
        lane,
        np.ascontiguousarray(rel[:, 0]),
        np.ascontiguousarray(rel[:, 1]),
        np.ascontiguousarray(rel[:, 2]),
        np.ascontiguousarray(rel[:, 3]),
        np.array([r["group"] for r in rows], dtype=np.int64),
        **params,
    )
    return _spectra_patch(rows, out, phase)


def _check_motion(lanes: _lanes.Lanes, used, motion: str | None) -> None:
    """Refuse lanes in other units than those of ``motion``."""
    motion = DEFAULTS.value("motion", motion)
    advice = f'give the motion of the samples (now motion="{motion}"), {_REMOVE}'
    lanes.check_units(used, (_lanes.MOTION[motion],), advice)


def _check_band(lanes: _lanes.Lanes, used, freqmin: float, freqmax: float) -> None:
    """The `ResponseWarning` about the lanes whose ``pre_filt``
    (`seis.Patch.remove_response()`) passes less than the band."""
    outside = []
    for k in used:
        top = min(freqmax, lanes.rate[k] / 2)
        corners = lanes.stated(k, "pre_filt")
        if corners and not (corners[1] <= freqmin and top <= corners[2]):
            outside.append(f"{lanes.ids[k]} ({corners[1]:g} to {corners[2]:g} Hz)")
    _warn.warn_events(
        ResponseWarning,
        f"with the response removed in less than the band of the spectra "
        f"({freqmin:g} to {freqmax:g} Hz), so that a fit takes pre_filt for the "
        "source: give freqmin and freqmax within its second and third corner, or "
        "wider corners",
        outside,
        noun="channel(s)",
    )


def _unclipped(rows: list[dict], lanes: _lanes.Lanes, clip: int) -> list[dict]:
    """
    The rows of `spectra()` without the instruments (groups) of which a
    channel's signal window is flat-topped, its noisy plateaus found only
    near the extremes of all the lanes of the channel (`_flat_samples()`),
    or at full scale in a lane that is stuck there (`_at_full_scale()`), with
    one `ClippedWarning`; the groups renumbered.
    """
    used, extremes, sides = {r["lane"] for r in rows}, {}, {}
    channels = [c for c in lanes.by_channel if not used.isdisjoint(c)]
    lanes.check_codes([k for channel in channels for k in channel])
    for channel in channels:
        both = _extremes(map(lanes.samples, channel))
        extremes |= dict.fromkeys(channel, both)
        for k in used.intersection(channel):
            x = lanes.samples(k)
            sides[k] = _full_scale_side(x[np.isfinite(x)], both)
    clipped, names = set(), []
    for r in rows:
        d, rate = lanes.samples(r["lane"]), lanes.rate[r["lane"]]
        # the window's samples as the Rust spectra plan it (spectrum.rs,
        # plan: start and length rounded half away from zero)
        s, e = r["relative"][:2]
        if not (np.isfinite(s) and np.isfinite(e) and e >= s):
            continue  # no window (the spectrum's status says why)
        start = int(np.copysign(np.floor(abs(s * rate) + 0.5), s * rate))
        n = int(np.floor((e - s) * rate + 0.5)) + 1
        window = d[max(start, 0) : max(start + n, 0)]
        stuck = _at_full_scale(window, sides[r["lane"]])
        if max(stuck, _flat_samples(window, extremes=extremes[r["lane"]])) >= clip:
            clipped.add(r["group"])
            names.append(
                f"{r['event_id']}:{r['network']}.{r['station']}."
                f"{r['location']}.{r['channel']}"
            )
    _warn_clipped(names, clip, " with their instrument's other channels")
    kept = [r for r in rows if r["group"] not in clipped]
    groups = {g: k for k, g in enumerate(dict.fromkeys(r["group"] for r in kept))}
    return [dict(r, group=groups[r["group"]]) for r in kept]


def _spectra_patch(rows, out, phase) -> Patch:
    """The patch of `spectra()` from its rows and the binding's output."""
    first = {}
    for k, r in enumerate(rows):
        first.setdefault(r["group"], k)
    meta: list[dict[str, Any]] = []
    for row, group in zip(out["row"], out["group"], strict=True):
        if row >= 0:
            meta.append(dict(rows[row], combined=False))
        else:
            r = rows[first[group]]
            meta.append(dict(r, channel=r["channel"][:-1] + "H", combined=True))
    status = out["status"]
    ok = status == 0
    _warn.warn_events(
        SpectrumSkippedWarning,
        "have no spectrum (see seis.source.SPECTRUM_STATUS)",
        [
            f"{m['event_id']}:{m['network']}.{m['station']}.{m['location']}."
            f"{m['channel']} (status {s})"
            for m, s in zip(meta, status, strict=True)
            if s != 0
        ],
        noun="window(s)",
    )
    meta = [m for m, keep in zip(meta, ok, strict=True) if keep]

    def times(values) -> np.ndarray:
        return np.array(list(values), dtype=np.int64).view("datetime64[ns]")

    ends = ("signal_start", "signal_end", "noise_start", "noise_end")
    per_spectrum = {
        "spectrum": np.arange(len(meta)),
        **{k: np.array([m[k] for m in meta], dtype=str) for k in _SPECTRUM_CODES},
        "combined": np.array([m["combined"] for m in meta], dtype=bool),
        "snr": out["snr"][ok],
        "n_samples": out["n_samples"][ok],
        "pick_time": times(m["pick_time"] for m in meta),
        **{end: times(m["times"][k] for m in meta) for k, end in enumerate(ends)},
    }
    return Patch(
        out["signal"][ok],
        {
            "frequency": get_coord(out["frequency"], units="Hz"),
            "noise": (_SPECTRA_DIMS, get_coord(out["noise"][ok], units="m s")),
            "weight": (_SPECTRA_DIMS, out["weight"][ok]),
            **{k: ("spectrum", values) for k, values in per_spectrum.items()},
        },
        _SPECTRA_DIMS,
        {"phase": phase, "data_units": "m s"},
    )


# --------------------------------------------------------------------- fits

#: The dimensions of the patch of `spectra()`, and the codes that name a
#: spectrum.
_SPECTRA_DIMS = ("spectrum", "frequency")
_SPECTRUM_CODES = ("event_id", "network", "station", "location", "channel")


def _fit_rows(spectra: Patch) -> pd.DataFrame:
    """
    The combined spectra of the patch of `spectra()`, as a table, after
    checking the dimensions and coordinates the fit reads.
    """
    if not isinstance(spectra, Patch):
        raise TypeError(
            "spectra must be the patch that seis.source.spectra() gives, not "
            f"{type(spectra).__name__}"
        )
    if set(spectra.dims) != set(_SPECTRA_DIMS):
        raise ValueError(
            "spectra must have the dimensions spectrum and frequency, as "
            f"seis.source.spectra() gives them, not {list(spectra.dims)}"
        )
    labels = (*_SPECTRUM_CODES, "snr", "pick_time")
    for name in ("noise", "weight", "combined", *labels):
        dims = _SPECTRA_DIMS if name in ("noise", "weight") else _SPECTRA_DIMS[:1]
        if set(spectra.coords.dim_map.get(name, ())) != set(dims):
            raise ValueError(
                f"spectra must have the coordinate {name!r} along "
                f"{' and '.join(dims)}, as seis.source.spectra() gives it"
            )
    if spectra.attrs.get("phase") not in ("P", "S"):
        raise ValueError("spectra must have attrs['phase'], 'P' or 'S'")
    codes = {
        k: pd.Series(spectra.get_array(k).to_pylist(), dtype="str")
        for k in _SPECTRUM_CODES
    }
    table = pd.DataFrame({k: codes.get(k, spectra.get_array(k)) for k in labels})
    table["position"] = np.arange(len(table))
    # (a patch without spectra does not keep the types of its labels)
    table["pick_time"] = table["pick_time"].astype("datetime64[ns]")
    combined = spectra.get_array("combined").astype(bool)
    return table[combined].reset_index(drop=True)


@cite(*_CITE_FIT)
def fit_spectra_arrays(
    frequency,
    signal,
    noise,
    weight,
    distance,
    travel_time,
    source_density,
    source_velocity,
    source_shear_velocity,
    station_density,
    station_velocity,
    radiation,
    *,
    phase=None,
    free_surface=None,
    p_radiation=None,
    s_radiation=None,
    geometric_spreading=None,
    spreading_exponent=None,
    spreading_cutoff=None,
    weighting=None,
    radius_constant=None,
    t_star_min=None,
    t_star_max=None,
    fc_min=None,
    fc_max=None,
    n=None,
    gamma=None,
    mw_variability=None,
    max_misfit=None,
    energy_freqmin=None,
    energy_freqmax=None,
    **kwargs,
) -> dict[str, np.ndarray]:
    """
    Source-model fits of displacement spectra and their source
    parameters, as arrays (the method of `fit_spectra()`).

    Parameters
    ----------
    frequency : numpy.ndarray
        Frequencies (Hz, float64).
    signal, noise, weight : numpy.ndarray
        2-D float64 (spectra by frequencies): displacement spectra (m·s)
        and fit weights (NaN or 0 for frequencies left out).
    distance : numpy.ndarray
        Hypocentral distance of each spectrum (m).
    travel_time : numpy.ndarray
        Travel time (s), for the quality factor.
    source_density, station_density : numpy.ndarray
        Density at the source and the station (kg/m³).
    source_velocity, station_velocity : numpy.ndarray
        Velocity of the phase at the source and the station (m/s).
    source_shear_velocity : numpy.ndarray
        S velocity at the source (m/s), for the source radius.
    radiation : numpy.ndarray
        Radiation pattern coefficient of each spectrum.
    phase : str, optional
        ``"S"`` (default) or ``"P"``.
    free_surface, p_radiation, s_radiation, geometric_spreading : optional
        As for `fit_spectra()`.
    spreading_exponent, spreading_cutoff, weighting, radius_constant : optional
        As for `fit_spectra()`.
    t_star_min, t_star_max, fc_min, fc_max, n, gamma : optional
        As for `fit_spectra()`.
    mw_variability, max_misfit, energy_freqmin, energy_freqmax : optional
        As for `fit_spectra()`.
    **kwargs
        Unknown keywords raise ``TypeError``.

    Returns
    -------
    dict of numpy.ndarray
        The columns of `fit_spectra()` from ``status`` on.
    """
    reject_unknown("fit_spectra_arrays", kwargs, _REPLACED)
    params = DEFAULTS.collect(locals(), _FIT)
    if phase is not None:
        params["phase"] = phase
    f64 = [
        np.asarray(a, dtype=np.float64)
        for a in (
            frequency,
            signal,
            noise,
            weight,
            distance,
            travel_time,
            source_density,
            source_velocity,
            source_shear_velocity,
            station_density,
            station_velocity,
            radiation,
        )
    ]
    # (a row without a density, or with one that is none, fails alone)
    for name, rho in (("source_density", f64[6]), ("station_density", f64[9])):
        _check_density(rho[(rho > 0) & (rho < np.inf)], name)
    return _src.fit_spectra(*f64, **params)


@cite(*_CITE_FIT)
def fit_spectra(
    catalog,
    stations,
    velocity_model,
    spectra,
    *,
    density=None,
    free_surface=None,
    p_radiation=None,
    s_radiation=None,
    geometric_spreading=None,
    spreading_exponent=None,
    spreading_cutoff=None,
    weighting=None,
    radius_constant=None,
    t_star_min=None,
    t_star_max=None,
    fc_min=None,
    fc_max=None,
    n=None,
    gamma=None,
    mw_variability=None,
    max_misfit=None,
    energy_freqmin=None,
    energy_freqmax=None,
    **kwargs,
) -> pd.DataFrame:
    r"""
    Fit a source model with whole-path attenuation (Brune's by default) to
    each combined spectrum, and derive its source parameters, as
    SourceSpec does.

    Each spectrum is corrected for geometric spreading, converted to
    moment-magnitude units and fitted by weighted least squares with
    `source_spectrum()` of the shape ``n``, ``gamma`` for $M_w$, the corner
    frequency $f_c$ and $t^*$. The derived parameters are $M_0$
    (`seismic_moment()`), the source radius, the static stress drop, the
    quality factor, the radiated energy (Boatwright et al., 2002; Lancieri
    et al., 2012, with the finite-bandwidth correction of Di Bona &
    Rovelli, 1988, of the fitted shape), its `energy_magnitude()` and the
    apparent stress; their formulas are in the Notes.

    Parameters
    ----------
    catalog : obspy.core.event.Catalog, pydantic catalog or EventTables
        The events of ``spectra`` (their reference origins give the
        distances and travel times).
    stations : seis.Inventory, obspy.Inventory or pandas.DataFrame
        Station coordinates.
    velocity_model : pandas.DataFrame or path
        1D velocity model (m, m/s): the phase velocities at the source
        and below each station.
    spectra : Patch
        Spectra of `spectra()`, or some of them (a `select()` of the patch);
        its combined spectra are fitted.
    density : float, optional
        Density at the source and the stations (kg/m³, default 2500); one in
        ``velocity_model`` is not used.
    free_surface : float, optional
        Free-surface amplification (default 2).
    p_radiation, s_radiation : float, optional
        Average radiation pattern coefficients (default 0.52 and 0.62,
        Boore & Boatwright, 1984).
    geometric_spreading : str, optional
        ``"r_power_n"`` (default, $G = R^p$, $R$ the hypocentral distance in m)
        or ``"boatwright"`` (Boatwright et al., 2002: $R$ within
        ``spreading_cutoff`` $r_0$, then $r_0 (R / r_0)^{\eta(f)}$, $\eta$
        from 0.5 below 0.2 Hz to 0.7 above 0.25 Hz).
    spreading_exponent : float, optional
        Exponent $p$ of ``"r_power_n"`` (default 1; not the spectral
        fall-off ``n``).
    spreading_cutoff : float, optional
        Hinge distance of ``"boatwright"`` (m, default 50000).
    weighting : str, optional
        ``"noise"`` (default, the spectra's weights) or ``"uniform"``.
    radius_constant : float, optional
        $k$ of the source radius (default 0.3724 for S, Brune, 1970, and
        0.38 for P, Kaneko & Shearer, 2014; Madariaga, 1976, gives 0.21
        for S and 0.32 for P).
    t_star_min, t_star_max : float, optional
        Bounds of t* (s, default 0.001 and 0.25). Equal bounds fix t* (for
        example from a regional Q, or 0 for no attenuation, with an
        infinite Q): the fit then has one parameter fewer, and t* and Q
        have no uncertainty. ``t_star_at_bound`` marks fits with t* at one of
        two other bounds.
    fc_min, fc_max : float, optional
        Bounds of fc (Hz; default a decade below and above the starting
        value, SourceSpec's frequency of the first maximum of the weight).
        Given bounds hold even when the starting value is outside them.
        Equal bounds fix fc, which then never has status 3 or 4.
    n, gamma : float, optional
        Shape of the source spectrum, fixed in the fit (`source_spectrum()`):
        the high-frequency fall-off n (default 2) and the corner sharpness
        γ (default 1), Brune's; ``gamma=2`` is Boatwright's. The
        radius constants are those of circular-source models with an ω²
        fall-off, so fc of another shape gives a radius and stress drop not
        directly comparable with Brune's; compare shapes by ``misfit``. With
        ``n <= 1.5`` the shape's energy is infinite and the radiated energy
        has `ENERGY_STATUS` 5.
    mw_variability : float, optional
        Allowed Mw above and below the spectrum's range (default 0.1).
    max_misfit : float, optional
        Largest root-mean-square misfit (magnitude units) of a fit to keep
        (default none).
    energy_freqmin, energy_freqmax : float, optional
        Band of the energy integral (Hz; default the whole spectrum). As in
        SourceSpec, the finite-bandwidth correction restores the energy
        above the band only: raising `energy_freqmin` above the lowest
        frequencies lowers the energy.
    **kwargs
        Unknown keywords raise ``TypeError``.

    Returns
    -------
    pandas.DataFrame
        One row per combined spectrum: ``event_id``, ``network``,
        ``station``, ``location``, ``channel``, ``phase``, ``distance``
        (m), ``azimuth`` (degrees clockwise from north, source to station),
        ``travel_time`` (s), ``snr``,
        ``status`` (`STATUS`), ``n_frequencies``, ``t_star_at_bound`` (bool,
        see the notes), and each of ``mw``,
        ``fc`` (Hz), ``t_star`` (s), ``m0`` (N·m), ``radius`` (m),
        ``stress_drop`` (Pa), ``quality_factor`` and ``apparent_stress``
        (Pa) with ``<name>_lower`` and ``<name>_upper`` (distances to the
        ends of its one-sigma interval; ``quality_factor_upper`` is ``inf``
        where the interval of ``t_star`` reaches 0), ``misfit``,
        ``energy`` (J), ``energy_status`` (`ENERGY_STATUS`) and ``me``. Spectra at
        stations without coordinates are left out with a warning; failed
        fits keep their row with a `FitFailedWarning`. Fits (status 0)
        without an energy (energy status other than 0, most often 3: the
        noise integral is at least the signal's) keep their other
        parameters, with NaN energy, Me and apparent stress, and are
        named in one `EnergyFailedWarning`.

    Notes
    -----
    A displacement spectrum $U(f)$ (m·s) at hypocentral distance $R$ (m)
    becomes a moment spectrum $M(f) = C \, G(R, f) \, U(f)$ (N·m), with
    the moment coefficient

    $$
    C = \frac{4\pi \sqrt{\rho_s \rho_r} \, v_s^{5/2} \, v_r^{1/2}}{F \, \mathcal{R}},
    $$

    $\rho_s$, $\rho_r$ the densities (kg/m³) and $v_s$, $v_r$ the velocities
    of the phase (m/s) at the source and below the receiver, $F$ the
    free-surface factor and $\mathcal{R}$ the average radiation coefficient
    of the phase. Its magnitudes $Y_j = \tfrac{2}{3} [\log_{10} M(f_j) - 9.1]$
    are fitted by `source_spectrum()`, $\hat{Y}_j$, minimizing

    $$
    S = \sum_j w_j \left( Y_j - \hat{Y}_j \right)^2
    $$

    with the spectra's weights $w_j$ (or 1); ``misfit`` is
    $\sqrt{S / \sum_j w_j}$. With $\beta$ the S velocity at the source (m/s)
    and $T$ the travel time (s), the radius (m), the static stress drop (Pa),
    the quality factor and the apparent stress (Pa) are

    $$
    a = \frac{k \beta}{f_c}, \qquad \Delta\sigma = \frac{7 M_0}{16 \, a^3}, \qquad
    Q = \frac{T}{t^*}, \qquad \sigma_a = \frac{\rho_s \beta^2 E_R}{M_0}
    $$

    (Kaneko & Shearer, 2014, eqs. 1 and 2; Eshelby, 1957; Wyss & Brune,
    1968), and the radiated energy (J; adapted from Lancieri et al., 2012,
    eq. 3)

    $$
    E_R = \frac{8\pi \rho_r v_r (1 + q_\phi)}{F^2 \, \Phi} \int_{f_1}^{f_2}
    (2\pi f)^2 \, G(R, f)^2 \left[ U(f)^2 - U_N(f)^2 \right]
    e^{2\pi f t^*} \, \mathrm{d}f,
    $$

    with $U_N$ the noise spectrum, $f_1$ and $f_2$ the lowest and highest
    fitted frequencies in the energy band, $1 + q_\phi$ equal to $1 + 15.6$
    for P and $1 + 1/15.6$ for S, and $\Phi$ the share of the shape's
    energy below $f_2$: for Brune's,
    $\Phi = \tfrac{2}{\pi} [\arctan x - x / (1 + x^2)]$ with $x = f_2 / f_c$
    (Lancieri et al., 2012, eq. 4); for another shape, a regularized
    incomplete beta function (see the about-note on `seis.source`).

    ``t_star_at_bound`` is True where t* is at ``t_star_min`` (or
    ``t_star_max``): the spectrum asks for less (or more) attenuation than
    that, and fc and the stress drop make up for it. Such a fit keeps its
    status and counts in the averages. On real records it is mostly a property
    of the station, its site or its response. It is False for a fixed t* and
    for a fit without values.

    Examples
    --------
    >>> from seis import source
    >>> from seis import examples
    >>> data = examples.make_source(n_events=1, n_stations=4, mw=3.0)
    >>> spec = source.spectra(data.catalog, data.waveforms)
    >>> fits = source.fit_spectra(data.catalog, data.inventory, data.model, spec)
    >>> bool(abs(fits.mw.median() - 3.0) < 0.05)
    True
    """
    reject_unknown("fit_spectra", kwargs, _REPLACED)
    params = DEFAULTS.collect(locals(), _FIT)
    rho = positive("density", DEFAULTS.value("density", density))
    _check_density(np.array(rho))
    rows = _fit_rows(spectra)
    phase = spectra.attrs["phase"]
    _src.check_fit_params(phase=phase, **params)
    model = _checked_1d(
        velocity_model, "seis.source", "use a 1D model of the source region"
    )
    T.check_input(catalog)
    tables = T.to_tables(catalog)
    refs = C.origins(tables)
    geo = C.geometry(rows, refs, stations)
    rows = rows[geo.keep].reset_index(drop=True)
    n = len(rows)
    key = f"{phase.lower()}_radiation"
    radiation = params.get(key) or DEFAULTS[key]
    pick_ns = rows["pick_time"].to_numpy().astype("datetime64[ns]").view(np.int64)
    pos = rows["position"].to_numpy()

    def block(values, dims):
        values = values if dims == _SPECTRA_DIMS else values.T
        return np.ascontiguousarray(values[pos], dtype=np.float64)

    out = _src.fit_spectra(
        np.ascontiguousarray(spectra.get_array("frequency"), dtype=np.float64),
        block(spectra.data, spectra.dims),
        *(
            block(spectra.get_array(k), spectra.coords.dim_map[k])
            for k in ("noise", "weight")
        ),
        geo.distance,
        (pick_ns - geo.origin_ns) / C.NS,
        np.full(n, rho),
        velocity_at(model, geo.depth, phase),
        velocity_at(model, geo.depth, "S"),
        np.full(n, rho),
        velocity_at(model, -geo.elevation, phase),
        np.full(n, float(radiation)),
        phase=phase,
        **params,
    )
    table = rows.drop(columns=["position", "pick_time"]).assign(
        phase=phase,
        distance=geo.distance,
        azimuth=geo.azimuth,
        travel_time=(pick_ns - geo.origin_ns) / C.NS,
    )
    table = pd.concat([table, pd.DataFrame(out)], axis=1)

    def named(rows, column):
        """``event:NET.STA.LOC.CHA (<column> <code>)`` of each of ``rows``."""
        label = column.replace("_", " ")
        return [
            f"{r.event_id}:{r.network}.{r.station}.{r.location}.{r.channel} "
            f"({label} {code})"
            for r, code in zip(rows.itertuples(), rows[column], strict=True)
        ]

    _warn.warn_events(
        FitFailedWarning,
        "have no usable fit (see seis.source.STATUS)",
        named(table[table["status"] != 0], "status"),
        noun="spectra",
    )
    lost = table[(table["status"] == 0) & (table["energy_status"] != 0)]
    _warn.warn_events(
        EnergyFailedWarning,
        "have no radiated energy, Me or apparent stress "
        "(see seis.source.ENERGY_STATUS)",
        named(lost, "energy_status"),
        noun="fits",
    )
    return table


# ----------------------------------------------------------------- averages


@cite("satriano2024sourcespec", *_CITE_ENERGY_MAGNITUDE)
def source_parameters(fits: pd.DataFrame, *, n_iqr=None) -> pd.DataFrame:
    r"""
    Event source parameters: the averages of the station fits, as
    SourceSpec's weighted means.

    Fits with status 0 count, also those with t* at a bound of its search
    (``t_star_at_bound``). For each parameter, outliers beyond
    ``n_iqr`` interquartile ranges from the quartiles are left out; the
    rest are averaged with weights $1 / W^2$ ($W$ the width of each fit's
    one-sigma interval, in log10 for parameters averaged in log10), or
    equally when no fit has an interval. Mw, t* and Q are averaged
    linearly, the others in log10 (their uncertainties are then
    asymmetric). Me is the `energy_magnitude()` of the average energy.

    Parameters
    ----------
    fits : pandas.DataFrame
        The table of `fit_spectra()`.
    n_iqr : float, optional
        Outlier limit in interquartile ranges (default 1.5); ``numpy.inf``
        keeps every fit.

    Returns
    -------
    pandas.DataFrame
        One row per event with a usable fit: ``event_id``, ``n_stations``
        (distinct stations with a usable fit), and for each of ``mw``,
        ``m0`` (N·m), ``fc`` (Hz), ``t_star`` (s), ``radius`` (m), ``stress_drop`` (Pa),
        ``quality_factor``, ``energy`` (J), ``apparent_stress`` (Pa) and
        ``me`` the value with ``<name>_lower`` and ``<name>_upper``
        (distances to the ends of its interval, the spread of the fits; NaN
        from one station, whose fit has intervals of its own) and
        ``<name>_count``
        (fits averaged: one per instrument, as in SourceSpec; which ones,
        `averaged_fits()`), and
        ``mw_stations``, ``energy_stations`` and ``me_stations`` (distinct
        stations among the fits averaged, the magnitudes' station count),
        and ``n_iqr`` (the outlier limit, ``inf`` for none, which
        `spectral_magnitudes()` reads).

    Notes
    -----
    For the values $x_i$ of an event with intervals
    $[x_i - \ell_i, x_i + u_i]$, values outside
    $[Q_1 - k \, \mathrm{IQR}, \; Q_3 + k \, \mathrm{IQR}]$ are left out
    ($Q_1$, $Q_3$ the quartiles of the values themselves, by linear
    interpolation, $\mathrm{IQR} = Q_3 - Q_1$, $k$ = ``n_iqr``; no test when
    the values agree within 0.01% of their mean), and the rest averaged as

    $$
    \bar{x} = \frac{\sum_i w_i x_i}{\sum_i w_i}, \qquad w_i = \frac{1}{W_i^2},
    \qquad \sigma = \sqrt{\frac{\sum_i w_i (x_i - \bar{x})^2}{\sum_i w_i}},
    $$

    with $W_i = \ell_i + u_i$ (a zero width takes the smallest positive one;
    a fit without an interval is left out when others have one, and one whose
    interval is infinite always; one without an upper bound of Q, where t* may
    be 0, or of the radius before the outliers are looked for) and
    $\bar{x} \pm \sigma$ the result. For a
    parameter averaged in log10, $x_i$ is $\log_{10} x_i$,
    $W_i = \log_{10}(x_i + u_i) - \log_{10}(x_i - \ell_i)$ (a lower end at or
    below 0 taken as $x_i / 10$), and the result $10^{\bar{x}}$ with the
    interval $[10^{\bar{x} - \sigma}, 10^{\bar{x} + \sigma}]$.

    Noise adds to the spectra above the corner, which lowers fc and the
    stress drop of every station alike, so the intervals do not show it. An
    event whose averaged fits have a median ``snr`` below 5 is named in a
    `PoorFitWarning`.
    """
    k = _n_iqr(n_iqr)
    good, out, weights = _averages(fits, k)
    if "snr" in good:
        snr = pd.Series(floats(good["snr"], "fits.snr"))[weights["fc"] > 0]
        snr = snr.groupby(good["event_id"], sort=False)
        _warn.warn_events(
            PoorFitWarning,
            f"with a median signal-to-noise ratio (snr) below {LOW_SNR:g}: noise "
            "lowers fc and the stress drop, by about half at 3, and the intervals "
            "do not show it",
            [f"{e} ({x:.1f})" for e, x in snr.median().items() if x < LOW_SNR],
        )
    out["n_iqr"] = np.inf if k is None else k
    return out


@cite("satriano2024sourcespec")
def averaged_fits(fits: pd.DataFrame, *, n_iqr=None) -> pd.DataFrame:
    """
    Which fits `source_parameters()` averages, parameter by parameter.

    A fit can enter the average of one parameter and not another's: the
    outliers are found per parameter, and a fit without an interval is
    left out where others have one. Count the instruments, channels or
    stations behind each average from this table.

    Parameters
    ----------
    fits : pandas.DataFrame
        The table of `fit_spectra()`.
    n_iqr : float, optional
        Outlier limit in interquartile ranges, as in `source_parameters()`
        (default 1.5); ``numpy.inf`` keeps every fit.

    Returns
    -------
    pandas.DataFrame
        ``fits`` (a copy, same rows and index) with a bool column
        ``<name>_used`` for each parameter averaged, ``mw``, ``m0``,
        ``fc``, ``t_star``, ``radius``, ``stress_drop``,
        ``quality_factor``, ``energy`` and ``apparent_stress``: whether the
        fit has a weight in its event's average (``energy_used`` is also
        Me's). Fits with a status other than 0 are used by none.

    Examples
    --------
    >>> from seis import source
    >>> from seis import examples
    >>> data = examples.make_source(n_events=1, n_stations=6, mw=3.0)
    >>> spec = source.spectra(data.catalog, data.waveforms)
    >>> fits = source.fit_spectra(data.catalog, data.inventory, data.model, spec)
    >>> used = source.averaged_fits(fits)
    >>> counts = source.source_parameters(fits)
    >>> int(used["fc_used"].sum()) == int(counts["fc_count"].iloc[0])
    True
    """
    good, _, weights = _averages(fits, _n_iqr(n_iqr))
    out = fits.copy()
    rows = good["_row"].to_numpy(dtype=np.int64)
    for name, _ in _AVERAGED:
        used = np.zeros(len(fits), dtype=bool)
        used[rows] = weights[name] > 0
        out[f"{name}_used"] = used
    return out


#: The parameters whose upper bound a fit may lack, where an interval of t* or fc
#: reaches 0. Such a fit is not averaged, so it is no measure of the outliers.
_UNBOUNDED = ("quality_factor", "radius")


def _averages(fits: pd.DataFrame, k: float | None):
    """
    The good fits of ``fits`` (status 0) in event order, with ``_row``,
    their position in ``fits``; the table of `source_parameters()` without
    its ``n_iqr`` column; and each good fit's weight in its event's
    average of each parameter.
    """
    required = ("event_id", "network", "station", "status", "mw")
    missing = [c for c in required if c not in fits.columns]
    if missing:
        raise ValueError(f"fits must be a table of fit_spectra(); missing {missing}")
    keep = np.flatnonzero(fits["status"].to_numpy() == 0)
    good = fits.iloc[keep].assign(_row=keep)
    order = np.argsort(pd.factorize(good["event_id"])[0], kind="stable")
    good = good.iloc[order].reset_index(drop=True)
    codes, events = pd.factorize(good["event_id"])
    offsets = np.concatenate(
        [[0], np.cumsum(np.bincount(codes, minlength=len(events)))]
    )
    out = pd.DataFrame({"event_id": np.asarray(events, dtype=object).astype(str)})
    station = (
        good["network"].astype(str) + "." + good["station"].astype(str)
    ).to_numpy()

    def stations(used):
        """Distinct stations of each event among the ``used`` fits."""
        counts = pd.Series(station[used]).groupby(codes[used]).nunique()
        return counts.reindex(range(len(events)), fill_value=0).to_numpy()

    out["n_stations"] = stations(np.ones(len(good), dtype=bool))
    weights = {}
    for name, log in _AVERAGED:

        def column(suffix, name=name):
            key = f"{name}{suffix}"
            if key in good.columns:
                return np.ascontiguousarray(floats(good[key], f"fits.{key}"))
            return np.full(len(good), np.nan)

        value, upper = column(""), column("_upper")
        if name in _UNBOUNDED:
            value = np.where(upper == np.inf, np.nan, value)
        s = _src.summarize(
            value,
            column("_lower"),
            upper,
            offsets.astype(np.int64),
            logarithmic=log,
            n_iqr=k,
        )
        # (Two instruments of one station say nothing of the spread of stations.)
        spread = stations(s["weight"] > 0) > 1
        out[name] = s["value"]
        out[f"{name}_lower"] = np.where(spread, s["lower"], np.nan)
        out[f"{name}_upper"] = np.where(spread, s["upper"], np.nan)
        out[f"{name}_count"] = s["n"]
        weights[name] = s["weight"]
        if name in ("mw", "energy"):
            out[f"{name}_stations"] = stations(s["weight"] > 0)
    er = out["energy"].to_numpy()
    me = energy_magnitude(er)
    out["me"] = me
    out["me_lower"] = me - energy_magnitude(er - out["energy_lower"].to_numpy())
    out["me_upper"] = energy_magnitude(er + out["energy_upper"].to_numpy()) - me
    out["me_count"] = out["energy_count"]
    out["me_stations"] = out["energy_stations"]
    return good, out, weights


# The columns of source_parameters() that spectral_magnitudes() reads.
_MAGNITUDE_FIELDS = (
    "mw",
    "mw_lower",
    "mw_upper",
    "mw_stations",
    "me",
    "me_lower",
    "me_upper",
    "me_stations",
    "m0",
    "fc",
    "stress_drop",
    "energy",
    "t_star",
    "radius",
)


def _check_parameters(parameters: pd.DataFrame, again: pd.DataFrame) -> None:
    """
    Raise a ``ValueError`` naming the first of the event ids and
    `_MAGNITUDE_FIELDS` where ``parameters`` differs from ``again``, the
    parameters recomputed from the fits.
    """
    differ = "parameters are not the source_parameters() of fits: {} differs"
    ids = parameters["event_id"].astype(str)
    if ids.duplicated().any() or set(ids) != set(again["event_id"]):
        raise ValueError(differ.format("event_id"))
    redo = again.set_index("event_id").loc[ids]
    for name in _MAGNITUDE_FIELDS:
        mine = parameters[name].to_numpy(dtype=np.float64)
        # (Station counts are counts: equal, not close.)
        rtol = 0.0 if name.endswith("_stations") else 1e-9
        if not np.allclose(
            redo[name].to_numpy(dtype=np.float64),
            mine,
            rtol=rtol,
            atol=0.0,
            equal_nan=True,
        ):
            raise ValueError(differ.format(name))


@cite("satriano2024sourcespec", *_CITE_MOMENT, *_CITE_ENERGY_MAGNITUDE)
def spectral_magnitudes(catalog, fits: pd.DataFrame, parameters: pd.DataFrame):
    r"""
    Add the moment and energy magnitudes of `source_parameters()`, with
    their station magnitudes, to their events.

    Each event gets an ``Mw`` magnitude (with its lower and upper
    uncertainties, the number of distinct stations as its station count,
    and a comment with fc, the stress drop, the radiated energy, t* and
    the source radius), and an ``Me`` magnitude where its energy is known.
    Each fit used gives an ``Mw`` (and ``Me``) station magnitude on its
    instrument (channel: band and instrument code), and each magnitude
    lists them as station magnitude contributions with their weight in
    the average (0 for an outlier) and residual. The Mw becomes the
    event's preferred magnitude when it had none.

    The event magnitude is the weighted mean $\bar{M} = \sum_i \hat{w}_i M_i$
    of its station magnitudes $M_i$, with $\hat{w}_i = w_i / \sum_j w_j$ the
    normalized weights $w_i$ of `source_parameters()` (for Me those of the
    energy, averaged in log10, of which Me is a linear function), and each
    contribution's residual is $M_i - \bar{M}$.

    Parameters
    ----------
    catalog : obspy.core.event.Catalog, pydantic catalog or EventTables
        The events.
    fits : pandas.DataFrame
        The table of `fit_spectra()` that ``parameters`` averages.
    parameters : pandas.DataFrame
        The table of `source_parameters()` of ``fits``.

    Returns
    -------
    obspy.core.event.Catalog, pydantic catalog or EventTables
        The catalog, of the kind of ``catalog``, with the magnitudes.
        Events without a magnitude raise a `MagnitudeFailedWarning`.

    Raises
    ------
    ValueError
        If ``parameters`` is not the table of `source_parameters()` of
        ``fits``: a column is missing, or its event ids or a value it
        uses differ from the parameters of ``fits`` (the error names the
        column).
    """
    missing = [
        c
        for c in ("event_id", "n_iqr", *_MAGNITUDE_FIELDS)
        if c not in parameters.columns
    ]
    if missing:
        raise ValueError(
            f"parameters must be a table of source_parameters(); missing {missing}"
        )
    limit = pd.unique(parameters["n_iqr"].to_numpy(dtype=np.float64))
    if len(limit) > 1:
        raise ValueError("parameters must come from one source_parameters() call")
    good, again, weights = _averages(fits, _n_iqr(limit[0]) if len(limit) else None)
    _check_parameters(parameters, again)
    T.check_input(catalog)
    tables = T.to_tables(catalog)
    refs = C.origins(tables)
    # The magnitudes are the recomputed parameters (event ids as str, as
    # the tables', counts as int), which the check found equal.
    par = again[again["event_id"].isin(refs.index)]
    has = np.isfinite(par["mw"].to_numpy(dtype=np.float64))
    lost = set(refs.index) - set(par.loc[has, "event_id"])
    _warn.warn_events(MagnitudeFailedWarning, "have no moment magnitude", sorted(lost))
    par = par[has]
    ids = par["event_id"].to_numpy(dtype=object)
    origin_ids = refs.loc[ids, "resource_id"].to_numpy(dtype=object)
    comments = [
        (
            f"seis.source: fc={r.fc:.4g} Hz, stress_drop={r.stress_drop:.4g} Pa, "
            f"energy={r.energy:.4g} J, t_star={r.t_star:.4g} s, "
            f"radius={r.radius:.4g} m, m0={r.m0:.4g} N*m"
        )
        for r in par.itertuples()
    ]
    has_me = np.isfinite(par["me"].to_numpy(dtype=np.float64))
    station_rows, contributions = [], {}
    for kind, column, weight, events in (
        ("Mw", "mw", weights["mw"], ids),
        ("Me", "me", weights["energy"], ids[has_me]),
    ):
        rows, cells = C.fit_station_magnitudes(
            good, column, weight, par.set_index("event_id")[column], refs, kind
        )
        station_rows.append(rows)
        contributions[kind] = [cells.get(e, ()) for e in events]
    mw = C.magnitude_rows(
        ids,
        origin_ids,
        "Mw",
        par["mw"],
        par["mw_lower"],
        par["mw_upper"],
        par["mw_stations"],
        comments,
        C.without_preferred_magnitude(tables, ids),
        contributions["Mw"],
    )
    me = C.magnitude_rows(
        ids[has_me],
        origin_ids[has_me],
        "Me",
        par["me"][has_me],
        par["me_lower"][has_me],
        par["me_upper"][has_me],
        par["me_stations"][has_me],
        [""] * int(has_me.sum()),
        np.zeros(int(has_me.sum()), dtype=bool),
        contributions["Me"],
    )
    magnitudes = pd.concat([mw, me], ignore_index=True)
    return T.output_results(
        catalog,
        tables,
        {
            "magnitudes": magnitudes,
            "events": C.station_magnitude_events(pd.concat(station_rows)),
        },
    )


# ----------------------------------------------------------- ground motion


def peak_ground_motion_arrays(traces) -> dict[str, np.ndarray]:
    """
    The largest absolute value of each trace, as arrays.

    Parameters
    ----------
    traces : sequence of numpy.ndarray
        1-D float64 traces (read without a copy).

    Returns
    -------
    dict of numpy.ndarray
        ``peak`` (the traces' units; NaN for an empty trace or one with
        NaN) and ``index`` (its first sample, -1 for none).
    """
    return _src.peaks([np.asarray(t, dtype=np.float64) for t in traces])


def peak_ground_motion(waveforms) -> pd.DataFrame:
    """
    Peak ground motion of each trace segment: the largest absolute value.

    A trace with gaps (masked samples) is split at them, and each
    contiguous segment gets its own row, with its start time. The units
    are those of the samples: displacement (m) gives PGD, velocity
    (m/s) PGV and acceleration (m/s²) PGA. Convert first:
    ``acc = spool.remove_response(inventory, "ACC")``;
    gmprocess and the USGS ShakeMap report PGA in %g and PGV in cm/s.

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The traces: a stream, or a `seis.Patch` or `seis.Spool` (anything
        `seis.spool()` reads).

    Returns
    -------
    pandas.DataFrame
        One row per contiguous segment (per trace without gaps, or per
        channel of each patch):
        ``network``, ``station``, ``location``, ``channel``, ``starttime``
        (of the segment, ``datetime64[ns]``), ``patch`` (the place of the
        row's patch in ``seis.spool(waveforms)``, from 0), ``peak`` and ``time``
        (of the peak, NaT for none).

    Examples
    --------
    >>> import seis
    >>> from seis import source
    >>> x = [0.0, -2.0, 1.0]
    >>> patch = seis.Patch.from_timeseries(x, start="2024-01-01", step=0.01)
    >>> float(source.peak_ground_motion(patch).peak[0])
    2.0
    """
    lanes = _lanes.lanes(waveforms)
    lanes.check_units(range(len(lanes)), tuple(_lanes.MOTION.values()), _REMOVE)
    out = lanes.in_parts(lambda data, _: _src.peaks(data))
    return pd.DataFrame(
        {
            **lanes.codes(),
            "starttime": lanes.start.view("datetime64[ns]"),
            "patch": lanes.patch,
            "peak": out["peak"],
            "time": lanes.times(out["index"]),
        }
    )


@cite("boore2006", "boore2010")
def horizontal_peaks_arrays(first, second) -> dict[str, np.ndarray]:
    """
    Horizontal combinations of the peaks of pairs of components, as
    arrays (the method of `horizontal_peaks()`).

    Parameters
    ----------
    first, second : sequence of numpy.ndarray
        The two horizontal components of each pair (1-D float64, equally
        long within a pair).

    Returns
    -------
    dict of numpy.ndarray
        ``larger``, ``geometric_mean``, ``vector_sum``, ``rotd50`` and
        ``rotd100`` of each pair.
    """
    return _src.horizontals(
        [np.asarray(t, dtype=np.float64) for t in first],
        [np.asarray(t, dtype=np.float64) for t in second],
    )


@cite("boore2006", "boore2010")
def horizontal_peaks(waveforms) -> pd.DataFrame:
    """
    Horizontal peak ground motion of each instrument, as gmprocess
    defines it.

    The two horizontal components of an instrument (channels ending in N
    and E, else 1 and 2, of one location and band) are cut to their
    common span; for traces in segments, the common spans of every pair
    of segments (with one sampling rate and sample times within 1% of an
    interval) are measured together. The combinations (Boore et al., 2006; Boore, 2010):
    ``larger`` (the larger of the two peaks), ``geometric_mean``
    (``sqrt(peak1 peak2)``), ``vector_sum`` (the peak of
    ``sqrt(x1² + x2²)``), ``rotd50`` and ``rotd100`` (the median and the
    largest peak of the components rotated through 0-179°, in 1° steps).

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        The traces, in one ground-motion unit (see `peak_ground_motion()`):
        a stream, or a `seis.Patch` or `seis.Spool` (anything `seis.spool()`
        reads).

    Returns
    -------
    pandas.DataFrame
        One row per instrument with both components: ``network``,
        ``station``, ``location``, ``channel`` (the band and instrument
        codes), ``larger``, ``geometric_mean``, ``vector_sum``,
        ``rotd50`` and ``rotd100``.
    """
    lanes = _lanes.lanes(waveforms)
    pairs = {
        key: (found[a], found[b])
        for key, found in lanes.by_instrument.items()
        for a, b in (("1", "2"), ("N", "E"))  # (N and E, where both are)
        if a in found and b in found
    }
    used = [k for x, y in pairs.values() for k in (*x, *y)]
    lanes.check_codes(used)
    lanes.check_units(used, tuple(_lanes.MOTION.values()), _REMOVE)
    start, end, step = (x.tolist() for x in (lanes.start, lanes.end, lanes.step))
    keys, first, second = [], [], []
    for key, pair in pairs.items():
        # Peaks are maxima over samples: the common spans of every pair of
        # segments are measured together.
        parts = []
        for both in product(*pair):
            a, b = both
            # (records more than an interval apart have no common span)
            apart = max(start[a], start[b]) - min(end[a], end[b])
            if apart > step[a]:
                continue
            if span := lanes.common(list(both)):
                at, n = span
                cut = zip(both, at, strict=True)
                parts.append([lanes.samples(k)[i : i + n] for k, i in cut])
        if parts:
            keys.append(key)
            x, y = (
                np.concatenate(p, dtype=np.float64) for p in zip(*parts, strict=True)
            )
            first.append(x)
            second.append(y)
    out = _src.horizontals(first, second)
    table = pd.DataFrame(keys, columns=["network", "station", "location", "channel"])
    for name, values in out.items():
        table[name] = values
    return table


# --------------------------------------------------------- local magnitude


@cite("uhrhammer1990", *OBSPY)
def wood_anderson(waveforms, *, motion=None, clip_samples=None):
    """
    Simulate a Wood-Anderson seismometer: its displacement (m).

    The response is ObsPy's (poles ``-6.283 ± 4.7124j``, a period of
    0.8 s and damping 0.8, two zeros, static magnification 2080 as
    measured by Uhrhammer & Collins, 1990), applied in the frequency domain as
    ObsPy's ``simulate_seismometer`` does without its taper, mean
    removal and PITSA detrend (remove the mean and taper first if needed).

    Parameters
    ----------
    waveforms : obspy.Stream, Patch or Spool
        Ground motion (``motion``) with the instrument response removed: a
        stream, or a `seis.Patch` or `seis.Spool` (anything `seis.spool()`
        reads). A trace with gaps (masked samples) is split at them.
    motion : str, optional
        ``"displacement"`` (m), ``"velocity"`` (m/s, default) or
        ``"acceleration"`` (m/s²).
    clip_samples : int, optional
        Flat-top samples that make a record clipped, each judged with the
        other records of its channel (`clipped_traces()`; default 10; 0: no
        check).

    Returns
    -------
    Patch or Spool
        Wood-Anderson displacement (m) with the coordinates of the input: a
        patch for a patch, else a spool. Flat-topped (clipped) records are
        left out with a `ClippedWarning` (`clipped_traces()`; check the raw
        records too, as removing the response hides most clipping), so
        `local_magnitudes()` uses none; a patch keeps its other channels.
    """
    params = {"motion": DEFAULTS.value("motion", motion)}
    _src.check_spectra_params(**params)
    clip = _clip_samples(clip_samples)
    lanes = _lanes.lanes(waveforms)
    _check_motion(lanes, range(len(lanes)), motion)
    if clip:
        bad = np.array(_channel_flats(lanes), dtype=np.int64) >= clip
        starts = lanes.start.view("datetime64[ns]")
        _warn_clipped(
            [f"{lanes.ids[k]} at {starts[k]}Z" for k in np.flatnonzero(bad)], clip, ""
        )
        lanes = lanes.take(~bad)
    out = _src.wood_anderson(lanes.data, lanes.rate, **params)
    return lanes.like(out, data_units="m", data_type="displacement")


@cite(*_CITE_LOCAL, "uhrhammer1990", *OBSPY)
def local_magnitudes_arrays(
    traces, sampling_rate, trace, start, end, distance, *, distance_correction=None
) -> dict[str, np.ndarray]:
    """
    Peak Wood-Anderson amplitudes in windows and their local magnitudes,
    as arrays (the method of `local_magnitudes()`).

    Parameters
    ----------
    traces : sequence of numpy.ndarray
        Wood-Anderson displacement (m, 1-D float64).
    sampling_rate : array_like
        Sampling rate of each trace (Hz).
    trace : numpy.ndarray
        int64 trace of each row.
    start, end : numpy.ndarray
        Window of each row (s from its trace's first sample).
    distance : numpy.ndarray
        Hypocentral distance of each row (m).
    distance_correction : str, optional
        As for `local_magnitude()`.

    Returns
    -------
    dict of numpy.ndarray
        ``amplitude`` (m), ``index`` (sample of the peak), ``ml`` and
        ``status`` (`LOCAL_STATUS`) of each row.
    """
    params = DEFAULTS.collect(locals(), ["distance_correction"])
    return _src.local_magnitudes(
        [np.asarray(t, dtype=np.float64) for t in traces],
        np.asarray(sampling_rate, dtype=np.float64),
        np.asarray(trace, dtype=np.int64),
        np.asarray(start, dtype=np.float64),
        np.asarray(end, dtype=np.float64),
        np.asarray(distance, dtype=np.float64),
        **params,
    )


def _first_noise(quiet, length: float):
    """The start of the noise window that ends at ``quiet`` (s from the first
    sample): it is as long as that of the peak, or shorter, after the edge."""
    return np.maximum(quiet - length, _WA_EDGE)


def _ml_record(
    lanes: _lanes.Lanes, window: tuple[int, int], quiet: int, noise: bool, k: int
) -> tuple:
    """What puts the records of one channel in order for `local_magnitudes()`:
    first those with a peak in ``window`` (ns), then those with the most of it,
    then, if ``noise`` counts, those with a peak in the noise that ends at
    ``quiet`` (ns), then with the most noise."""

    def peak(start: float, end: float) -> bool:
        a, b = (math.floor(t * lanes.rate[k] + 0.5) for t in (start, end))
        return _measured(lanes, k, a, b + 1 - a)

    length = (window[1] - window[0]) / C.NS
    start, last = lanes.since(window[0], k), lanes.since(quiet, k)
    first = float(_first_noise(last, length))
    quieter = noise and last - first >= _WA_EDGE and peak(first, last)
    most = window[1] - window[0], quiet - int(lanes.start[k]) - round(_WA_EDGE * C.NS)
    return (
        not peak(start, start + length),
        -lanes.held(k, window),
        not quieter,
        -min(most) if quieter else 0,
    )


@cite(*_CITE_LOCAL, "uhrhammer1990", *OBSPY)
def local_magnitudes(
    catalog,
    stations,
    waveforms,
    *,
    distance_correction=None,
    signal_pre_time=None,
    ml_window_length=None,
    min_snr=None,
    n_iqr=None,
    **kwargs,
):
    r"""
    Local magnitudes (ML) from Wood-Anderson amplitudes.

    For each event's reference origin and each station with a pick, the
    peak absolute Wood-Anderson displacement of each horizontal channel
    (ending in N, E, 1 or 2) is read from ``signal_pre_time`` before the
    S pick (else the P pick) for ``ml_window_length``, of several records that
    hold it one whose noise before P can be measured too; a channel of which
    no record holds that pick is left out with a `MissingWaveformWarning`,
    and one whose peak is less than ``min_snr`` times that of the noise before
    P with a `ChannelSkippedWarning`; a `FewStationsWarning` names the events
    that lost whole stations to this and have an ML of fewer than three. A channel's
    ML is `local_magnitude()` at the hypocentral distance; a station's the mean of its
    channels; the event's the mean of its stations after rejecting outliers beyond
    ``n_iqr`` interquartile ranges, with the standard deviation as its uncertainty, none
    from one station (see Notes).

    Parameters
    ----------
    catalog : obspy.core.event.Catalog, pydantic catalog or EventTables
        Events with picks.
    stations : seis.Inventory, obspy.Inventory or pandas.DataFrame
        Station coordinates.
    waveforms : obspy.Stream, Patch or Spool
        Wood-Anderson displacement (m), from `wood_anderson()`.
    distance_correction : str, optional
        As for `local_magnitude()` (default ``"hutton_boore_1987"``).
    signal_pre_time : float, optional
        Window start before the pick (s, default 1).
    ml_window_length : float, optional
        Window length (s, default 15). A station without an S pick is measured
        from its P pick: make the window longer than S - P (about 1 s for every
        8 km), or its ML is that of the P wave.
    min_snr : float, optional
        The least ratio of a channel's peak to that of the noise (default 2; 0:
        no check). The noise window, as long, ends ``signal_pre_time`` before
        the P pick (at the origin time without one) and starts at least 1 s
        into the record, after the edge effects of the simulation. A record
        with less than 1 s of noise is not checked: with the defaults, one that
        starts less than 3 s before the P pick. Nor is one with missing samples
        in it.
    n_iqr : float, optional
        Outlier limit in interquartile ranges (default 1.5); ``numpy.inf``
        keeps every station.
    **kwargs
        Unknown keywords raise ``TypeError``.

    Returns
    -------
    obspy.core.event.Catalog, pydantic catalog or EventTables
        The catalog, of the kind of ``catalog``, with an ``ML`` magnitude
        per event (preferred when the event had no preferred magnitude), an
        ``AML`` amplitude per channel (zero-to-peak, m, its pick and
        window) and an ``ML`` station magnitude per amplitude. The
        magnitude's station magnitude contributions weigh each channel by
        its station's share of the average (equal shares, 0 for an
        outlier) divided among the station's channels, so the weighted
        mean of the channel magnitudes is the event's.

    Notes
    -----
    With $M_{L,s}$ the mean of the channel magnitudes of station $s$ and
    $S$ the stations within $[Q_1 - k \, \mathrm{IQR}, \; Q_3 + k \, \mathrm{IQR}]$
    of their quartiles ($k$ = ``n_iqr``), the event's magnitude and its
    uncertainty are

    $$
    M_L = \frac{1}{|S|} \sum_{s \in S} M_{L,s}, \qquad
    \sigma = \sqrt{\frac{1}{|S|} \sum_{s \in S} \left( M_{L,s} - M_L \right)^2}.
    $$

    Examples
    --------
    >>> from seis import source
    >>> from seis import examples
    >>> data = examples.make_source(n_events=1, n_stations=4)
    >>> wa = source.wood_anderson(data.waveforms)
    >>> cat = source.local_magnitudes(data.catalog, data.inventory, wa)
    >>> cat.magnitudes["magnitude_type"].iloc[0]
    'ML'
    """
    reject_unknown("local_magnitudes", kwargs)
    params = DEFAULTS.collect(locals(), ["distance_correction"])
    _src.check_local_params(**params)
    pre = not_negative(
        "signal_pre_time", DEFAULTS.value("signal_pre_time", signal_pre_time)
    )
    length = positive(
        "ml_window_length", DEFAULTS.value("ml_window_length", ml_window_length)
    )
    min_snr = not_negative("min_snr", DEFAULTS.value("min_snr", min_snr))
    k = _n_iqr(n_iqr)
    T.check_input(catalog)
    tables = T.to_tables(catalog)
    refs = C.origins(tables)
    picks = C.station_picks(tables, refs)
    lanes = _lanes.lanes(waveforms)
    rows, missing = [], []
    for pk in cast(Iterable[Any], picks.itertuples(index=False)):
        use_s = not pd.isna(pk.s_time)
        when = pk.s_time if use_s else pk.p_time
        t_ns = int(pd.Timestamp(when).value)
        positions = lanes.by_station.get((pk.network, pk.station))
        if not positions:
            missing.append(f"{pk.network}.{pk.station}")
            continue
        ends = ("N", "E", "1", "2")
        horizontal = [k for k in positions if lanes.channel[k][-1:] in ends]
        begin = t_ns - round(pre * C.NS)
        finish = begin + round(length * C.NS)
        if pd.isna(pk.p_time):
            quiet = int(pd.Timestamp(refs.at[pk.event_id, "time"]).value)
        else:
            quiet = int(pd.Timestamp(pk.p_time).value) - round(pre * C.NS)
        window = begin, finish
        key = partial(_ml_record, lanes, window, quiet, min_snr > 0)
        found, without = lanes.covering(horizontal, t_ns, window, key)
        missing += [f"{code} ({pk.event_id})" for code in without]
        for i in found:
            codes = lanes.codes(i)
            rows.append(
                dict(
                    event_id=pk.event_id,
                    **codes,
                    lane=i,
                    pick_id=pk.s_id if use_s else pk.p_id,
                    begin=begin,
                    finish=finish,
                    start=lanes.since(begin, i),
                    quiet=lanes.since(quiet, i),
                )
            )
    used = [r["lane"] for r in rows]
    lanes.check_codes(used)
    lanes.check_units(used, ("m",), "give Wood-Anderson displacement (wood_anderson())")
    C.warn_missing_waveforms(missing)
    table = pd.DataFrame(
        rows,
        columns=[
            "event_id",
            "network",
            "station",
            "location",
            "channel",
            "lane",
            "pick_id",
            "begin",
            "finish",
            "start",
            "quiet",
        ],
    )
    geo = C.geometry(table, refs, stations)
    table = table[geo.keep].reset_index(drop=True)
    lanes, lane = lanes.used(table["lane"])
    start = table["start"].to_numpy(dtype=np.float64)
    quiet = table["quiet"].to_numpy(dtype=np.float64)
    first = _first_noise(quiet, length)

    def measure(rows, start, end):
        return _src.local_magnitudes(
            lanes.data, lanes.rate, lane[rows], start, end, geo.distance[rows], **params
        )

    out = measure(slice(None), start, start + length)
    table = table.assign(distance=geo.distance, **out, snr=np.inf)
    known = np.flatnonzero((quiet - first >= _WA_EDGE) & (min_snr > 0))
    noise = measure(known, first[known], quiet[known])["amplitude"]
    with np.errstate(divide="ignore", invalid="ignore"):
        table.loc[known, "snr"] = out["amplitude"][known] / noise
    weak = (table["status"] == 0) & (table["snr"] < min_snr)
    _warn.warn_events(
        ChannelSkippedWarning,
        f"with a peak less than {min_snr:g} times that of the noise before P left out",
        [
            f"{r.network}.{r.station}.{r.location}.{r.channel} "
            f"({r.event_id}: {r.snr:.1f})"
            for r in cast(Iterable[Any], table[weak].itertuples())
        ],
        noun="channel(s)",
    )
    good = table[(table["status"] == 0) & ~weak]
    amplitudes = T.new_rows(
        "amplitudes",
        C.PROGRAM,
        event_id=good["event_id"].to_numpy(dtype=object),
        generic_amplitude=good["amplitude"].to_numpy(dtype=np.float64),
        type=["AML"] * len(good),
        category=["point"] * len(good),
        unit=["m"] * len(good),
        magnitude_hint=["ML"] * len(good),
        pick_id=good["pick_id"].to_numpy(dtype=object),
        network=good["network"].to_numpy(dtype=object),
        station=good["station"].to_numpy(dtype=object),
        location=good["location"].to_numpy(dtype=object),
        channel=good["channel"].to_numpy(dtype=object),
        reference=(good["begin"].to_numpy(dtype=np.int64) + round(pre * C.NS)).view(
            "datetime64[ns]"
        ),
        time_begin=np.full(len(good), pre),
        time_end=np.full(len(good), length - pre),
        evaluation_mode=["automatic"] * len(good),
    )
    good = good.assign(amplitude_id=amplitudes["resource_id"].to_numpy(dtype=object))
    magnitudes, station_rows = _event_local_magnitudes(tables, refs, good, k)
    _warn_few_stations(magnitudes, good, table[weak])
    return T.output_results(
        catalog,
        tables,
        {
            "amplitudes": amplitudes,
            "magnitudes": magnitudes,
            "events": C.station_magnitude_events(station_rows),
        },
    )


def _warn_few_stations(magnitudes, good: pd.DataFrame, weak: pd.DataFrame) -> None:
    """One `FewStationsWarning` for the events of ``magnitudes`` with fewer than
    `_FEW_STATIONS` stations that lost a station to noise: one with channels in
    ``weak`` and none in ``good``."""
    station = ["event_id", "network", "station"]
    lost = pd.MultiIndex.from_frame(weak[station])
    lost = lost.difference(pd.MultiIndex.from_frame(good[station]))
    few = magnitudes[
        (magnitudes["station_count"] < _FEW_STATIONS).to_numpy(dtype=bool)
        & magnitudes["event_id"].isin(lost.get_level_values("event_id")).to_numpy()
    ]
    _warn.warn_events(
        FewStationsWarning,
        f"have a local magnitude of fewer than {_FEW_STATIONS} stations, after "
        "others were left out as noise: it carries the sites of these stations",
        few["event_id"] + " (" + few["station_count"].astype(int).astype(str) + ")",
    )


def _event_local_magnitudes(tables, refs, good: pd.DataFrame, k: float | None):
    """The ML magnitude rows of `local_magnitudes()` and the station
    magnitude rows (one per amplitude of ``good``) they average."""
    stations = (
        good.groupby(["event_id", "network", "station"], sort=False)["ml"]
        .agg(["mean", "size"])
        .reset_index()
    )
    codes, events = pd.factorize(stations["event_id"])
    stations = stations.iloc[np.argsort(codes, kind="stable")].reset_index(drop=True)
    codes, events = pd.factorize(stations["event_id"])
    counts = np.bincount(codes, minlength=len(events))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    ml = np.ascontiguousarray(stations["mean"].to_numpy(dtype=np.float64))
    nan = np.full(len(ml), np.nan)
    s = _src.summarize(ml, nan, nan, offsets, logarithmic=False, n_iqr=k)
    keep = np.isfinite(s["value"])
    ids = np.asarray(events, dtype=object)
    lost = sorted(set(refs.index) - set(ids[keep]))
    _warn.warn_events(MagnitudeFailedWarning, "have no local magnitude", lost)
    # Each channel's weight: its station's share over the station's channels.
    stations["weight"] = s["weight"] / stations["size"].to_numpy()
    stations["event_ml"] = s["value"][codes]
    chan = good.merge(
        stations[["event_id", "network", "station", "weight", "event_ml"]],
        on=["event_id", "network", "station"],
    )
    chan = chan[chan["event_id"].isin(ids[keep])]
    rows = pd.DataFrame(
        {
            "event_id": chan["event_id"].to_numpy(dtype=object),
            "resource_id": T.new_ids(C.PROGRAM, "station_magnitude", len(chan)),
            "mag": chan["ml"].to_numpy(dtype=np.float64),
            "mag_lower_uncertainty": np.nan,
            "mag_upper_uncertainty": np.nan,
            "origin_id": refs.loc[chan["event_id"], "resource_id"].to_numpy(
                dtype=object
            ),
            "network": chan["network"].to_numpy(dtype=object),
            "station": chan["station"].to_numpy(dtype=object),
            "location": chan["location"].to_numpy(dtype=object),
            "channel": chan["channel"].to_numpy(dtype=object),
            "amplitude_id": chan["amplitude_id"].to_numpy(dtype=object),
            "station_magnitude_type": "ML",
            "weight": chan["weight"].to_numpy(dtype=np.float64),
            "residual": (chan["ml"] - chan["event_ml"]).to_numpy(dtype=np.float64),
        }
    )
    cells = C.contribution_cells(rows)
    ids = ids[keep]
    magnitudes = C.magnitude_rows(
        ids,
        refs.loc[ids, "resource_id"].to_numpy(dtype=object),
        "ML",
        s["value"][keep],
        s["lower"][keep],
        s["upper"][keep],
        s["n"][keep],
        [""] * len(ids),
        C.without_preferred_magnitude(tables, ids),
        [cells.get(e, ()) for e in ids],
    )
    return magnitudes, rows


@cite("aki2002")
def double_couple_tensor(
    strike: float, dip: float, rake: float, m0: float
) -> np.ndarray:
    """
    Moment tensor of a double couple.

    `decompose_moment_tensor()` finds the planes of a tensor again.

    Parameters
    ----------
    strike, dip, rake : float
        The fault plane (degrees, Aki & Richards' convention).
    m0 : float
        The seismic moment (N·m; `seismic_moment()` has that of a magnitude).

    Returns
    -------
    numpy.ndarray
        The 6 elements ``(m_rr, m_tt, m_pp, m_rt, m_rp, m_tp)`` in N·m,
        QuakeML's order with r up, t south, p east
        ([Conventions](../about/conventions.qmd)), as `seis.greens.source()`
        takes them.

    Notes
    -----
    Aki & Richards (2002, box 4.4).

    Examples
    --------
    ```python
    from seis import greens, source

    tensor = source.double_couple_tensor(30.0, 60.0, 90.0, 1e15)
    src = greens.source(35.0, -117.0, 8000.0, "2020-01-01", moment_tensor=tensor)
    ```
    """
    return tensor_from_planes(strike, dip, rake, m0)
