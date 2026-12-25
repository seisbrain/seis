"""
Earthquake source parameters and magnitudes: displacement spectra, fits of a
source model, event averages, peak ground motion and local magnitudes, in SI
units. docs/about/source.qmd has each formula and difference from SourceSpec.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from itertools import product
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
from seis.core._checks import (
    code_text,
    each,
    floats,
    in_order,
    not_negative,
    positive,
    require_columns,
)
from seis.core._mechanism import tensor_from_planes
from seis.core._params import Defaults, check_settings, compiled_names, takes_settings
from seis.core.velocity import _check_density, _checked_1d, velocity_at
from seis.source import _catalog as C
from seis.warnings import (
    FitFailedWarning,
    MissingWaveformWarning,
    ResponseWarning,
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

_DEFAULTS = {**_src.SPECTRA_DEFAULTS, **_src.FIT_SPECTRA_DEFAULTS}
SETTINGS = Defaults(
    {
        name: _DEFAULTS[name]
        for name in (
            "noise_pre_time",
            "taper_halfwidth",
            "spectral_smooth_width_decades",
            "geom_spread_model",
            "geom_spread_n_exponent",
            "geom_spread_cutoff_distance",
            "weighting",
        )
    }
)
"""
The ``settings`` of `spectra()` and `fit_spectra()` and their defaults, under
SourceSpec's own names, lengths in m and times in s. Their docstrings say what
each one does.
"""

#: The settings of `spectra()`, and of `fit_spectra()`.
_SPECTRA = SETTINGS.part(k for k in SETTINGS if k in _src.SPECTRA_DEFAULTS)
_FIT = SETTINGS.part(k for k in SETTINGS if k not in _SPECTRA)

STATUS = MappingProxyType(dict(_src.FIT_STATUS))
"""
What the ``status`` of a fit of `fit_spectra()` means: 0 is a fit that counts in
the averages.
"""
ENERGY_STATUS = MappingProxyType(dict(_src.ENERGY_STATUS))
"""What the ``energy_status`` of a fit of `fit_spectra()` means: 0 has an energy."""

#: What to do about samples that are no ground motion.
_REMOVE = "remove the instrument response (remove_response(output=...))"

#: Seconds after which the start of a record no longer rings in its simulated
#: Wood-Anderson record (its natural period is 0.8 s).
_WA_EDGE = 1.0

#: The fitted parameters that have uncertainties.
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
#: The two sides of an uncertainty.
_ENDS = ("lower", "upper")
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


def _n_iqr(n_iqr: float) -> float | None:
    """The outlier limit of the Rust summaries: None (keep all) for inf."""
    if not n_iqr >= 0:
        raise ValueError(f"n_iqr: must not be negative, got {n_iqr!r}")
    return None if n_iqr == np.inf else float(n_iqr)


def _broadcast(values) -> tuple[tuple[int, ...], list[np.ndarray]]:
    """The broadcast shape of ``values`` and each value broadcast to it,
    flattened; too many values are refused before any is materialized."""
    shape = np.broadcast_shapes(*(v.shape for v in values))
    size = math.prod(shape)
    if size > (most := _src.LIMITS["max_rows"]):
        raise ValueError(f"the inputs broadcast to {size} values, more than {most}")
    return shape, [
        np.ascontiguousarray(np.broadcast_to(v, shape).ravel()) for v in values
    ]


def _elementwise(function, *arrays):
    """``function`` of float64 arrays of one shape, of that shape (a float
    for scalars)."""
    shape, flat = _broadcast([np.asarray(a, dtype=np.float64) for a in arrays])
    out = np.asarray(function(*flat)).reshape(shape)
    return float(out) if out.ndim == 0 else out


def clipped_traces(
    waveforms, *, clip_samples: int = 10, full_scale: float | None = None
) -> pd.DataFrame:
    """
    Find clipped records, by their flat tops: samples at the largest or at the
    smallest value of the channel.

    Parameters
    ----------
    waveforms : Patch, Spool or obspy.Stream
        The raw counts: removing the response bends the flat tops. Anything that
        `seis.spool()` reads; records of another gain in a separate call.
    clip_samples : int, default 10
        How many samples at full scale make a record clipped; 0 marks none.
    full_scale : float, optional
        The absolute value (counts) from which on samples are at full scale too,
        for records with noise on top of the flat parts, or stuck near it.

    Returns
    -------
    pandas.DataFrame
        One row per channel of each patch, or stretch between gaps: ``network``,
        ``station``, ``location``, ``channel``, ``time_min``, ``patch`` (its place
        in ``seis.spool(waveforms)``, from 0), ``flat_samples``, the samples at the
        largest value or at the smallest, whichever is more, and ``clipped``.

    Examples
    --------
    ```python
    from seis import examples, source

    data = examples.make_source(n_events=1, n_stations=2)
    table = source.clipped_traces(data.waveforms)  # a row for each channel
    print(table["clipped"].sum(), "of", len(table), "clipped")  # 0 of 6 clipped
    ```

    More in the [guide](../user-guide/source.qmd#clipped).
    """
    n = clip_samples
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 0:
        raise ValueError(f"clip_samples: must be an integer of at least 0, got {n!r}")
    full = np.inf if full_scale is None else positive("full_scale", full_scale)
    lanes = _lanes.given_lanes(waveforms)
    flat = np.zeros(len(lanes), dtype=np.int64)
    for channel in lanes.by_channel:
        finite = [x[np.isfinite(x)] for x in map(lanes.samples, channel)]
        top = max((float(x.max()) for x in finite if len(x)), default=0.0)
        bottom = min((float(x.min()) for x in finite if len(x)), default=0.0)
        if top == bottom:  # dead, or without a sample
            top, bottom = np.inf, -np.inf
        for k, x in zip(channel, finite, strict=True):
            high, low = x >= min(top, full), x <= max(bottom, -full)
            flat[k] = max(high.sum(), low.sum())
    return pd.DataFrame(
        {
            **{c: pd.array(v, dtype="str") for c, v in lanes.codes().items()},
            "time_min": pd.to_datetime(lanes.start, unit="ns"),
            "patch": lanes.patch,
            "flat_samples": flat,
            "clipped": (n > 0) & (flat >= n),
        }
    )


# -------------------------------------------------------------- conversions


@cite(*_CITE_MOMENT)
def moment_magnitude(m0):
    """
    Moment magnitude of seismic moments (IASPEI, 2013).

    Parameters
    ----------
    m0 : float or array_like
        Seismic moments (N·m).

    Returns
    -------
    float or numpy.ndarray
        The moment magnitudes, 2/3 (log10 M0 - 9.1); NaN for moments that are
        not positive.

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
    Seismic moment of moment magnitudes, the inverse of `moment_magnitude()`.

    Parameters
    ----------
    mw : float or array_like
        Moment magnitudes.

    Returns
    -------
    float or numpy.ndarray
        The seismic moments (N·m).

    Examples
    --------
    >>> from seis import source
    >>> f"{source.seismic_moment(3.0):.3g}"
    '3.98e+13'
    """
    return _elementwise(_src.seismic_moment, mw)


@cite(*_CITE_ENERGY_MAGNITUDE)
def energy_magnitude(energy):
    """
    Energy magnitude of radiated energies (Choy & Boatwright, 1995).

    Parameters
    ----------
    energy : float or array_like
        Radiated energies (J).

    Returns
    -------
    float or numpy.ndarray
        The energy magnitudes, 2/3 (log10 E - 4.4); NaN for energies that are
        not positive.

    Examples
    --------
    >>> from seis import source
    >>> round(source.energy_magnitude(1.0e9), 3)
    3.067
    """
    return _elementwise(_src.energy_magnitude, energy)


@cite(*_CITE_SPECTRUM)
def source_spectrum(frequency, mw, fc, t_star, *, n: float = 2.0, gamma: float = 1.0):
    """
    The source spectrum with whole-path attenuation, in units of moment
    magnitude, as `fit_spectra()` fits it.

    Parameters
    ----------
    frequency : float or array_like
        Frequencies (Hz).
    mw : float or array_like
        Moment magnitude, the level at low frequencies.
    fc : float or array_like
        Corner frequency (Hz).
    t_star : float or array_like
        Attenuation time t* (s), 0 for none.
    n : float, default 2.0
        The moment falls as f^-n above the corner.
    gamma : float, default 1.0
        Sharpness of the corner: 1 is Brune's (1970), 2 Boatwright's (1980).

    Returns
    -------
    float or numpy.ndarray
        The spectrum in magnitude units, of the broadcast shape.

    Examples
    --------
    >>> from seis import source
    >>> brune = source.source_spectrum(5.0, 3.0, 5.0, 0.0)
    >>> boatwright = source.source_spectrum(5.0, 3.0, 5.0, 0.0, gamma=2.0)
    >>> round(3.0 - brune, 4), round(3.0 - boatwright, 4)  # at the corner
    (0.2007, 0.1003)

    More in the [guide](../user-guide/source.qmd#spectral-shape).
    """
    return _elementwise(
        lambda *a: _src.source_magnitude(*a, n=n, gamma=gamma),
        *(frequency, mw, fc, t_star),
    )


@cite("aki2002")
def radiation_pattern(strike, dip, rake, takeoff_angle, azimuth) -> pd.DataFrame:
    """
    Absolute radiation pattern of a double couple, in the far field (Aki &
    Richards, 2002).

    Parameters
    ----------
    strike, dip, rake : float or array_like
        Nodal plane (degrees).
    takeoff_angle : float or array_like
        Take-off angle from downward vertical (degrees).
    azimuth : float or array_like
        Azimuth from the source to the station (degrees).

    Returns
    -------
    pandas.DataFrame
        One row per element: ``p``, ``sv``, ``sh`` and ``s``, the root of the
        summed squares of the last two.

    Examples
    --------
    >>> from seis import source
    >>> strike_slip = source.radiation_pattern(0.0, 90.0, 0.0, 90.0, 45.0)
    >>> round(strike_slip["p"][0], 3)
    1.0
    """
    _, flat = _broadcast(
        [
            np.atleast_1d(np.asarray(a, dtype=np.float64))
            for a in (strike, dip, rake, takeoff_angle, azimuth)
        ]
    )
    return pd.DataFrame(_src.radiation_pattern(*flat))


@cite("kagan1991")
def kagan_angle(strike_1, dip_1, rake_1, strike_2, dip_2, rake_2):
    """
    Kagan angles between focal mechanisms: the smallest rotation that takes one
    double couple to the other (Kagan, 1991).

    Parameters
    ----------
    strike_1, dip_1, rake_1 : float or array_like
        Either nodal plane of the first mechanisms (degrees).
    strike_2, dip_2, rake_2 : float or array_like
        Either nodal plane of the second mechanisms (degrees).

    Returns
    -------
    float or numpy.ndarray
        The angles (degrees, 0 to 120), of the broadcast shape; NaN where an
        input is not finite.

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


@cite("silver1982", "vavrycuk2015", "aki2002", *_CITE_MOMENT)
def decompose_moment_tensor(moment_tensor) -> pd.DataFrame:
    """
    Decompose moment tensors into their isotropic, CLVD and double-couple
    parts (Vavryčuk, 2015), with their nodal planes and principal axes.

    Parameters
    ----------
    moment_tensor : array_like or pandas.DataFrame
        Shape (6,) or (..., 6): ``(m_rr, m_tt, m_pp, m_rt, m_rp, m_tp)`` in N·m,
        with r up, t south, p east ([Conventions](../about/conventions.qmd)). A
        table is read by these names of its columns, in any order.

    Returns
    -------
    pandas.DataFrame
        One row per tensor, in the columns of the focal-mechanism table:
        ``scalar_moment`` (N·m) and ``moment_magnitude``; ``iso`` and ``clvd``, with
        their signs, and ``double_couple``, whose absolute values sum to 1; the
        nodal planes ``strike_1``, ``dip_1``, ``rake_1``, ``strike_2``, ``dip_2``,
        ``rake_2`` and the axes ``t_azimuth``, ``t_plunge`` (degrees, down),
        ``t_length`` (N·m), ``p_*``, ``n_*`` of the best double couple. NaN for a
        tensor that is zero or not finite.

    Examples
    --------
    ```python
    from seis import source

    # A left-lateral strike-slip of 1e15 N·m on a vertical fault striking north.
    parts = source.decompose_moment_tensor([0.0, 0.0, 0.0, 0.0, 0.0, -1e15])
    print(parts[["scalar_moment", "double_couple", "strike_1", "dip_1", "rake_1"]])
    ```

    More in [About source parameters](../about/source.qmd#moment-tensors).
    """
    if isinstance(moment_tensor, pd.DataFrame):
        names = ["m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp"]
        require_columns(moment_tensor, names, "moment_tensor")
        moment_tensor = np.column_stack([floats(moment_tensor[n], n) for n in names])
    m = np.asarray(moment_tensor, dtype=np.float64)
    if m.ndim == 0 or m.shape[-1] != 6:
        raise ValueError(
            "moment_tensor must have a last dimension of 6 (m_rr, m_tt, m_pp, "
            f"m_rt, m_rp, m_tp), not shape {m.shape}"
        )
    rows = np.ascontiguousarray(m.reshape(-1, 6))
    return pd.DataFrame(_src.decompose_moment_tensors(rows))


@cite(*_CITE_LOCAL)
def local_magnitude(
    amplitude, distance, *, distance_correction: str = "hutton_boore_1987"
):
    """
    Local magnitude of peak Wood-Anderson amplitudes.

    Parameters
    ----------
    amplitude : float or array_like
        Peak (zero-to-peak) Wood-Anderson displacement (m), as `wood_anderson()`
        gives it, at a static magnification of 2080.
    distance : float or array_like
        Hypocentral distance (m).
    distance_correction : str, default "hutton_boore_1987"
        That curve is of southern California; ``"bakun_joyner_1984"`` is of
        central California, and ``"iaspei_2013"`` the IASPEI standard, within
        0.001 of the default.

    Returns
    -------
    float or numpy.ndarray
        The local magnitudes; NaN where the amplitude or the distance is not
        positive.

    Examples
    --------
    >>> from seis import source
    >>> round(source.local_magnitude(1e-3, 100_000.0), 3)  # 1 mm at 100 km
    3.0

    More in the [guide](../user-guide/source.qmd#local-magnitude).
    """
    return _elementwise(
        lambda a, d: _src.local_magnitude(
            a, d, distance_correction=distance_correction
        ),
        *(amplitude, distance),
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
        found, without = lanes.covering(positions, pick, (min(w), max(w)))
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
@compiled_names(freqmin="frequency_min", freqmax="frequency_max")
@takes_settings(_SPECTRA)
def spectra(
    catalog,
    waveforms,
    *,
    phase: str = "S",
    window_length: float = 5.0,
    pre: float = 1.0,
    frequency_min: float = 0.5,
    frequency_max: float = 30.0,
    quantity: str = "velocity",
    settings: Mapping | None = None,
) -> Patch:
    """
    Signal and noise displacement spectra of the picked phase at every
    station, as SourceSpec computes them, for `fit_spectra()`.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Events with picks. One without a pick of ``phase`` is left out with a
        warning.
    waveforms : Patch, Spool or obspy.Stream
        Ground motion, the response removed with corners outside ``frequency_min`` to
        ``frequency_max``: anything that `seis.spool()` reads. Select the components to
        combine first.
    phase : str, default "S"
        ``"S"`` or ``"P"``.
    window_length : float, default 5.0
        Length of the window (s), several times 1/fc. A P window ends at the S
        pick.
    pre : float, default 1.0
        Start of the window (s before the pick), for S at most half of S - P.
    frequency_min, frequency_max : float, default 0.5 and 30.0
        Frequency band (Hz). A record is used up to 0.8 of its Nyquist frequency at
        most. One that ObsPy decimated needs a ``frequency_max`` of 0.6 of it.
    quantity : str, default "velocity"
        What the samples are: ``"displacement"`` (m), ``"velocity"`` (m/s) or
        ``"acceleration"`` (m/s²).
    settings : dict, optional
        SourceSpec's other parameters by its own names, only those you change:

        - ``noise_pre_time``, default 6: Start of the noise window (s before the P
          pick). It is as long as that of the signal and ends no later than the P
          window starts, so a value below the length of the window plus ``pre``
          changes nothing. Without a P pick it ends at the origin time.
        - ``taper_halfwidth``, default 0.05: Part of each window that is tapered at
          each end.
        - ``spectral_smooth_width_decades``, default 0.2: Width of the smoothing
          (decades of frequency); the frequencies are a fifth of it apart.

    Returns
    -------
    Patch
        The amplitude of the signal (m·s) by ``spectrum`` and ``frequency`` (Hz),
        NaN outside a spectrum's band, with the coordinates ``noise`` (m·s) and
        ``weight`` along both. Along ``spectrum`` are its ``event_id``,
        ``network``, ``station``, ``location``, ``channel``, ``snr``, ``n_samples``,
        ``pick_time``, the bounds of its windows, and ``combined``: true for the
        root of the summed squares of the channels of an instrument, which is
        what `fit_spectra()` fits.

    Examples
    --------
    >>> from seis import examples, source
    >>> data = examples.make_source(n_events=1, n_stations=4)
    >>> spec = source.spectra(data.catalog, data.waveforms)
    >>> int(spec.get_array("combined").sum())
    4

    More in the [guide](../user-guide/source.qmd#example).
    """
    given = check_settings(settings, _SPECTRA)
    if phase not in ("P", "S"):
        raise ValueError(f"phase: must be 'P' or 'S', got {phase!r}")
    window_length = positive("window_length", window_length)
    pre = not_negative("pre", pre)
    noise_pre = given.pop("noise_pre_time", SETTINGS["noise_pre_time"])
    noise_pre = not_negative("noise_pre_time", noise_pre)
    params = dict(
        freqmin=frequency_min, freqmax=frequency_max, quantity=quantity, **given
    )
    _src.check_spectra_params(**params)
    tables = T.given_tables(catalog)
    lanes = _lanes.lanes(waveforms)
    rows = _spectra_rows(tables, lanes, phase, window_length, pre, noise_pre)
    used = [r["lane"] for r in rows]
    lanes.check_codes(used)
    _check_quantity(lanes, used, quantity)
    _check_band(lanes, used, frequency_min, frequency_max)
    rel = np.array([r["relative"] for r in rows], dtype=np.float64).reshape(-1, 4)
    lanes, lane = lanes.used([r["lane"] for r in rows])
    out = _src.spectra(
        lanes.data,
        lanes.rate,
        lane,
        *(np.ascontiguousarray(column) for column in rel.T),
        np.array([r["group"] for r in rows], dtype=np.int64),
        **params,
    )
    return _spectra_patch(rows, out, phase)


def _check_quantity(lanes: _lanes.Lanes, used, quantity: str) -> None:
    """Refuse lanes in other units than those of ``quantity``."""
    advice = f'give the quantity of the samples (now quantity="{quantity}"), {_REMOVE}'
    lanes.check_units(used, (_lanes.MOTION[quantity],), advice)


def _check_band(
    lanes: _lanes.Lanes, used, frequency_min: float, frequency_max: float
) -> None:
    """The `ResponseWarning` about the lanes whose ``pre_filt``
    (`seis.Patch.remove_response()`) passes less than the band."""
    outside = []
    for k in used:
        top = min(frequency_max, _src.NYQUIST_SHARE * lanes.rate[k] / 2)
        corners = lanes.stated(k, "pre_filt")
        if corners and not (corners[1] <= frequency_min and top <= corners[2]):
            outside.append(f"{lanes.ids[k]} ({corners[1]:g} to {corners[2]:g} Hz)")
    _warn.warn_events(
        ResponseWarning,
        f"with the response removed in less than the band of the spectra "
        f"({frequency_min:g} to {frequency_max:g} Hz), so that a fit takes pre_filt "
        "for the source: give frequency_min and frequency_max within its second and "
        "third corner, or wider corners",
        outside,
        noun="channel(s)",
    )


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
        MissingWaveformWarning,
        "have no spectrum",
        [
            f"{m['event_id']}:{m['network']}.{m['station']}.{m['location']}."
            f"{m['channel']} ({_src.SPECTRUM_STATUS[s]})"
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
    codes = {k: pd.Series(spectra.get_array(k), dtype="str") for k in _SPECTRUM_CODES}
    table = pd.DataFrame({k: codes.get(k, spectra.get_array(k)) for k in labels})
    table["position"] = np.arange(len(table))
    # (a patch without spectra does not keep the types of its labels)
    table["pick_time"] = table["pick_time"].astype("datetime64[ns]")
    combined = spectra.get_array("combined").astype(bool)
    return table[combined].reset_index(drop=True)


@cite(*_CITE_FIT)
@compiled_names(t_star=("t_star_min", "t_star_max"), fc=("fc_min", "fc_max"))
@takes_settings(_FIT)
def fit_spectra(
    catalog,
    stations,
    velocity_model,
    spectra: Patch,
    *,
    t_star_min: float = 0.001,
    t_star_max: float = 0.25,
    fc_min: float | None = None,
    fc_max: float | None = None,
    n: float = 2.0,
    gamma: float = 1.0,
    density: float | None = None,
    free_surface: float = 2.0,
    radiation: float | None = None,
    radius_constant: float | None = None,
    settings: Mapping | None = None,
) -> pd.DataFrame:
    """
    Fit a source spectrum with whole-path attenuation, Brune's by default, to
    each combined spectrum, and derive its source parameters, as SourceSpec does.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        The events of ``spectra``, with origins.
    stations : path, Inventory or pandas.DataFrame
        Station coordinates. A station without them is left out with a warning.
    velocity_model : pandas.DataFrame, str or PathLike
        A 1D model (`seis.core.velocity.layered_model()`), or the path of a file
        of one, for the velocities and the density at the source and below each
        station.
    spectra : Patch
        The result of `spectra()`, or a selection of it.
    t_star_min, t_star_max : float, default 0.001 and 0.25
        Lowest and highest attenuation time t* (s). Two equal values fix it.
    fc_min, fc_max : float, optional
        Lowest and highest corner frequency (Hz), both or neither. Two equal
        values fix it. Without them, a decade below and above SourceSpec's
        starting value.
    n, gamma : float, default 2.0 and 1.0
        Fall-off and sharpness of the corner of the spectrum
        (`source_spectrum()`): Brune's.
    density : float, optional
        Density (kg/m³) for a velocity model without one: 2500 by default.
    free_surface : float, default 2.0
        Amplification by the free surface.
    radiation : float, optional
        Average radiation pattern of the phase: 0.62 for S and 0.52 for P by
        default.
    radius_constant : float, optional
        k of the source radius k β / fc: 0.3724 for S (Brune, 1970) and 0.38 for
        P (Kaneko & Shearer, 2014) by default.
    settings : dict, optional
        SourceSpec's other parameters by its own names, only those you change:

        - ``geom_spread_model``, default "r_power_n": Geometric spreading:
          ``"r_power_n"`` is the hypocentral distance to the power of n;
          ``"boatwright"`` is that of Boatwright and others (2002).
        - ``geom_spread_n_exponent``, default 1: n of ``"r_power_n"``.
        - ``geom_spread_cutoff_distance``, default 50000: Distance (m) up to which
          ``"boatwright"`` is that of body waves.
        - ``weighting``, default "noise": ``"noise"`` takes the weights of the
          spectra, ``"no_weight"`` the same for all frequencies.

    Returns
    -------
    pandas.DataFrame
        One row per combined spectrum: ``event_id``, ``network``, ``station``,
        ``location``, ``channel``, ``snr``, ``phase``, ``distance`` (m), ``azimuth``
        (degrees), ``travel_time`` (s), the ``n`` and ``gamma`` given, ``status``
        (`STATUS`: 0 counts in the averages), ``n_frequencies``, ``misfit`` (magnitude
        units), ``spectral_level`` (m·s, that of the fitted displacement spectrum at low
        frequencies), ``energy`` (J), ``energy_status`` (`ENERGY_STATUS`) and ``me``;
        and ``mw``, ``fc`` (Hz), ``t_star`` (s), ``m0`` (N·m), ``radius`` (m),
        ``stress_drop`` (Pa), ``quality_factor`` and ``apparent_stress`` (Pa), each with
        its ``<name>_lower_uncertainty`` and ``<name>_upper_uncertainty`` (NaN for a
        fixed one): the formal errors of the least squares, which weight the averages.
        In made-up fits the values scatter 2 to 5 times as much. With ``"boatwright"``
        spreading, which changes with the frequency below 0.25 Hz, the
        ``spectral_level`` is for the spectrum from there on. A
        `FitFailedWarning` names the fits that failed.

    Examples
    --------
    >>> from seis import examples, source
    >>> data = examples.make_source(n_events=1, n_stations=4, mw=3.0)
    >>> spec = source.spectra(data.catalog, data.waveforms)
    >>> fits = source.fit_spectra(data.catalog, data.inventory, data.model, spec)
    >>> bool(abs(fits.mw.median() - 3.0) < 0.05)
    True

    More in the [guide](../user-guide/source.qmd#quality-control).
    """
    settings = check_settings(settings, _FIT)
    spreading = settings.get("geom_spread_model", SETTINGS["geom_spread_model"])
    other = "n_exponent" if spreading == "boatwright" else "cutoff_distance"
    given = f"geom_spread_model={spreading!r}"
    fc = None
    if not (fc_min is None and fc_max is None):
        if fc_min is None or fc_max is None:
            raise ValueError("fc_min and fc_max: must both be given, or neither")
        ends = positive("fc_min", fc_min), positive("fc_max", fc_max)
        fc = in_order("fc", *ends, equal=True)
    low = not_negative("t_star_min", t_star_min)
    params = dict(
        t_star=in_order("t_star", low, t_star_max, equal=True),
        fc=fc,
        n=n,
        gamma=gamma,
        free_surface=free_surface,
        radiation=radiation,
        radius_constant=radius_constant,
        **check_settings(settings, _FIT, (f"geom_spread_{other}",), given),
    )
    _src.check_fit_params(**params)
    rows = _fit_rows(spectra)
    phase = spectra.attrs["phase"]
    model = _checked_1d(
        velocity_model, "seis.source", "use a 1D model of the source region"
    )
    if "density" not in model:
        rho = positive("density", _src.DENSITY if density is None else density)
        _check_density(np.array(rho))
        model["density"] = rho
    elif density is not None:
        raise ValueError("density: the velocity model has a density, which is used")
    tables = T.to_tables(catalog)
    refs = C.origins(tables)
    geo = C.geometry(rows, refs, stations)
    rows = rows[geo.keep].reset_index(drop=True)
    if not len(spectra.get_array("combined")):
        _warn.if_none((), "spectra: there are none", MissingWaveformWarning)
    elif rows.empty:
        raise ValueError(
            "spectra: no combined spectrum is of an event of the catalog at a "
            "station with coordinates"
        )
    pick_ns = rows["pick_time"].to_numpy().astype("datetime64[ns]").view(np.int64)
    pos = rows["position"].to_numpy()

    def block(values, dims):
        values = values if dims == _SPECTRA_DIMS else values.T
        return np.ascontiguousarray(values[pos], dtype=np.float64)

    def density_at(depth):
        layer = np.searchsorted(model["depth"], depth, side="right") - 1
        return model["density"].to_numpy()[np.maximum(layer, 0)]

    out = _src.fit_spectra(
        np.ascontiguousarray(spectra.get_array("frequency"), dtype=np.float64),
        block(spectra.data, spectra.dims),
        *(
            block(spectra.get_array(k), spectra.coords.dim_map[k])
            for k in ("noise", "weight")
        ),
        geo.distance,
        (pick_ns - geo.origin_ns) / C.NS,
        density_at(geo.depth),
        velocity_at(model, geo.depth, phase),
        velocity_at(model, geo.depth, "S"),
        density_at(-geo.elevation),
        velocity_at(model, -geo.elevation, phase),
        phase=phase,
        **params,
    )
    table = rows.drop(columns=["position", "pick_time"]).assign(
        phase=phase,
        distance=geo.distance,
        azimuth=geo.azimuth,
        travel_time=(pick_ns - geo.origin_ns) / C.NS,
        n=float(n),
        gamma=float(gamma),
    )
    table = pd.concat([table, pd.DataFrame(out)], axis=1)

    failed = table[table["status"] != 0]
    _warn.warn_events(
        FitFailedWarning,
        "have no usable fit",
        [
            f"{r.event_id}:{r.network}.{r.station}.{r.location}.{r.channel} "
            f"({STATUS[r.status]})"
            for r in cast(Iterable[Any], failed.itertuples())
        ],
        noun="spectra",
    )
    return table


# ----------------------------------------------------------------- averages


@cite("satriano2024sourcespec", *_CITE_ENERGY_MAGNITUDE)
def source_parameters(fits: pd.DataFrame, *, n_iqr: float = 1.5) -> pd.DataFrame:
    """
    The source parameters of each event: the weighted averages of its fits, as
    SourceSpec's.

    Parameters
    ----------
    fits : pandas.DataFrame
        The table of `fit_spectra()`. Those with a status other than 0 are not
        averaged; leave out rows of the table for a stricter choice.
    n_iqr : float, default 1.5
        Values farther than this many interquartile ranges from the quartiles are
        left out, for each parameter on its own; ``numpy.inf`` keeps all.

    Returns
    -------
    pandas.DataFrame
        One row per event with a fit: ``event_id``; ``n_stations``; ``fc_snr``, the
        median signal-to-noise ratio of the fits averaged for fc; and ``mw``,
        ``m0`` (N·m), ``fc`` (Hz), ``t_star`` (s), ``radius`` (m), ``stress_drop``
        (Pa), ``quality_factor``, ``energy`` (J), ``apparent_stress`` (Pa) and
        ``me``, each with its ``<name>_lower_uncertainty`` and
        ``<name>_upper_uncertainty``, the spread between the stations (NaN from
        one), and ``<name>_count``, the fits averaged. ``mw_stations``,
        ``energy_stations`` and ``me_stations`` are the stations of these.

    Examples
    --------
    >>> from seis import examples, source
    >>> data = examples.make_source(n_events=1, n_stations=6, mw=3.0)
    >>> spec = source.spectra(data.catalog, data.waveforms)
    >>> fits = source.fit_spectra(data.catalog, data.inventory, data.model, spec)
    >>> round(source.source_parameters(fits)["mw"][0], 1)
    3.0

    More in the [guide](../user-guide/source.qmd#quality-control).
    """
    good, out, weights = _averages(fits, _n_iqr(n_iqr))
    _warn.if_none(fits, "fits: there are none", FitFailedWarning)
    if len(fits) and out.empty:
        raise ValueError("fits: none has status 0 (seis.source.STATUS)")
    snr = pd.Series(floats(good["snr"], "fits.snr")).where(weights["fc"] > 0)
    snr = snr.groupby(pd.factorize(good["event_id"])[0]).median()
    out.insert(2, "fc_snr", snr.to_numpy())
    return out


#: The parameters whose upper bound a fit may lack, where an interval of t* or fc
#: reaches 0. Such a fit is not averaged, so it is no measure of the outliers.
_UNBOUNDED = ("quality_factor", "radius")


def _averages(fits: pd.DataFrame, k: float | None):
    """
    The good fits of ``fits`` (status 0) in event order; the table of
    `source_parameters()` without its ``fc_snr``; and each good fit's weight in
    its event's average of each parameter.
    """
    required = [*_SPECTRUM_CODES, "snr", "status", "energy", "me", *_BOUNDED]
    required += [f"{name}_{end}_uncertainty" for name in _BOUNDED for end in _ENDS]
    require_columns(fits, required, "fits")
    # (A CSV has NaN for an empty code, and numbers for ids that look like them.)
    good = fits.assign(**{c: code_text(fits[c], f"fits.{c}") for c in _SPECTRUM_CODES})
    failed = fits["status"].to_numpy() != 0
    named = failed | (good["event_id"] != "")
    each("fits.event_id", fits["event_id"], named, "must name an event")
    good = good[~failed]
    order = np.argsort(pd.factorize(good["event_id"])[0], kind="stable")
    good = good.iloc[order].reset_index(drop=True)
    codes, events = pd.factorize(good["event_id"])
    offsets = np.concatenate(
        [[0], np.cumsum(np.bincount(codes, minlength=len(events)))]
    )
    out = pd.DataFrame({"event_id": np.asarray(events, dtype=object).astype(str)})
    station = (good["network"] + "." + good["station"]).to_numpy()

    def distinct(values, used):
        """How many ``values`` each event has among the ``used`` fits."""
        counts = pd.Series(values[used]).groupby(codes[used]).nunique()
        return counts.reindex(range(len(events)), fill_value=0).to_numpy()

    out["n_stations"] = distinct(station, np.ones(len(good), dtype=bool))
    weights = {}
    for name, log in _AVERAGED:
        value = np.ascontiguousarray(floats(good[name], f"fits.{name}"))
        if name in _BOUNDED:
            keys = [f"{name}_{end}_uncertainty" for end in _ENDS]
            errors = [np.ascontiguousarray(floats(good[k], f"fits.{k}")) for k in keys]
        else:
            errors = [np.full(len(good), np.nan)] * 2
        if name in _UNBOUNDED:
            value = np.where(errors[1] == np.inf, np.nan, value)
        s = _src.summarize(
            value, *errors, offsets.astype(np.int64), logarithmic=log, n_iqr=k
        )
        # (Two instruments of one station say nothing of the spread of stations,
        # nor do values that were fixed.)
        used = s["weight"] > 0
        spread = (distinct(station, used) > 1) & (distinct(value, used) > 1)
        out[name] = s["value"]
        for end in _ENDS:
            out[f"{name}_{end}_uncertainty"] = np.where(spread, s[end], np.nan)
        out[f"{name}_count"] = s["n"]
        weights[name] = s["weight"]
        if name in ("mw", "energy"):
            out[f"{name}_stations"] = distinct(station, used)
    er = out["energy"].to_numpy()
    me = energy_magnitude(er)
    out["me"] = me
    lower, upper = (out[f"energy_{end}_uncertainty"].to_numpy() for end in _ENDS)
    out["me_lower_uncertainty"] = me - energy_magnitude(er - lower)
    out["me_upper_uncertainty"] = energy_magnitude(er + upper) - me
    out["me_count"] = out["energy_count"]
    out["me_stations"] = out["energy_stations"]
    return good, out, weights


@cite("satriano2024sourcespec", *_CITE_MOMENT, *_CITE_ENERGY_MAGNITUDE)
def spectral_magnitudes(catalog, fits: pd.DataFrame, *, n_iqr: float = 1.5):
    """
    Add the moment and energy magnitudes of `source_parameters()`, with their
    station magnitudes, to the events.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        The events.
    fits : pandas.DataFrame
        The table of `fit_spectra()`. To leave out events, leave out their fits.
    n_iqr : float, default 1.5
        The limit of the outliers, as in `source_parameters()`.

    Returns
    -------
    Catalog or EventTables
        The catalog, of the kind given. Each event has an ``Mw``, its preferred
        magnitude if it had none, with a comment that has fc, the stress drop, the
        energy, t* and the radius; and an ``Me`` where its energy is known. Each
        fit is a station magnitude, with its weight (0 for an outlier) and
        residual. A `FitFailedWarning` names the events without a magnitude.

    Examples
    --------
    >>> from seis import examples, source
    >>> data = examples.make_source(n_events=1, n_stations=6, mw=3.0)
    >>> spec = source.spectra(data.catalog, data.waveforms)
    >>> fits = source.fit_spectra(data.catalog, data.inventory, data.model, spec)
    >>> cat = source.spectral_magnitudes(data.catalog, fits)
    >>> list(cat.magnitudes["magnitude_type"])
    ['Mw', 'Me']

    More in the [guide](../user-guide/source.qmd#example).
    """
    good, par, weights = _averages(fits, _n_iqr(n_iqr))
    tables = T.given_tables(catalog)
    refs = C.origins(tables)
    par = par[par["event_id"].isin(refs.index)]
    has = np.isfinite(par["mw"].to_numpy(dtype=np.float64))
    lost = set(refs.index) - set(par.loc[has, "event_id"])
    _warn.warn_events(FitFailedWarning, "have no moment magnitude", sorted(lost))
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
        par["mw_lower_uncertainty"],
        par["mw_upper_uncertainty"],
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
        par["me_lower_uncertainty"][has_me],
        par["me_upper_uncertainty"][has_me],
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


def peak_ground_motion(waveforms) -> pd.DataFrame:
    """
    Peak ground motion: the largest absolute value of each channel, or of each
    stretch between gaps, in the units of the records.

    Parameters
    ----------
    waveforms : Patch, Spool or obspy.Stream
        Ground motion, the response removed: anything that `seis.spool()` reads.
        Displacement (m) gives PGD, velocity (m/s) PGV, acceleration (m/s²) PGA.

    Returns
    -------
    pandas.DataFrame
        ``network``, ``station``, ``location``, ``channel``, ``time_min``, ``patch``
        (the row's place in ``seis.spool(waveforms)``, from 0), ``peak`` and its
        ``time`` (NaT for none).

    Examples
    --------
    >>> import seis
    >>> from seis import source
    >>> x = [0.0, -2.0, 1.0]
    >>> patch = seis.Patch.from_timeseries(x, start="2024-01-01", step=0.01)
    >>> float(source.peak_ground_motion(patch).peak[0])
    2.0

    More in the [guide](../user-guide/source.qmd#peak-ground-motion).
    """
    lanes = _lanes.given_lanes(waveforms)
    lanes.check_units(range(len(lanes)), tuple(_lanes.MOTION.values()), _REMOVE)
    out = lanes.in_parts(lambda data, _: _src.peaks(data))
    return pd.DataFrame(
        {
            **{c: pd.array(v, dtype="str") for c, v in lanes.codes().items()},
            "time_min": lanes.start.view("datetime64[ns]"),
            "patch": lanes.patch,
            "peak": out["peak"],
            "time": lanes.times(out["index"]),
        }
    )


@cite("boore2006", "boore2010")
def horizontal_peaks(waveforms) -> pd.DataFrame:
    """
    Peak ground motion of the two horizontal components of each instrument
    together, as gmprocess defines it.

    Parameters
    ----------
    waveforms : Patch, Spool or obspy.Stream
        Ground motion of one unit, as for `peak_ground_motion()`. The components
        are the channels ending in N and E, else in 1 and 2, over the time that
        both cover.

    Returns
    -------
    pandas.DataFrame
        One row per instrument with both components: ``network``, ``station``,
        ``location``, ``channel`` (its first two letters), ``larger``, the larger
        of the two peaks; ``geometric_mean`` of the two; ``vector_sum``, the peak of
        the length of the vector; and ``rotd50`` and ``rotd100``, the median and the
        largest peak over all directions (Boore, 2010).

    Examples
    --------
    >>> from seis import examples, source
    >>> data = examples.make_source(n_events=1, n_stations=2)
    >>> len(source.horizontal_peaks(data.waveforms))
    2

    More in the [guide](../user-guide/source.qmd#peak-ground-motion).
    """
    lanes = _lanes.given_lanes(waveforms)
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
    if len(lanes) and not keys:
        raise ValueError(
            "no instrument has two horizontal components (channels ending in N and "
            "E, or 1 and 2) at the same time"
        )
    out = _src.horizontals(first, second)
    table = pd.DataFrame(keys, columns=list(lanes.codes()), dtype="str")
    for name, values in out.items():
        table[name] = values
    return table


# --------------------------------------------------------- local magnitude


@cite("uhrhammer1990", *OBSPY)
def wood_anderson(waveforms, *, quantity: str = "velocity"):
    """
    Simulate a Wood-Anderson seismometer: its displacement (m), at a static
    magnification of 2080, for `local_magnitudes()`.

    Parameters
    ----------
    waveforms : Patch, Spool or obspy.Stream
        Ground motion, the response removed and without a mean: anything that
        `seis.spool()` reads. Records of days take several times their memory:
        cut them into windows around the events first.
    quantity : str, default "velocity"
        What the samples are: ``"displacement"`` (m), ``"velocity"`` (m/s) or
        ``"acceleration"`` (m/s²).

    Returns
    -------
    Patch or Spool
        A patch for a patch, else a spool, with the coordinates given.

    Examples
    --------
    >>> from seis import examples, source
    >>> data = examples.make_source(n_events=1, n_stations=2)
    >>> source.wood_anderson(data.waveforms)[0].attrs["data_units"]
    'm'

    More in the [guide](../user-guide/source.qmd#local-magnitude).
    """
    _src.check_spectra_params(quantity=quantity)
    lanes = _lanes.given_lanes(waveforms)
    _check_quantity(lanes, range(len(lanes)), quantity)
    out = _src.wood_anderson(lanes.data, lanes.rate, quantity=quantity)
    return lanes.like(out, data_units="m", data_type="displacement")


def _first_noise(quiet, length: float):
    """The start of the noise window that ends at ``quiet`` (s from the first
    sample): it is as long as that of the peak, or shorter, after the edge."""
    return np.maximum(quiet - length, _WA_EDGE)


@cite(*_CITE_LOCAL, "uhrhammer1990", *OBSPY)
def local_magnitudes(
    catalog,
    stations,
    waveforms,
    *,
    distance_correction: str = "hutton_boore_1987",
    pre: float = 1.0,
    window_length: float = 15.0,
    min_snr: float = 2.0,
    n_iqr: float = 1.5,
):
    """
    Local magnitudes (ML) from the peak Wood-Anderson amplitudes of the
    horizontal channels after the S pick.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Events with picks.
    stations : path, Inventory or pandas.DataFrame
        Station coordinates. A station without them is left out with a warning.
    waveforms : Patch, Spool or obspy.Stream
        Wood-Anderson displacement (m), from `wood_anderson()`. Records without
        stated units, such as ObsPy's, are taken for it: check that they are.
    distance_correction : str, default "hutton_boore_1987"
        The curve, as of `local_magnitude()`.
    pre : float, default 1.0
        Start of the window (s before the S pick, or the P pick of a station
        without one).
    window_length : float, default 15.0
        Length of the window (s). From a P pick it must hold the S wave too.
    min_snr : float, default 2.0
        The least ratio of a channel's peak to that of the noise before P, 0 for
        no check. One that starts less than 2 s + ``pre`` before the P pick isn't
        checked.
    n_iqr : float, default 1.5
        Stations farther than this many interquartile ranges from the quartiles
        are left out; ``numpy.inf`` keeps all.

    Returns
    -------
    Catalog or EventTables
        The catalog, of the kind given. Each event has an ``ML``, its preferred
        magnitude if it had none: the mean of its stations, with their standard
        deviation as its uncertainty (none from one station). Each channel has an
        ``AML`` amplitude (m, zero to peak) with its ``snr``, and a station
        magnitude with its weight (0 for an outlier) and residual. Warnings name
        the channels that were left out and the events without a magnitude.

    Examples
    --------
    >>> from seis import examples, source
    >>> data = examples.make_source(n_events=1, n_stations=4)
    >>> wa = source.wood_anderson(data.waveforms)
    >>> cat = source.local_magnitudes(data.catalog, data.inventory, wa)
    >>> cat.magnitudes["magnitude_type"].iloc[0]
    'ML'

    More in the [guide](../user-guide/source.qmd#local-magnitude).
    """
    params = {"distance_correction": distance_correction}
    _src.check_local_params(**params)
    pre = not_negative("pre", pre)
    length = positive("window_length", window_length)
    min_snr = not_negative("min_snr", min_snr)
    k = _n_iqr(n_iqr)
    tables = T.given_tables(catalog)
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
        found, without = lanes.covering(horizontal, t_ns, (begin, finish))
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
    table = table.assign(distance=geo.distance, **out, snr=np.nan)
    known = np.flatnonzero(quiet - first >= _WA_EDGE)
    noise = measure(known, first[known], quiet[known])["amplitude"]
    noise = np.where(noise > 0, noise, np.nan)  # QuakeML has no infinite ratio
    table.loc[known, "snr"] = out["amplitude"][known] / noise
    failed = table[table["status"] != 0]
    _warn.warn_events(
        MissingWaveformWarning,
        "without a magnitude",
        [
            f"{r.network}.{r.station}.{r.location}.{r.channel} "
            f"({r.event_id}: {_src.LOCAL_STATUS[r.status]})"
            for r in cast(Iterable[Any], failed.itertuples())
        ],
        noun="channel(s)",
    )
    weak = (table["status"] == 0) & (table["snr"] < min_snr)
    _warn.warn_events(
        MissingWaveformWarning,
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
        snr=good["snr"].to_numpy(dtype=np.float64),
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
    return T.output_results(
        catalog,
        tables,
        {
            "amplitudes": amplitudes,
            "magnitudes": magnitudes,
            "events": C.station_magnitude_events(station_rows),
        },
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
    _warn.warn_events(FitFailedWarning, "have no local magnitude", lost)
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
            "magnitude": chan["ml"].to_numpy(dtype=np.float64),
            "magnitude_lower_uncertainty": np.nan,
            "magnitude_upper_uncertainty": np.nan,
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
    Moment tensor of a double couple (Aki & Richards, 2002).

    Parameters
    ----------
    strike, dip, rake : float
        The fault plane (degrees).
    m0 : float
        The seismic moment (N·m; `seismic_moment()` has that of a magnitude).

    Returns
    -------
    numpy.ndarray
        ``(m_rr, m_tt, m_pp, m_rt, m_rp, m_tp)`` in N·m, with r up, t south, p east
        ([Conventions](../about/conventions.qmd)), as `seis.greens.source()` and
        `decompose_moment_tensor()` take them.

    Examples
    --------
    ```python
    from seis import greens, source

    tensor = source.double_couple_tensor(30.0, 60.0, 90.0, 1e15)
    src = greens.source(35.0, -117.0, 8000.0, "2020-01-01", moment_tensor=tensor)
    ```
    """
    return tensor_from_planes(strike, dip, rake, m0)
