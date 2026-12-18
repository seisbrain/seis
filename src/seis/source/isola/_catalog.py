"""
Inputs of `seis.source.isola.moment_tensors()` from event tables, stations
and streams, and its result rows, all in SI base units.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import obspy
import pandas as pd

from seis.core import tables as T
from seis.core import warnings as aw
from seis.core._keys import obsplus_schema
from seis.core._uncertainty import ONE_SIGMA
from seis.core.geo import gps2dist_azimuth
from seis.core.proj import Projection
from seis.core.select import reference_origins
from seis.core.stations import StationLookup, split_positions
from seis.source.isola._warnings import (
    EventSkippedWarning,
)

#: The program name of new rows and ids.
PROGRAM = "isola"

#: Nanoseconds per second.
NS = 1_000_000_000

#: The component letters of the data, in the order of the arrays.
COMPONENTS = "ZNE"

#: The moment-tensor elements of the elementary seismograms (QuakeML's
#: order).
ELEMENTS = ("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp")

#: The columns of ``station_settings`` beyond network and station, and
#: their defaults (None: the function's ``freq_min`` or ``freq_max``).
STATION_SETTINGS = {
    "use_z": True,
    "use_n": True,
    "use_e": True,
    "weight": 1.0,
    "freq_min": None,
    "freq_max": None,
}

#: Sub-sample misalignment (fraction of a sample) allowed between the
#: three components of a station.
ALIGNMENT = 0.01

#: The noise record of the ``"noise"`` covariance without a
#: ``noise_duration``, in windows: as much before the window as every
#: station has, up to this, and at least one window. In a 160-sample
#: window of displacement band-passed to 0.02-0.08 Hz, a record as long
#: as the window leaves the errors up to 1.6 times too small at 1 Hz and
#: 1.9 at 2 Hz; four windows, 1.26 and 1.44, and 1.33 on velocity records
#: at 1 Hz (`tests/isola/test_isola_calibration.py`).
#: What matters is a tenth of the record against the noise's correlation,
#: about ``sampling_rate / (freq_max - freq_min)`` samples.
NOISE_WINDOWS = 4


def origins(tables: T.EventTables) -> pd.DataFrame:
    """
    The reference origin of each event with a time, latitude, longitude
    and depth (m); the others are left out with one `EventSkippedWarning`.
    """
    ref = reference_origins(tables)
    ok = ref["found"].to_numpy() & ref["time"].notna().to_numpy()
    for col in ("latitude", "longitude", "depth"):
        ok &= np.isfinite(ref[col].to_numpy(dtype=np.float64))
    aw.warn_events(
        EventSkippedWarning,
        "have no reference origin with a time, position and depth",
        ref.loc[~ok, "event_id"],
    )
    return ref[ok].reset_index(drop=True)


def check_station_settings(settings: pd.DataFrame | None) -> pd.DataFrame | None:
    """``station_settings`` with every column (`STATION_SETTINGS`) filled,
    one row per network and station; ``ValueError`` for a bad table."""
    if settings is None:
        return None
    if not isinstance(settings, pd.DataFrame):
        raise ValueError(
            f"station_settings must be a DataFrame, not {type(settings).__name__}"
        )
    missing = {"network", "station"} - set(settings.columns)
    if missing:
        raise ValueError(f"station_settings lacks the columns {sorted(missing)}")
    unknown = set(settings.columns) - {"network", "station", *STATION_SETTINGS}
    if unknown:
        raise ValueError(
            f"station_settings has unknown columns {sorted(unknown)}; known: "
            f"network, station, {', '.join(STATION_SETTINGS)}"
        )
    out = settings.copy()
    out["network"] = out["network"].astype(str)
    out["station"] = out["station"].astype(str)
    if out.duplicated(["network", "station"]).any():
        raise ValueError("station_settings repeats a network and station")
    for name, default in STATION_SETTINGS.items():
        if name not in out:
            out[name] = np.nan if default is None else default
    for name in ("use_z", "use_n", "use_e"):
        out[name] = out[name].astype(bool)
    for name in ("weight", "freq_min", "freq_max"):
        out[name] = pd.to_numeric(out[name]).astype(np.float64)
    w = out["weight"].to_numpy()
    if not np.all(np.isfinite(w) & (w >= 0)):
        raise ValueError("station_settings weights must be finite and non-negative")
    return out.reset_index(drop=True)


def stream_for(stream, event_id: str) -> list[obspy.Trace]:
    """The traces of an event: all of ``stream``, or its entry for the
    event in a mapping of event ids to streams."""
    if isinstance(stream, Mapping):
        stream = stream.get(event_id, [])
    if isinstance(stream, obspy.Trace):
        return [stream]
    return list(stream)


def trial_sources(
    origin, trial: pd.DataFrame | None, depths, spacing: float, extent: float
) -> pd.DataFrame:
    """
    The trial sources of an event: ``trial`` (latitude, longitude, depth)
    as given, else a grid around the origin: ``depths`` (m below sea
    level; the origin's depth plus `DEPTH_OFFSETS` if None) under every
    node of a square of half-width ``extent`` and spacing ``spacing`` (m)
    centred on the epicentre, the nodes ordered south to north, then
    west to east, each with its depths in increasing order.
    """
    if trial is not None:
        return trial
    if depths is None:
        depths = origin.depth + DEPTH_OFFSETS
    depths = np.sort(np.atleast_1d(np.asarray(depths, dtype=np.float64)))
    n = int(np.floor(extent / spacing + 1e-9)) if extent > 0 else 0
    axis = spacing * np.arange(-n, n + 1)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    proj = Projection.from_proj("aeqd", "WGS84", origin.latitude, origin.longitude)
    lat, lon = proj.to_latlon(x.ravel(), y.ravel())
    lat[(x.ravel() == 0) & (y.ravel() == 0)] = origin.latitude
    lon[(x.ravel() == 0) & (y.ravel() == 0)] = origin.longitude
    return pd.DataFrame(
        {
            "latitude": np.repeat(lat, len(depths)),
            "longitude": np.repeat(lon, len(depths)),
            "depth": np.tile(depths, len(lat)),
        }
    )


#: Offsets (m) of the default trial depths from the origin's depth.
DEPTH_OFFSETS = 1000.0 * np.arange(-5.0, 6.0)


def check_trial_sources(trial) -> pd.DataFrame | None:
    """``trial_sources`` as float columns latitude, longitude, depth, or
    None; ``ValueError`` for a bad table."""
    if trial is None:
        return None
    if not isinstance(trial, pd.DataFrame):
        raise ValueError(
            f"trial_sources must be a DataFrame, not {type(trial).__name__}"
        )
    missing = {"latitude", "longitude", "depth"} - set(trial.columns)
    if missing:
        raise ValueError(f"trial_sources lacks the columns {sorted(missing)}")
    out = pd.DataFrame(
        {
            c: trial[c].to_numpy(dtype=np.float64)
            for c in ("latitude", "longitude", "depth")
        }
    )
    if not len(out) or not np.isfinite(out.to_numpy()).all():
        raise ValueError("trial_sources must have rows of finite values")
    return out


@dataclass
class Records:
    """
    The records of one event: the stations used (rows of the channel
    table with ``top``, the model top's elevation, and ``receiver_depth``
    below it), ``data`` and ``noise`` (station, Z N E, time), ``weights``
    (station, 3), the per-station bands, ``start`` (s after the origin
    of each station's first sample) and the channels used.
    """

    stations: pd.DataFrame
    data: np.ndarray
    noise: np.ndarray | None
    weights: np.ndarray
    freq_min: np.ndarray
    freq_max: np.ndarray
    start: np.ndarray
    channels: list[tuple[str, str, str, str]]
    sampling_rate: float


def _components(
    traces: list[obspy.Trace],
) -> dict[tuple[str, str], dict[str, list[obspy.Trace]]]:
    """The traces of a station by instrument (location and the first two
    letters of the channel) and component letter (Z, N, E), in their
    order; instruments with all three components."""
    out: dict[tuple[str, str], dict[str, list[obspy.Trace]]] = {}
    for tr in traces:
        c = tr.stats.channel[-1:].upper()
        if c in COMPONENTS:
            key = (tr.stats.location, tr.stats.channel[:-1])
            out.setdefault(key, {}).setdefault(c, []).append(tr)
    return {k: v for k, v in out.items() if len(v) == 3}


def _select(
    comps: dict[str, list[obspy.Trace]],
    rate: float | None,
    origin_ns: int,
    window_samples: int,
    window_length: float | None,
    noise: bool,
    noise_duration: float | None,
):
    """
    One instrument's window: the first three traces, one per component
    in their order, at the sampling rate (``rate``, else the first
    vertical trace's that works) that cover it (with ``noise``, and the
    noise of `records()` before it) and align within `ALIGNMENT`
    samples. The rate, the window's samples, the windows of `_window()`
    and the traces, or None. Segments are not joined.
    """
    rates = (
        [rate]
        if rate is not None
        else [float(tr.stats.sampling_rate) for tr in comps["Z"]]
    )
    for r in dict.fromkeys(rates):
        n = window_samples if window_length is None else round(window_length * r)
        before, more = 0, 0
        if noise and noise_duration is not None:
            before = round(noise_duration * r)
        elif noise:
            before, more = n, (NOISE_WINDOWS - 1) * n
        covering = [
            [
                (w, tr)
                for tr in comps[c]
                if float(tr.stats.sampling_rate) == r
                and (w := _window(tr, origin_ns, r, n, before, more)) is not None
            ]
            for c in COMPONENTS
        ]
        for trio in itertools.product(*covering):
            starts = [w[1] for w, _ in trio]
            if max(starts) - min(starts) <= ALIGNMENT / r:
                return r, n, [w for w, _ in trio], [tr for _, tr in trio]
    return None


def _window(
    tr: obspy.Trace, origin_ns: int, rate: float, n: int, before: int, more: int = 0
):
    """
    The ``n`` samples of ``tr`` from its first sample at or after the
    origin time (and ``before`` more before them, and up to ``more``
    before those as far as the trace goes), and that sample's time after
    the origin (s); None if the trace does not cover them.
    """
    offset = (origin_ns - tr.stats.starttime.ns) / NS * rate
    first = int(np.ceil(offset - 1e-6))
    if first - before < 0 or first + n > tr.stats.npts:
        return None
    data = np.asarray(tr.data, dtype=np.float64)
    return data[max(first - before - more, 0) : first + n], (first - offset) / rate


def _last_common(rows: list[list[np.ndarray]]) -> np.ndarray:
    """(station, component, time): the last samples of every record, as
    many as the shortest has."""
    m = min(len(x) for r in rows for x in r)
    return np.array([[x[len(x) - m :] for x in r] for r in rows])


def records(
    event_id: str,
    traces: list[obspy.Trace],
    lookup: StationLookup,
    settings: pd.DataFrame | None,
    origin_ns: int,
    *,
    window_length: float | None,
    window_samples: int,
    freq_min: float,
    freq_max: float,
    noise: bool,
    noise_duration: float | None,
    datum: float | None,
    receiver_depth: float | None,
    missing_waveforms: list,
    missing_stations: list,
    split_stations: list,
    missing_noise: list,
    short_noise: list,
) -> Records | None:
    """
    The usable records of an event: every station of ``traces`` (or of
    ``settings``) with coordinates and three components at one sampling
    rate covering the window, the window's length ``window_length`` (s)
    or ``window_samples``, and with ``noise`` the ``noise_duration`` (s)
    before it (else one to `NOISE_WINDOWS` windows, as much as every
    station has); each at the receiver ``lookup`` resolves for
    its chosen channels at the origin time (a
    `seis.core.warnings.StationPositionWarning` and none where their
    rows disagree on the position). Stations left out are added to
    ``missing_waveforms``, ``missing_stations`` and, where the three
    components are at different positions, ``split_stations``; those
    whose window is covered but not the noise before it, to
    ``missing_noise``. Without a ``noise_duration``, the station that
    cuts the others' noise to less than they have is added to
    ``short_noise``.
    """
    by_station: dict[tuple[str, str], list[obspy.Trace]] = {}
    for tr in traces:
        by_station.setdefault((tr.stats.network, tr.stats.station), []).append(tr)
    if settings is not None:
        wanted = list(zip(settings["network"], settings["station"], strict=True))
    else:
        wanted = list(by_station)
    live = epoch_channels(lookup.channels, origin_ns)
    live_stations = set(zip(live["network"], live["station"], strict=True))
    rate = None
    chosen = []
    for key in wanted:
        name = ".".join(key)
        if key not in live_stations:
            missing_stations.append(f"{name} ({event_id})")
            continue
        instruments = list(_components(by_station.get(key, [])).values())
        args = (rate, origin_ns, window_samples, window_length)
        found = next(
            (
                f
                for comps in instruments
                if (f := _select(comps, *args, noise, noise_duration)) is not None
            ),
            None,
        )
        if found is None:
            lacking = noise and any(
                _select(comps, *args, False, None) is not None for comps in instruments
            )
            (missing_noise if lacking else missing_waveforms).append(
                f"{name} ({event_id})"
            )
            continue
        rate = found[0]
        chosen.append((key, found))
    if not chosen:
        return None
    assert rate is not None  # set with the first chosen
    if noise and noise_duration is not None and round(noise_duration * rate) < 2:
        raise ValueError(
            f"noise_duration={noise_duration} s is {round(noise_duration * rate)} "
            f"sample(s) at {rate} Hz: the noise covariance needs 2 or more"
        )
    ids = pd.DataFrame(
        [
            (*key, tr.stats.location, tr.stats.channel)
            for key, found in chosen
            for tr in found[3]
        ],
        columns=["network", "station", "location", "channel"],
    )
    at = np.full(len(ids), origin_ns, dtype="datetime64[ns]")
    receivers = lookup.resolve(ids, at).reshape(-1, 3)
    # the three components must be at one position too
    whole = (receivers >= 0).all(axis=1)
    names = np.array([".".join(key) for key, _ in chosen], dtype=object)
    split = split_positions(
        np.repeat(names[whole], 3), lookup.channels.iloc[receivers[whole].ravel()]
    )
    split_stations.extend(f"{name} ({event_id})" for name in split)
    rows, data, noise_rows, start, used = [], [], [], [], []
    for (key, (_, n, parts, traces)), rx in zip(chosen, receivers, strict=True):
        if ".".join(key) in split:
            continue
        if (rx < 0).any():
            missing_stations.append(f"{'.'.join(key)} ({event_id})")
            continue
        rows.append(rx[0])
        data.append(np.stack([p[0][-n:] for p in parts]))
        if noise:
            noise_rows.append([p[0][:-n] for p in parts])
        start.append(parts[0][1])
        used.extend((*key, tr.stats.location, tr.stats.channel) for tr in traces)
    if not rows:
        return None
    if noise and noise_duration is None:
        # (each at most NOISE_WINDOWS windows)
        have = [min(len(x) for x in r) for r in noise_rows]
        least, most = min(have), max(have)
        for row, m in zip(rows, have, strict=True):
            if m == least < most:
                name = ".".join(lookup.channels.iloc[row][["network", "station"]])
                short_noise.append(
                    f"{name} ({event_id}: {least} samples, others up to {most}; "
                    f"a window is {data[0].shape[-1]})"
                )
    table = lookup.channels.iloc[rows].reset_index(drop=True)
    ground = np.nan_to_num(table["elevation"].to_numpy(dtype=np.float64))
    burial = np.nan_to_num(table["depth"].to_numpy(dtype=np.float64))
    top = ground if datum is None else np.full(len(table), float(datum))
    if receiver_depth is None:
        depth = top - (ground - burial)
        above = np.flatnonzero(depth < 0)
        if len(above):
            i = above[0]
            raise ValueError(
                f"station {table['network'][i]}.{table['station'][i]}'s receiver "
                f"is above the model's top ({top[i]} m above sea level): give a "
                "higher datum"
            )
    else:
        depth = np.full(len(table), float(receiver_depth))
    table["top"] = top
    table["receiver_depth"] = depth
    weights = np.ones((len(table), 3))
    fmin = np.full(len(table), float(freq_min))
    fmax = np.full(len(table), float(freq_max))
    if settings is not None:
        s = settings.set_index(["network", "station"]).loc[
            list(zip(table["network"], table["station"], strict=True))
        ]
        weights = (
            s[["use_z", "use_n", "use_e"]].to_numpy(dtype=np.float64)
            * s["weight"].to_numpy()[:, None]
        )
        fmin = np.where(s["freq_min"].isna(), fmin, s["freq_min"].to_numpy())
        fmax = np.where(s["freq_max"].isna(), fmax, s["freq_max"].to_numpy())
    return Records(
        stations=table,
        data=np.ascontiguousarray(np.stack(data)),
        noise=_last_common(noise_rows) if noise else None,
        weights=np.ascontiguousarray(weights),
        freq_min=np.ascontiguousarray(fmin, dtype=np.float64),
        freq_max=np.ascontiguousarray(fmax, dtype=np.float64),
        start=np.asarray(start, dtype=np.float64),
        channels=used,
        sampling_rate=float(rate),
    )


def geometry(points: pd.DataFrame, stations: pd.DataFrame):
    """Distance (m), azimuth and back azimuth (degrees) from each trial
    source to each station, shape (point, station)."""
    return gps2dist_azimuth(
        points["latitude"].to_numpy(dtype=np.float64)[:, None],
        points["longitude"].to_numpy(dtype=np.float64)[:, None],
        stations["latitude"].to_numpy(dtype=np.float64)[None, :],
        stations["longitude"].to_numpy(dtype=np.float64)[None, :],
    )


def moment_tensor(
    tensor,
    errors,
    parts,
    variance_reduction: float,
    inversion_type: str,
    origin_id: str,
    magnitude_id: str,
    data_used: dict,
    source_time_function: tuple[str, float] | None,
):
    """An obsplus pydantic MomentTensor of the result."""
    sc = obsplus_schema()
    names = ("m_rr", "m_tt", "m_pp", "m_rt", "m_rp", "m_tp")

    def error(e):
        if not np.isfinite(e):
            return sc.QuantityError()
        return sc.QuantityError(uncertainty=float(e), confidence_level=ONE_SIGMA)

    values = {n: float(v) for n, v in zip(names, tensor, strict=True)}
    values |= {f"{n}_errors": error(e) for n, e in zip(names, errors, strict=True)}
    stf = None
    if source_time_function is not None:
        stf = sc.SourceTimeFunction(
            type=source_time_function[0], duration=source_time_function[1]
        )
    return sc.MomentTensor(
        derived_origin_id=sc.ResourceIdentifier(id=origin_id),
        moment_magnitude_id=sc.ResourceIdentifier(id=magnitude_id),
        scalar_moment=float(parts["scalar_moment"]),
        tensor=sc.Tensor(**values),
        variance_reduction=100.0 * float(variance_reduction),
        double_couple=float(parts["double_couple"]),
        clvd=float(parts["clvd"]),
        iso=float(parts["iso"]),
        source_time_function=stf,
        data_used=[sc.DataUsed(**data_used)],
        method_id=sc.ResourceIdentifier(id=f"smi:local/seis/method/{PROGRAM}"),
        category="regional",
        inversion_type=inversion_type,
    )


def waveform_ids(channels) -> tuple:
    """The WaveformStreamIDs of the channels used."""
    sc = obsplus_schema()
    return tuple(
        sc.WaveformStreamID(
            network_code=n, station_code=s, location_code=loc, channel_code=c
        )
        for n, s, loc, c in channels
    )


def rows_of(table: pd.DataFrame) -> Iterable[Any]:
    """The rows of ``table`` as named tuples (``itertuples``)."""
    return table.itertuples(index=False)


def epoch_channels(channels: pd.DataFrame, time_ns: int) -> pd.DataFrame:
    """The channels of a channel table whose epoch contains ``time_ns``
    (ns since 1970; the end excluded, as `StationLookup`)."""
    t = pd.Timestamp(time_ns, unit="ns")
    start, end = channels["start_date"], channels["end_date"]
    live = (start.isna() | (start <= t)) & (end.isna() | (end > t))
    return channels[live.to_numpy()]


__all__ = [
    "COMPONENTS",
    "DEPTH_OFFSETS",
    "ELEMENTS",
    "PROGRAM",
    "STATION_SETTINGS",
    "Records",
    "check_station_settings",
    "check_trial_sources",
    "epoch_channels",
    "geometry",
    "moment_tensor",
    "origins",
    "records",
    "rows_of",
    "stream_for",
    "trial_sources",
    "waveform_ids",
]
