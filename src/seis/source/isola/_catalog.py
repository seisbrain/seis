"""
Inputs of `seis.source.isola.moment_tensors()` from event tables, stations
and waveforms, and its result rows, all in SI base units.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from seis.core._checks import floats
from seis.core._keys import pydantic_schema
from seis.core._lanes import MOTION, Lanes, same_rate
from seis.core._uncertainty import ONE_SIGMA
from seis.core.geo import gps2dist_azimuth
from seis.core.proj import Projection
from seis.core.stations import StationLookup, at_sea_level, split_positions

#: The program name of new rows and ids.
PROGRAM = "isola"

#: The component letters of the data, in the order of the arrays.
COMPONENTS = "ZNE"

#: The moment-tensor elements of the elementary seismograms (QuakeML's
#: order).
ELEMENTS = ("Mrr", "Mtt", "Mpp", "Mrt", "Mrp", "Mtp")

#: The columns of ``station_settings`` beyond network and station, and
#: their defaults (None: the function's ``freqmin`` or ``freqmax``).
STATION_SETTINGS = {
    "use_z": True,
    "use_n": True,
    "use_e": True,
    "weight": 1.0,
    "freqmin": None,
    "freqmax": None,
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
#: about ``sampling_rate / (freqmax - freqmin)`` samples.
NOISE_WINDOWS = 4


#: A speed (m/s) below that of the S waves on most paths: the default window
#: ends after them, and at most stations after the surface waves.
SLOWEST_S = 2000.0


def check_station_settings(settings: pd.DataFrame | None) -> pd.DataFrame | None:
    """``station_settings`` with every column (`STATION_SETTINGS`) filled,
    one row per network and station that has a weight and a component to use;
    ``ValueError`` for a bad table."""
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
        # (a missing value of any type is the default)
        flags = [bool(pd.isna(use) or use) for use in out[name]]
        out[name] = np.array(flags, dtype=bool)
    for name in ("weight", "freqmin", "freqmax"):
        out[name] = floats(out[name], f"station_settings.{name}")
    w = out["weight"].to_numpy()
    if not np.all(np.isfinite(w) & (w >= 0)):
        raise ValueError("station_settings weights must be finite and non-negative")
    out = out[(w > 0) & out[["use_z", "use_n", "use_e"]].any(axis=1)]
    return out.reset_index(drop=True)


def trial_sources(
    origin, trial: pd.DataFrame | None, depths, spacing: float, extent: float
) -> pd.DataFrame:
    """
    The trial sources of an event: ``trial`` (latitude, longitude, depth)
    as given, else a grid around the origin: ``depths`` (m below sea
    level; the origin's depth plus `DEPTH_OFFSETS` if None) under every
    node of a square of half-width ``extent`` and spacing ``spacing`` (m)
    centred on the epicentre, the nodes ordered south to north, then
    west to east, each with its depths in increasing order. ``edge`` is
    whether a node is on the edge of the square (none of a single node).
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
    edge = (n > 0) & (np.maximum(abs(x), abs(y)) == axis[-1]).ravel()
    return pd.DataFrame(
        {
            "latitude": np.repeat(lat, len(depths)),
            "longitude": np.repeat(lon, len(depths)),
            "depth": np.tile(depths, len(lat)),
            "edge": np.repeat(edge, len(depths)),
        }
    )


#: Offsets (m) of the default trial depths from the origin's depth.
DEPTH_OFFSETS = 1000.0 * np.arange(-5.0, 6.0)


def check_trial_sources(trial) -> pd.DataFrame | None:
    """``trial_sources`` as float columns latitude, longitude and depth, or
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
            c: floats(trial[c], f"trial_sources.{c}")
            for c in ("latitude", "longitude", "depth")
        }
    )
    if not len(out) or not np.isfinite(out.to_numpy()).all():
        raise ValueError("trial_sources must have rows of finite values")
    return out


def with_edges(points: pd.DataFrame) -> pd.DataFrame:
    """Trial sources of a table with ``edge``: whether one is the farthest
    north, south, east or west of several."""
    lon = points["longitude"]
    # (the longitudes around the first one, for sources across 180 degrees)
    at = points[["latitude"]].assign(longitude=(lon - lon.iloc[0] + 180.0) % 360.0)
    ends = ((at == at.min()) | (at == at.max())) & (at.min() < at.max())
    return points.assign(edge=ends.any(axis=1))


@dataclass
class Records:
    """
    The records of one event: the stations used (rows of the channel
    table with ``top``, the model top's elevation, and ``receiver_depth``
    below it), ``data`` and ``noise`` (station, Z N E, time), ``offset``
    (station, 3; the median of up to a window of each record before the origin
    time, 0 of one that starts there), ``weights`` (station, 3), the
    per-station bands, ``start`` (s after the origin
    of each station's first sample) and the channels used.
    """

    stations: pd.DataFrame
    data: np.ndarray
    noise: np.ndarray | None
    offset: np.ndarray
    weights: np.ndarray
    freqmin: np.ndarray
    freqmax: np.ndarray
    start: np.ndarray
    channels: list[tuple[str, str, str, str]]
    sampling_rate: float


#: Why a station whose window is there is not used.
OTHER_RATE = (
    "at another sampling rate than most stations of their event, not used: resample "
    "the records to one rate (patch.resample())"
)

#: Why a station whose records end too early, or begin too late, is not used.
TOO_SHORT = (
    "whose records do not cover the window from the origin time on, of the length "
    "given here (window_length= sets it)"
)

#: Why a sensor of a station that is used is not.
OTHER_SENSOR = (
    "with several sensors, of which the first with a whole window at the event's "
    "sampling rate is used, and left out"
)


def _instruments(lanes: Lanes) -> dict[tuple[str, str], list[dict[str, list[int]]]]:
    """The instruments of each (network, station) with lanes of all three
    components (Z, N and E), in the order of the first such lane of each:
    the lanes of each component."""
    out: dict[tuple[str, str], list[dict[str, list[int]]]] = {}
    for (network, station, *_), comps in lanes.by_instrument.items():
        if comps.keys() >= set(COMPONENTS):
            out.setdefault((network, station), []).append(comps)
    for instruments in out.values():
        instruments.sort(key=lambda comps: min(comps[c][0] for c in COMPONENTS))
    return out


def _select(
    lanes: Lanes,
    comps: dict[str, list[int]],
    rate: float,
    origin_ns: int,
    n: int,
    noise: bool,
    noise_duration: float | None,
    reach: int = 0,
):
    """
    One instrument's window of ``n`` samples: the first three lanes, one per
    component, at the sampling rate ``rate`` that cover it (with ``noise``, and
    the noise of `records()` before it) and align within `ALIGNMENT` samples. Of
    a component, one without missing samples in what is taken comes first, for a
    window that may go on to ``reach`` samples as far as the lane does, then the
    one with the most of these, then with the most samples before the window for
    the median. The most samples to take before the window, and the lanes with the
    sample and time each starts at (`_window()`), or None. Lanes are not joined.
    """
    before, more = 0, 0
    if noise and noise_duration is not None:
        before = round(noise_duration * rate)
    elif noise:
        before, more = n, (NOISE_WINDOWS - 1) * n

    def key(window: tuple[int, int, float]) -> tuple:
        k, first, _ = window
        long = max(n, min(reach, int(lanes.npts[k]) - first))
        quiet = lanes.finite(k, first - max(before + more, n), first)
        holes = _holes(lanes, window, before + more, long)
        return holes, -long, -int(quiet), lanes.order[k]

    covering = [
        [
            (k, *w)
            for k in comps[c]
            if same_rate(lanes.rate[k], rate)
            and (w := _window(lanes, k, origin_ns, n, before)) is not None
        ]
        for c in COMPONENTS
    ]
    for of in covering:
        if len(of) > 1:
            of.sort(key=key)
    for trio in itertools.product(*covering):
        starts = [start for *_, start in trio]
        if (
            max(starts) - min(starts)
            <= lanes.apart([k for k, *_ in trio], ALIGNMENT) / rate
        ):
            return before + more, trio
    return None


def _holes(lanes: Lanes, window: tuple[int, int, float], before: int, n: int) -> bool:
    """Whether samples are missing in the window that starts at a sample of a
    lane, or in up to ``before`` before it."""
    k, first, _ = window
    begin = max(first - before, 0)
    return bool(lanes.finite(k, begin, first + n) < first + n - begin)


def _why_not(
    lanes: Lanes, own: list[dict[str, list[int]]], origin_ns: int, length: float
) -> str:
    """Why none of a station's instruments has a window of ``length`` s from
    the origin time on, at any one sampling rate."""
    if not own:
        return "without three components (Z, N, E, or 1, 2 rotated to N, E)"

    def reach(ks: list[int]) -> bool:
        """Whether the records ``ks`` begin and end outside of the window."""
        since = [lanes.since(origin_ns, k) for k in ks]
        left = [
            lanes.npts[k] / lanes.rate[k] - t for k, t in zip(ks, since, strict=True)
        ]
        return max(since) >= 0 and max(left) >= length

    if any(all(reach(comps[c]) for c in COMPONENTS) for comps in own):
        return (
            "with a gap in the window, or components of different sampling rates "
            "or sample times"
        )
    return TOO_SHORT


def _window(
    lanes: Lanes, k: int, origin_ns: int, n: int, before: int
) -> tuple[int, float] | None:
    """
    The first sample of lane ``k`` at or after the origin time, and its
    time after the origin (s); None if the lane does not have ``n`` samples
    from it and ``before`` more before it.
    """
    rate = float(lanes.rate[k])
    offset = lanes.since(origin_ns, k) * rate
    first = int(np.ceil(offset - 1e-6))
    if first - before < 0 or first + n > lanes.npts[k]:
        return None
    return first, (first - offset) / rate


def _last_common(rows: list[list[np.ndarray]]) -> np.ndarray:
    """(station, component, time): the last samples of every record, as
    many as the shortest has."""
    m = min(len(x) for r in rows for x in r)
    return np.array([[x[len(x) - m :] for x in r] for r in rows])


def records(
    event_id: str,
    lanes: Lanes,
    lookup: StationLookup,
    settings: pd.DataFrame | None,
    origin_ns: int,
    *,
    window_length: float | None,
    window_samples: int,
    freqmin: float,
    freqmax: float,
    noise: bool,
    noise_duration: float | None,
    datum: float | None,
    receiver_depth: float | None,
    motion: str,
    missing_waveforms: dict[str, list[str]],
    missing_stations: list,
    split_stations: list,
    missing_noise: list,
    short_noise: list,
    no_elevation: list,
    epicentre: tuple[float, float] | None = None,
) -> Records | None:
    """
    The usable records of an event: every station of ``lanes`` (or of
    ``settings``) with coordinates and three components covering the window
    at the sampling rate that the most of them have (the lower of two that
    as many have), the window's length ``window_length`` (s)
    or ``window_samples``, or with ``epicentre`` (latitude, longitude) more, as
    far as every record goes, for the S waves (`SLOWEST_S`) of the farthest
    station; and with ``noise`` the ``noise_duration`` (s)
    before it (else one to `NOISE_WINDOWS` windows, as much as every
    station has); each at the receiver ``lookup`` resolves for
    its chosen channels at the origin time (a
    `seis.warnings.StationPositionWarning` and none where their
    rows disagree on the position). Stations left out are added to
    ``missing_waveforms`` under the reason, ``missing_stations`` and, where
    the three components are at different positions, ``split_stations``; those
    whose window is covered but not the noise before it, to
    ``missing_noise``. Without a ``noise_duration``, the station that
    cuts the others' noise to less than they have is added to
    ``short_noise``, those without an elevation, taken at sea level, to
    ``no_elevation``. Patches that state other units than those of
    ``motion`` are refused, as are used channels of one patch with the same
    codes.
    """
    if settings is not None:
        wanted = list(zip(settings["network"], settings["station"], strict=True))
    else:
        wanted = list(lanes.by_station)
    instruments = _instruments(lanes)
    live = lookup.open_at(origin_ns)
    live_stations = set(zip(live["network"], live["station"], strict=True))
    known = [key for key in wanted if key in live_stations]
    missing_stations.extend(
        f"{'.'.join(key)} ({event_id})" for key in wanted if key not in live_stations
    )

    def samples(rate: float) -> int:
        """Of the window."""
        return window_samples if window_length is None else round(window_length * rate)

    def windows(rate: float, noise: bool, noise_duration: float | None) -> dict:
        """The first instrument of each station with a window at ``rate``, if
        there is one without missing samples, and the window (`_select()`)."""
        args = (rate, origin_ns, samples(rate), noise, noise_duration)

        def holes(found) -> bool:
            _, (before, trio) = found
            return any(_holes(lanes, window, before, args[2]) for window in trio)

        out = {}
        for key in known:
            every = ((c, _select(lanes, c, *args)) for c in instruments.get(key, []))
            if found := [(c, window) for c, window in every if window is not None]:
                out[key] = found[0] if len(found) == 1 else min(found, key=holes)
        return out

    def sensor(comps: dict[str, list[int]]) -> tuple[str, str]:
        """The location and the instrument letter, whatever the band."""
        k = comps["Z"][0]
        return lanes.location[k], lanes.channel[k][1:2]

    def leave_out(why: str, key, more: str = "") -> None:
        name = f"{'.'.join(key)} ({event_id}{more})"
        missing_waveforms.setdefault(why, []).append(name)

    verticals = [k for key in known for c in instruments.get(key, []) for k in c["Z"]]
    rates: list[float] = []
    for rate in np.unique(lanes.rate[verticals]).tolist():
        if not rates or not same_rate(rate, rates[-1]):
            rates.append(rate)
    at_rate = {rate: windows(rate, noise, noise_duration) for rate in rates}
    # the three components of a station need a position, and the same one
    every = [(r, key) for r in rates for key in at_rate[r]]
    trios = [[k for k, *_ in at_rate[r][key][1][1]] for r, key in every]
    ids = pd.DataFrame(lanes.codes(np.array(trios, dtype=np.int64).ravel()))
    at = np.full(len(ids), origin_ns, dtype="datetime64[ns]")
    receivers = lookup.resolve(ids, at).reshape(-1, 3)
    whole = (receivers >= 0).all(axis=1)
    split = split_positions(
        np.repeat(np.flatnonzero(whole), 3),
        lookup.channels.iloc[receivers[whole].ravel()],
    )
    fault = {every[i]: missing_stations for i in np.flatnonzero(~whole)}
    fault |= {every[i]: split_stations for i in split}
    receiver = dict(zip(every, receivers[:, 0].tolist(), strict=True))
    # the rate of the most stations that can be used, the lower of two, whatever
    # their order
    usable = Counter(r for r, key in every if (r, key) not in fault)
    rate = max(rates, key=lambda r: (usable[r], -r), default=np.nan)
    chosen = at_rate.get(rate, {})
    quiet = {key for r in rates for key in windows(r, False, None)} if noise else set()
    for key in known:
        own = instruments.get(key, [])
        if key in chosen:
            rest = {sensor(c): lanes.ids[c["Z"][0]] for c in own}
            del rest[sensor(chosen[key][0])]
            if rest:
                leave_out(OTHER_SENSOR, key, f": {', '.join(rest.values())}")
        elif other := [r for r in rates if key in at_rate[r]]:
            if well := [r for r in other if (r, key) not in fault]:
                leave_out(OTHER_RATE, key, f": {well[0]:g} Hz, not {rate:g} Hz")
            else:
                fault[other[0], key].append(f"{'.'.join(key)} ({event_id})")
        elif key in quiet:
            missing_noise.append(f"{'.'.join(key)} ({event_id})")
        else:
            length = window_samples / rate if window_length is None else window_length
            why = _why_not(lanes, own, origin_ns, length)
            leave_out(why, key, f": {length:.4g} s" if why == TOO_SHORT else "")
    if not chosen:
        return None
    if noise and noise_duration is not None and round(noise_duration * rate) < 2:
        raise ValueError(
            f"noise_duration={noise_duration} s is {round(noise_duration * rate)} "
            f"sample(s) at {rate} Hz: the noise covariance needs 2 or more"
        )

    def check(windows: list) -> None:
        """The codes and the units of the records taken."""
        taken = [k for _, trio in windows for k, *_ in trio]
        lanes.check_codes(taken)
        advice = f'give the motion of the records (now motion="{motion}")'
        lanes.check_units(taken, (MOTION[motion],), advice)

    check([window for _, window in chosen.values()])
    rows, kept, of = [], [], []
    for key, (comps, window) in chosen.items():
        if (rate, key) in fault:
            fault[rate, key].append(f"{'.'.join(key)} ({event_id})")
            continue
        rows.append(receiver[rate, key])
        kept.append(window)
        of.append(comps)
    if not rows:
        return None
    n = samples(rate)
    if epicentre is not None:
        at = lookup.channels.iloc[rows][["latitude", "longitude"]].to_numpy(np.float64)
        farthest = gps2dist_azimuth(*epicentre, at[:, 0], at[:, 1])[0].max()

        def shortest() -> int:
            """The samples that every record has."""
            ends = (lanes.npts[k] - first for _, trio in kept for k, first, _ in trio)
            return int(min(ends))

        reach = max(n, min(math.ceil(farthest / SLOWEST_S * rate), shortest()))
        # (where samples are missing in it, another record of the sensor may have
        # them, or end before)
        for i, (before, trio) in enumerate(kept):
            if any(_holes(lanes, window, before, reach) for window in trio):
                args = rate, origin_ns, n, noise, noise_duration, reach
                kept[i] = _select(lanes, of[i], *args)
        check(kept)
        n = min(reach, shortest())
    data, noise_rows, offset, start, used = [], [], [], [], []
    for before, trio in kept:
        parts = [
            np.asarray(
                lanes.samples(k)[max(first - before, 0) : first + n], dtype=np.float64
            )
            for k, first, _ in trio
        ]
        data.append(np.stack([p[-n:] for p in parts]))
        if noise:
            noise_rows.append([p[:-n] for p in parts])
        quiet = [lanes.samples(k)[max(first - n, 0) : first] for k, first, _ in trio]
        # (the median, as a mean would take in a transient; of the samples that
        # are there)
        quiet = [x[np.isfinite(x)] for x in quiet]
        offset.append([np.median(x) if len(x) else 0.0 for x in quiet])
        start.append(trio[0][2])
        used.extend(k for k, *_ in trio)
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
    table = at_sea_level(lookup.channels.iloc[rows], no_elevation)
    table = table.reset_index(drop=True)
    ground, burial = (table[c].to_numpy(np.float64) for c in ("elevation", "depth"))
    infinite = np.flatnonzero(~np.isfinite(ground - burial))
    if len(infinite):
        i = infinite[0]
        raise ValueError(
            f"station {table['network'][i]}.{table['station'][i]}: the elevation "
            f"({ground[i]} m) and burial depth ({burial[i]} m) must be finite"
        )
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
    fmin = np.full(len(table), float(freqmin))
    fmax = np.full(len(table), float(freqmax))
    if settings is not None:
        s = settings.set_index(["network", "station"]).loc[
            list(zip(table["network"], table["station"], strict=True))
        ]
        weights = (
            s[["use_z", "use_n", "use_e"]].to_numpy(dtype=np.float64)
            * s["weight"].to_numpy()[:, None]
        )
        fmin = np.where(s["freqmin"].isna(), fmin, s["freqmin"].to_numpy())
        fmax = np.where(s["freqmax"].isna(), fmax, s["freqmax"].to_numpy())
    return Records(
        stations=table,
        data=np.ascontiguousarray(np.stack(data)),
        noise=_last_common(noise_rows) if noise else None,
        offset=np.array(offset),
        weights=np.ascontiguousarray(weights),
        freqmin=np.ascontiguousarray(fmin, dtype=np.float64),
        freqmax=np.ascontiguousarray(fmax, dtype=np.float64),
        start=np.asarray(start, dtype=np.float64),
        channels=list(zip(*lanes.codes(used).values(), strict=True)),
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
    """A pydantic MomentTensor of the result."""
    sc = pydantic_schema()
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
    sc = pydantic_schema()
    return tuple(
        sc.WaveformStreamID(
            network_code=n, station_code=s, location_code=loc, channel_code=c
        )
        for n, s, loc, c in channels
    )


def rows_of(table: pd.DataFrame) -> Iterable[Any]:
    """The rows of ``table`` as named tuples (``itertuples``)."""
    return table.itertuples(index=False)


__all__ = [
    "COMPONENTS",
    "DEPTH_OFFSETS",
    "ELEMENTS",
    "PROGRAM",
    "STATION_SETTINGS",
    "Records",
    "check_station_settings",
    "check_trial_sources",
    "geometry",
    "moment_tensor",
    "records",
    "rows_of",
    "trial_sources",
    "waveform_ids",
]
