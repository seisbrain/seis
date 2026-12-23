"""
Inputs of `seis.source.isola.moment_tensors()` from event tables, stations
and waveforms, and its result rows, all in SI base units.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from seis._seis.patch import same_units
from seis.core._checks import floats
from seis.core._keys import pydantic_schema
from seis.core._lanes import MOTION, Lanes, equal_rates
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


def trial_sources(origin, depths, spacing: float, extent: float) -> pd.DataFrame:
    """
    The trial sources of an event, a grid around its origin: ``depths`` (m below
    sea level, increasing; the origin's depth plus `DEPTH_OFFSETS` if None) under
    every node of a square of half-width ``extent`` and spacing ``spacing`` (m)
    centred on the epicentre, the nodes ordered south to north, then
    west to east. ``edge`` is whether a node is on the edge of the square (none
    of a single node).
    """
    if depths is None:
        depths = origin.depth + DEPTH_OFFSETS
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


@dataclass
class Records:
    """
    The records of one event: the stations used (rows of the channel
    table with ``top``, the model top's elevation, and ``receiver_depth``
    below it), ``data`` and ``noise`` (station, Z N E, time), ``offset``
    (station, 3; the median of up to a window of each record before the origin
    time, 0 of one that starts there), ``weights`` (station, 3), the
    per-station bands, ``start`` (s after the origin
    of each station's first sample), the channels used and the ``motion`` of
    ``data``, "velocity" or "displacement".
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
    motion: str


#: Why a station whose records end too early, or begin too late, is not used.
TOO_SHORT = (
    "whose records do not cover the window from the origin time on (window_length=)"
)

#: Why a station whose window is there, but not the noise, is not used.
NO_NOISE = "without the noise before the window (noise_length=)"


def _instruments(lanes: Lanes) -> dict[tuple[str, str], list[dict[str, list[int]]]]:
    """The instruments of each (network, station) with lanes of all three
    components (Z, N and E), by location and channel code: the lanes of each
    component."""
    out: dict[tuple[str, str], list[dict[str, list[int]]]] = defaultdict(list)
    for sensor in sorted(lanes.by_instrument):
        comps = lanes.by_instrument[sensor]
        if comps.keys() >= set(COMPONENTS):
            out[sensor[:2]].append(comps)
    return out


def _select(
    lanes: Lanes, comps: dict[str, list[int]], origin_ns: int, n: int, before: int
) -> list[tuple[int, int, float]] | None:
    """
    One instrument's window of ``n`` samples: of each component the first lane
    that holds it and ``before`` samples before it (`_window()`). None if a
    component has none, or if they do not align within `ALIGNMENT` samples. Lanes
    are not joined.
    """
    trio = []
    for c in COMPONENTS:
        windows = (_window(lanes, k, origin_ns, n, before) for k in comps[c])
        if (window := next(filter(None, windows), None)) is None:
            return None
        trio.append(window)
    ks, _, starts = zip(*trio, strict=True)
    apart = (max(starts) - min(starts)) * lanes.rate[ks[0]]
    return trio if apart <= lanes.apart(list(ks), ALIGNMENT) else None


def _why_not(
    lanes: Lanes, own: list[dict[str, list[int]]], origin_ns: int, length: float
) -> str:
    """Why none of a station's instruments has a window of ``length`` s from
    the origin time on."""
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
            "with a gap or missing samples (NaN) in the window, or components of "
            "different sample times"
        )
    return TOO_SHORT


def _window(
    lanes: Lanes, k: int, origin_ns: int, n: int, before: int
) -> tuple[int, int, float] | None:
    """
    Lane ``k``, its first sample at or after the origin time, and the time of
    that after the origin (s); None if the lane does not have ``n`` samples
    from it and ``before`` more before it, none of them missing.
    """
    rate = float(lanes.rate[k])
    offset = lanes.since(origin_ns, k) * rate
    first = int(np.ceil(offset - 1e-6))
    if first - before < 0 or first + n > lanes.npts[k]:
        return None  # (a record of another time is not read)
    if not np.isfinite(lanes.samples(k)[first - before : first + n]).all():
        return None
    return k, first, (first - offset) / rate


def records(
    origin,
    lanes: Lanes,
    lookup: StationLookup,
    settings: pd.DataFrame | None,
    *,
    window_length: float,
    freqmin: float,
    freqmax: float,
    noise_length: float | None,
    datum: float | None,
    receiver_depth: float | None,
    missing_waveforms: dict[str, list[str]],
    missing_stations: list,
    no_elevation: list,
) -> Records | None:
    """
    The usable records of an event (a row of its ``origin``): every station of
    ``lanes`` (or of ``settings``) with coordinates and three components covering
    the window of ``window_length`` (s) from the origin time on, and the
    ``noise_length`` (s) before it, if any; of several instruments, the
    first by location and channel code that has them. Each is at the receiver
    ``lookup`` resolves for its channels at the origin time. Stations left out
    are added to ``missing_waveforms`` under the reason and to
    ``missing_stations``; those without an elevation, taken at sea level, to
    ``no_elevation``. ``ValueError`` for records of several sampling rates or
    motions, for a station whose three components are at different positions and
    for used channels of one patch with the same codes.
    """
    if settings is not None:
        wanted = list(zip(settings["network"], settings["station"], strict=True))
    else:
        wanted = list(lanes.by_station)
    event_id, origin_ns = origin.event_id, int(origin.time.value)
    instruments = _instruments(lanes)
    live = lookup.open_at(origin_ns)
    live_stations = set(zip(live["network"], live["station"], strict=True))
    known = [key for key in wanted if key in live_stations]
    missing_stations.extend(
        f"{'.'.join(key)} ({event_id})" for key in wanted if key not in live_stations
    )
    if not known:
        return None
    window = origin_ns, origin_ns + round(window_length * 1e9)
    own = (comps[c] for key in known for comps in instruments[key] for c in comps)
    here = [k for ks in own for k in ks if lanes.held(k, window) > 0]
    rates = np.unique(equal_rates(lanes.rate[here]))
    if len(rates) > 1:
        raise ValueError(
            f"event {event_id}: the records have sampling rates of "
            f"{' and '.join(f'{r:g}' for r in rates)} Hz: select those of one, or "
            f'bring all to one with patch.resample(time=({rates[0]:g}, "Hz"))'
        )
    rate = float(rates.max(initial=0.0))
    n = max(round(window_length * rate), 1)  # (no record, no rate)
    before = round(noise_length * rate) if noise_length else 0

    chosen = {}
    for key in known:
        own = instruments[key]
        trios = (_select(lanes, comps, origin_ns, n, before) for comps in own)
        if trio := next(filter(None, trios), None):
            chosen[key] = trio
            continue
        why = _why_not(lanes, own, origin_ns, window_length)
        if noise_length and any(
            _select(lanes, comps, origin_ns, n, 0) for comps in own
        ):
            why = NO_NOISE
        missing_waveforms.setdefault(why, []).append(f"{'.'.join(key)} ({event_id})")
    if not chosen:
        return None
    if noise_length and before < 2:
        raise ValueError(
            f"noise_length: needs 2 or more samples, got {noise_length} s, {before} at "
            f"{rate} Hz"
        )
    taken = [k for trio in chosen.values() for k, *_ in trio]
    lanes.check_codes(taken)
    moved = all(u and same_units(u, "m") for u in lanes.units(taken))
    motion = "displacement" if moved else "velocity"
    advice = "the records of an event must all be velocity or all displacement"
    lanes.check_units(taken, (MOTION[motion],), advice)
    # the three components of a station need a position, and the same one
    at = np.full(len(taken), origin_ns, dtype="datetime64[ns]")
    ids = pd.DataFrame(lanes.codes(taken))
    receivers = lookup.resolve(ids, at).reshape(-1, 3)
    whole = (receivers >= 0).all(axis=1)
    split = split_positions(
        np.repeat(np.flatnonzero(whole), 3),
        lookup.channels.iloc[receivers[whole].ravel()],
    )
    names = [".".join(key) for key in chosen]
    if split:
        raise ValueError(
            "stations: all components of a station must be at one place, not those "
            f"of {', '.join(names[i] for i in split)} ({event_id})"
        )
    missing_stations.extend(f"{names[i]} ({event_id})" for i in np.flatnonzero(~whole))
    good = np.flatnonzero(whole).tolist()
    if not good:
        return None
    rows, kept = receivers[good, 0], [list(chosen.values())[i] for i in good]
    data, offset, start, used = [], [], [], []
    for trio in kept:
        data.append([lanes.samples(k)[i - before : i + n] for k, i, _ in trio])
        quiet = [lanes.samples(k)[max(first - n, 0) : first] for k, first, _ in trio]
        # (the median, as a mean would take in a transient; of the samples that
        # are there)
        quiet = [x[np.isfinite(x)] for x in quiet]
        offset.append([np.median(x) if len(x) else 0.0 for x in quiet])
        start.append(trio[0][2])
        used.extend(k for k, *_ in trio)
    samples = np.array(data, dtype=np.float64)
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
                "higher datum (settings)"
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
        data=np.ascontiguousarray(samples[..., before:]),
        noise=samples[..., :before] if before else None,
        offset=np.array(offset),
        weights=np.ascontiguousarray(weights),
        freqmin=np.ascontiguousarray(fmin, dtype=np.float64),
        freqmax=np.ascontiguousarray(fmax, dtype=np.float64),
        start=np.asarray(start, dtype=np.float64),
        channels=list(zip(*lanes.codes(used).values(), strict=True)),
        sampling_rate=float(rate),
        motion=motion,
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
    "geometry",
    "moment_tensor",
    "records",
    "rows_of",
    "trial_sources",
    "waveform_ids",
]
