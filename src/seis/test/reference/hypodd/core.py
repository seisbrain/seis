"""Double-difference relocation with a locally built HypoDD (Waldhauser).

The run files are built here from the catalog's ObsPy objects (events,
reference origins, picks and their arrivals, magnitudes) and the station
table, independently of the seis.locate.hypodd port and of the shared readers
of `seis.core.select`, so that the original programs check the
port's reading of the catalog as well as its algorithms. Shared are the
defaults (`seis.locate.hypodd.DEFAULTS`), so that both programs get the
same parameters, the event and station numbering of
`seis.core._relative`, the checks of differential time tables, and
`seis.core.tables` for the output.

The numbers the original relocates with are written in full (`.17g` gives
back every double), so that it reads the values seis uses, to its own
precision: event and station coordinates, depths and elevations, travel
times, differential times, origin time corrections and weights. Only origin
times (to 10 ms in the event file, 1 ms in the phase file), magnitudes and
the catalog errors and RMS, which pass through to the output alone, are
rounded. ph2dt writes an event.dat of its own, rounded to 1e-4 degrees
(about 10 m) and 1 m in depth; the wrapper writes its event file after ph2dt
has run. Probed on the binaries (example 1 rewritten in full, in exponent
form and with padded lines, giving the same output files): hypoDD and ph2dt
read these files list-directed, exponents and negative numbers included;
hypoDD reads lines of dt.cc, dt.ct and the event file of up to 220
characters, ph2dt lines of the phase file up to 180 and of the station file
up to 90, which the lines written here keep within.
"""

from __future__ import annotations

import datetime as dt_
import os
import re
import warnings
from collections.abc import Iterable, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.stats import chi2

from seis.core import tables as T
from seis.core._keys import id_string
from seis.core._relative import check_differential_times, event_numbers, station_codes
from seis.core._uncertainty import standard_deviation
from seis.core.stations import (
    StationLookup,
    StationsLike,
    receiver_elevation,
    split_positions,
)
from seis.exceptions import ProgramError
from seis.locate.hypodd import DEFAULTS
from seis.test.reference import km_model
from seis.test.reference._events import reference_origin
from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory

#: MAXEVE0 of the seis HypoDD build: the most events its SVD solver takes.
MAX_SVD_EVENTS = 215

__all__ = ["MAX_SVD_EVENTS", "relocate"]

_EPOCH = dt_.datetime(1970, 1, 1)
_NS = 1_000_000_000


def _write(workdir, name: str, text: str) -> None:
    with open(os.path.join(workdir, name), "w") as fh:
        fh.write(text)


def _civil(ns: int, decimals: int) -> tuple[int, int, int, int, int, float]:
    """Year, month, day, hour, minute and seconds of ``ns`` (ns since 1970)
    with the seconds rounded to ``decimals`` and carried."""
    unit = 10 ** (9 - decimals)
    ticks = (int(ns) + unit // 2) // unit
    whole, frac = divmod(ticks, 10**decimals)
    t = _EPOCH + dt_.timedelta(seconds=whole)
    return t.year, t.month, t.day, t.hour, t.minute, t.second + frac / 10**decimals


def _value(v) -> float:
    """A value to write: unknown as 0."""
    return float(v) if np.isfinite(v) else 0.0


def _finite(value) -> float:
    """A float, NaN for None."""
    return np.nan if value is None else float(value)


def _magnitude(event) -> float:
    pid = id_string(event.preferred_magnitude_id)
    for m in event.magnitudes:
        if pid and id_string(m.resource_id) == pid:
            return _finite(m.mag)
    return _finite(event.magnitudes[-1].mag) if event.magnitudes else np.nan


def _events(catalog, numbers: dict[str, int], datum: float):
    """
    The events with a complete reference origin (preferred, else last),
    read from the ObsPy objects (other catalogs converted to ObsPy): a
    DataFrame indexed by event id with number, time (int64 ns), latitude,
    longitude, depth (km below the datum), magnitude (preferred, else
    last), errors (km) and rms (s); and the ObsPy events and reference
    origins by event id.
    """
    if T.object_kind(catalog) != "obspy":
        catalog = T.to_obspy(catalog)
    rows, objects = [], {}
    # event_numbers lists the events in catalog order.
    for event_id, event in zip(numbers, T.events_of(catalog), strict=True):
        o = reference_origin(event)
        if o is None or o.time is None:
            continue
        values = [_finite(o.latitude), _finite(o.longitude), _finite(o.depth)]
        if not np.isfinite(values).all():
            continue
        unc, z_err, quality = o.origin_uncertainty, o.depth_errors, o.quality
        rows.append(
            {
                "event_id": event_id,
                "number": numbers[event_id],
                "time": o.time.ns,
                "latitude": values[0],
                "longitude": values[1],
                "depth": values[2] / 1000.0 - datum,
                "eh": _finite(None if unc is None else unc.horizontal_uncertainty),
                "eh_level": _finite(None if unc is None else unc.confidence_level),
                "ez": _finite(None if z_err is None else z_err.uncertainty),
                "ez_level": _finite(None if z_err is None else z_err.confidence_level),
                "rms": _finite(None if quality is None else quality.standard_error),
                "magnitude": _magnitude(event),
            }
        )
        objects[event_id] = (event, o)
    columns = ["event_id", "number", "time", "latitude", "longitude", "depth"]
    columns += ["eh", "eh_level", "ez", "ez_level", "rms", "magnitude"]
    ev = pd.DataFrame(rows, columns=columns)
    ev["eh"] = standard_deviation(ev["eh"], ev["eh_level"], 2) / 1e3
    ev["ez"] = standard_deviation(ev["ez"], ev["ez_level"]) / 1e3
    return ev.set_index("event_id").sort_values("number"), objects


def _event_line(e) -> str:
    y, mo, d, h, mi, s = _civil(e.time, 2)
    hs = round(s * 100)
    return (
        f"{y:04}{mo:02}{d:02}  {h:2}{mi:02}{hs:04} {e.latitude:.17g} "
        f"{e.longitude:.17g} {e.depth:.17g} {_value(e.magnitude):6.2f} "
        f"{_value(e.eh):7.2f} {_value(e.ez):7.2f} {_value(e.rms):6.2f} {e.number:10}"
    )


def _phase_header(e) -> str:
    y, mo, d, h, mi, s = _civil(e.time, 3)
    return (
        f"# {y:4} {mo:2} {d:2} {h:2} {mi:2} {s:6.3f} {e.latitude:.17g} "
        f"{e.longitude:.17g} {e.depth:.17g} {_value(e.magnitude):5.2f} "
        f"{_value(e.eh):6.2f} {_value(e.ez):6.2f} {_value(e.rms):6.2f} {e.number:10}"
    )


#: The first-arrival hints: P or S in either case, or a capital with a
#: crustal path (Pg, Sn, P*, ...).
_FIRST_ARRIVAL = re.compile(r"[PpSs]|[PS][gnbGNB*]")


class _Stations:
    """
    The stations of the run files: each network and station under one code,
    at the receiver of its first datum written (else its first channel
    listed), found by `seis.core.stations.StationLookup` where its channels
    or epochs are at several positions.
    """

    def __init__(self, stations: StationsLike):
        self._lookup = StationLookup(stations)
        table = self._lookup.channels
        keys = list(zip(table["network"], table["station"], strict=True))
        #: The channel-table row of each station.
        self.rows: dict[tuple[str, str], int] = {}
        for i, key in enumerate(keys):
            self.rows.setdefault(key, i)
        names = np.array([".".join(k) for k in keys], dtype=object)
        self._moved = set(split_positions(names, table))
        self._placed: set[tuple[str, str]] = set()
        position = table[["latitude", "longitude"]].to_numpy(np.float64)
        self._located = np.isfinite(position).all(axis=1)
        #: The station code of each station.
        self.codes = station_codes(keys, 7)

    def use(self, network, station, location, channel, time) -> bool:
        """Whether a datum of this channel at ``time`` has coordinates; the
        first of a station gives its position."""
        key = (network, station)
        if key not in self.rows:
            return False
        row = self.rows[key]
        if f"{network}.{station}" in self._moved:
            codes = pd.DataFrame(
                [[network, station, location, channel]],
                columns=["network", "station", "location", "channel"],
            )
            row = int(self._lookup._resolve_by_station(codes, [time])[0])
        if row < 0 or not self._located[row]:
            return False
        if key not in self._placed:
            self._placed.add(key)
            self.rows[key] = row
        return True

    def text(self, datum: float) -> str:
        """station.dat, the receivers' elevations from ``datum`` (km below
        sea level), as the port gives them."""
        # In the order the stations are listed.
        table = self._lookup.channels.iloc[list(self.rows.values())]
        return "".join(
            f"{self.codes[k]:<7} {lat:.17g} {lon:.17g} "
            f"{_value(z + datum * 1000.0):.17g}\n"
            for k, lat, lon, z in zip(
                self.rows,
                table["latitude"],
                table["longitude"],
                receiver_elevation(table),
                strict=True,
            )
        )


def _phase_file(events, objects, stations: _Stations) -> tuple[str, int]:
    """phase.dat of the first P and S pick per event, station and phase
    (first arrivals: no pP or PKP) at the known stations, rejected picks left
    out, read from the ObsPy events: a repeated pick resource id keeps its
    first pick (before any selection), a pick without a phase hint takes the
    phase of the last arrival of the reference origin that names it, and every
    pick that arrival's time_weight (1 without one); and the number of picks
    written."""
    text, written = [], 0
    for e in events.itertuples():
        text.append(_phase_header(e))
        event, origin = objects[e.Index]
        arrivals = {id_string(a.pick_id): a for a in origin.arrivals}
        seen, ids = set(), set()
        for pick in event.picks:
            rid = id_string(pick.resource_id)
            if rid and rid in ids:
                continue
            ids.add(rid)
            arrival = arrivals.get(rid) if rid else None
            hint = pick.phase_hint or (arrival.phase if arrival else None) or ""
            hint = hint.strip()
            wid = pick.waveform_id
            if not _FIRST_ARRIVAL.fullmatch(hint) or pick.time is None or wid is None:
                continue
            if pick.evaluation_status == "rejected":
                continue
            phase = hint[0].upper()
            key = (wid.network_code or "", wid.station_code or "")
            channel = (wid.location_code or "", wid.channel_code or "")
            if not stations.use(*key, *channel, pick.time):
                continue
            if (key, phase) in seen:
                continue
            seen.add((key, phase))
            w = _finite(arrival.time_weight if arrival else None)
            w = w if np.isfinite(w) else 1.0
            tt = (pick.time.ns - origin.time.ns) / 1e9
            code = stations.codes[key]
            text.append(f"{code:<7} {tt:.17g} {w:.17g} {phase}")
            written += 1
    return "".join(f"{line}\n" for line in text), written


def _dt_file(table, numbers, events, stations: _Stations, kind: str) -> tuple[str, int]:
    """dt.ct or dt.cc of a differential time table (rows of unknown events
    or stations dropped with a warning), a station's epoch the one open at
    the origin time of a row's first event; and the rows written."""
    table = check_differential_times(table)
    # A catalog row's travel times: its own where both are given (they must
    # agree with dt), else dt and 0, row by row (a joined table has both).
    dt = table["dt"].to_numpy(np.float64)
    tt1, tt2 = dt, np.zeros(len(dt))
    if {"travel_time_1", "travel_time_2"} <= set(table.columns):
        given = table[["travel_time_1", "travel_time_2"]].to_numpy(np.float64)
        both = np.isfinite(given).all(axis=1)
        if not (np.abs(given[both, 0] - given[both, 1] - dt[both]) <= 2e-6).all():
            raise ValueError("dt differs from travel_time_1 - travel_time_2")
        tt1 = np.where(both, given[:, 0], dt)
        tt2 = np.where(both, given[:, 1], 0.0)
    table = table.assign(tt1=tt1, tt2=tt2)
    origin = events["time"].to_dict()
    channel = table.reindex(
        columns=["network", "station", "location", "channel"], fill_value=""
    )
    keep = np.array(
        [
            e1 in origin
            and e2 in origin
            and stations.use(*codes, np.datetime64(origin[e1], "ns"))
            for e1, e2, codes in zip(
                table["event_id_1"],
                table["event_id_2"],
                channel.itertuples(index=False),
                strict=True,
            )
        ],
        dtype=bool,
    )
    if not keep.all():
        warnings.warn(
            f"{int((~keep).sum())} differential time(s) of unknown events or "
            "stations dropped",
            stacklevel=3,
        )
    table = table[keep]
    # The origin time correction (s, none where NaN or not given): dt.cc's
    # OTC of a pair (its first row's), which hypoDD subtracts from DT; a
    # catalog row's is taken off its first travel time.
    otc = (
        table["origin_time_correction"].fillna(0.0)
        if "origin_time_correction" in table.columns
        else pd.Series(0.0, index=table.index)
    )
    table = table.assign(otc=otc.to_numpy(np.float64))
    out = []
    # (A pair line per pair and correction: dt.cc has one OTC per line.)
    keys = ["event_id_1", "event_id_2", "otc"]
    for (e1, e2, otc), group in table.groupby(keys, sort=False):
        head = f"# {numbers[e1]:9} {numbers[e2]:9}"
        out.append(head if kind == "ct" else f"{head} {otc:.17g}")
        for row in group.itertuples(index=False):
            code = stations.codes[(row.network, row.station)]
            w = f"{row.weight:.17g}"
            if kind == "cc":
                out.append(f"{code:<7} {row.dt:.17g} {w} {row.phase}")
                continue
            out.append(
                f"{code:<7} {row.tt1 - row.otc:.17g} {row.tt2:.17g} {w} {row.phase}"
            )
    return "".join(f"{line}\n" for line in out), len(table)


def _hypodd_inp(files: dict, model: pd.DataFrame, data: str, opt: dict) -> str:
    """hypoDD.inp in the version 2 format."""
    iterations = opt["iterations"]
    if iterations is None:
        iterations = DEFAULTS[f"iterations_{data}"]
    # (a copy) The distance cutoffs WDCC and WDCT, m in seis, are km here;
    # seis's "off" (infinite or not positive) is hypoDD's -9, as hypoDD reads
    # other negative values as cutoffs (-0.009 changed its residuals).
    iterations = np.array(iterations, dtype=np.float64)
    iterations[:, [4, 8]] /= 1000.0
    cutoffs = iterations[:, [3, 4, 7, 8]]
    on = (cutoffs > 0) & (cutoffs < np.inf)
    iterations[:, [3, 4, 7, 8]] = np.where(on, cutoffs, -9.0)
    model = km_model(model)
    depth, vp, vs = (model[n].values for n in ("depth", "vp", "vs"))
    top = depth - depth[0]
    lines = ["hypoDD_2"]
    lines += [files.get(k) or "-" for k in ("cc", "ct", "event", "station")]
    lines += ["hypoDD.loc", "hypoDD.reloc", "hypoDD.sta", "hypoDD.res", "hypoDD.src"]
    idat = {"cc": 1, "ct": 2, "both": 3}[data]
    lines += [
        f"{idat} 3 {opt['max_centroid_distance'] / 1000.0}",
        f"{opt['min_obs_cc']} {opt['min_obs_ct']} -9 -9 -9",
        f"2 {1 if opt['solver'] == 'svd' else 2} "
        f"{1 if opt['remove_airquakes'] else 0} {len(iterations)}",
        *(
            " ".join(
                str(int(v)) if k == 0 else repr(float(v)) for k, v in enumerate(it)
            )
            for it in iterations
        ),
        "1",
        " ".join(repr(float(v)) for v in top) + " -9",
        " ".join(repr(float(v)) for v in vp) + " -9",
        " ".join(repr(float(v)) for v in vp / vs) + " -9",
        "0",
    ]
    return "".join(f"{line}\n" for line in lines)


def _read_reloc(path) -> pd.DataFrame:
    """hypoDD.reloc (ID LAT LON DEPTH X Y Z EX EY EZ YR MO DY HR MI SC MAG
    NCCP NCCS NCTP NCTS RCC RCT CID): number, latitude, longitude, depth
    (km below the datum), errors (m), time (int64 ns), rms (s; NaN for
    none) and cluster."""
    rows = []
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if not f:
                continue
            y, mo, d, h, mi = (int(v) for v in f[10:15])
            whole = (dt_.datetime(y, mo, d, h, mi) - _EPOCH) // dt_.timedelta(seconds=1)
            rcc, rct = float(f[21]), float(f[22])
            rows.append(
                {
                    "number": int(f[0]),
                    "latitude": float(f[1]),
                    "longitude": float(f[2]),
                    "depth": float(f[3]),
                    "x_error": float(f[7]),
                    "y_error": float(f[8]),
                    "z_error": float(f[9]),
                    "time": whole * _NS + round(float(f[15]) * _NS),
                    "n_cc_p": int(f[17]),
                    "n_cc_s": int(f[18]),
                    "n_ct_p": int(f[19]),
                    "n_ct_s": int(f[20]),
                    "rms_cc": rcc if rcc >= 0 else np.nan,
                    "rms_ct": rct if rct >= 0 else np.nan,
                    "cluster": int(f[23]),
                }
            )
    return pd.DataFrame(rows)


def _origins(reloc: pd.DataFrame, by_number: dict, datum: float, errors: bool):
    """New origins rows (`seis.core.tables.new_rows()`) of the
    relocated events (errors, 1.96 sigma, at 95% only from SVD; the
    horizontal ellipse scaled to hold 95% in two dimensions, as seis's)."""
    n = len(reloc)

    def error(name):
        return reloc[name].to_numpy(np.float64) if errors else np.full(n, np.nan)

    ex, ey, ez = error("x_error"), error("y_error"), error("z_error")
    # hypoDD's EX and EY are 1.96 sigma (PORTING.md); an ellipse needs both.
    to_2d = np.sqrt(chi2.ppf(0.95, 2)) / 1.96
    ex, ey = ex * to_2d, ey * to_2d
    h = np.maximum(ex, ey)

    def at_95(x):
        return np.where(np.isfinite(x), 95.0, np.nan)

    comments = [
        (
            f"HypoDD cluster {r.cluster}; {r.n_cc_p} P and {r.n_cc_s} S "
            f"cross-correlation, {r.n_ct_p} P and {r.n_ct_s} S catalog "
            "differential times (reference run)",
        )
        # itertuples gives namedtuples (the stubs say plain tuples)
        for r in cast(Iterable[Any], reloc.itertuples(index=False))
    ]
    return T.new_rows(
        "origins",
        "hypodd",
        event_id=np.array([by_number[i] for i in reloc["number"]], dtype=object),
        time=reloc["time"].to_numpy(np.int64).view("datetime64[ns]"),
        latitude=reloc["latitude"].to_numpy(np.float64),
        longitude=reloc["longitude"].to_numpy(np.float64),
        depth=(reloc["depth"].to_numpy(np.float64) + datum) * 1000.0,
        depth_type="from location",
        horizontal_uncertainty=h,
        min_horizontal_uncertainty=np.minimum(ex, ey),
        max_horizontal_uncertainty=h,
        azimuth_max_horizontal_uncertainty=np.where(
            np.isfinite(h), np.where(ex >= ey, 90.0, 0.0), np.nan
        ),
        preferred_description=np.where(
            np.isfinite(h), "uncertainty ellipse", np.array(None)
        ).astype(object),
        confidence_level=at_95(h),
        depth_uncertainty=ez,
        depth_confidence_level=at_95(ez),
        comments=comments,
    )


def relocate(
    catalog,
    stations: StationsLike,
    velocity_model: pd.DataFrame,
    *,
    catalog_dt: pd.DataFrame | None = None,
    cross_dt: pd.DataFrame | None = None,
    use_catalog: bool | None = None,
    min_weight: float | None = None,
    max_pair_station_distance: float | None = None,
    max_separation: float | None = None,
    max_neighbors: int | None = None,
    min_links: int | None = None,
    min_observations: int | None = None,
    max_observations: int | None = None,
    max_centroid_distance: float | None = None,
    min_obs_cc: int | None = None,
    min_obs_ct: int | None = None,
    solver: str | None = None,
    iterations: Sequence[Sequence[float]] | None = None,
    remove_airquakes: bool | None = None,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = None,
):
    """
    Relocate a catalog with HypoDD.

    The catalog (an ObsPy or pydantic Catalog, the latter
    converted to ObsPy) is read from its objects as
    `seis.locate.hypodd.relocate()` reads it, but by code of its own: the
    events with a complete reference origin (preferred, else last), each
    station at its first channel, and the first P and S pick per event,
    station and phase (a pick without a phase hint takes that of the last
    arrival of the reference origin that names it), weighted by the
    time_weight of that arrival, else 1; weights are written so that a
    negative one (ph2dt's flag of a pick to use always) keeps its sign.
    The top of the velocity model
    is the datum of depths and station elevations. The parameters mean
    the same, with the same defaults (`seis.locate.hypodd.DEFAULTS`).
    Catalog differential times are made by ph2dt from the picks, unless
    ``catalog_dt`` gives them or ``use_catalog`` is False; waveform
    cross-correlation differential times can be added with ``cross_dt``.
    Events are numbered by `seis.core._relative.event_numbers()`.

    HypoDD is not bundled in seis wheels because its license does not allow
    redistribution of modified code; build it locally with
    ``SEIS_HYPODD=ON pip install seis --no-binary seis`` (see README).

    Parameters
    ----------
    catalog
        Events with reference origins and, for catalog data, P and S picks.
    stations
        Inventory or DataFrame with the station coordinates.
    velocity_model
        Layered model (constant velocity layers, depths of layer tops).
    catalog_dt, cross_dt
        Optional catalog and cross-correlation differential times
        (`seis.core._relative` tables). Catalog rows take their
        travel_time_1 and travel_time_2 columns when given, else dt and 0.
    use_catalog
        Use catalog differential times (default True); False relocates
        with ``cross_dt`` alone (IDAT).
    min_weight, max_pair_station_distance, max_separation, max_neighbors,
    min_links, min_observations, max_observations
        As in `seis.locate.hypodd.ph2dt_differential_times()` (lengths in m).
    max_centroid_distance, min_obs_cc, min_obs_ct, iterations, remove_airquakes
        As in `seis.locate.hypodd.relocate()` (lengths in m).
    solver
        "svd" or "lsqr"; by default as `seis.locate.hypodd.relocate()`
        chooses. SVD takes at most `MAX_SVD_EVENTS` events.
    workdir
        Directory in which to keep the run files; a temporary one is used
        and deleted when None.
    timeout
        Seconds after which each program run is aborted.

    Returns
    -------
    The catalog (`seis.core.tables.output_results()`, of the input's
    kind) in which every relocated event has a new preferred origin; the
    other events are unchanged.
    """
    use_catalog = True if use_catalog is None else use_catalog
    if not use_catalog and cross_dt is None:
        raise ValueError("give cross_dt or use catalog picks")
    ph2dt_opt = {
        k: DEFAULTS["ph2dt"][k] if v is None else v
        for k, v in {
            "min_weight": min_weight,
            "max_pair_station_distance": max_pair_station_distance,
            "max_separation": max_separation,
            "max_neighbors": max_neighbors,
            "min_links": min_links,
            "min_observations": min_observations,
            "max_observations": max_observations,
        }.items()
    }
    # ph2dt.inp's order; MAXDIST and MAXSEP (m in seis) in km
    ph2dt_values = [
        v / 1000.0 if k in ("max_pair_station_distance", "max_separation") else v
        for k, v in ph2dt_opt.items()
    ]
    opt = {
        "max_centroid_distance": DEFAULTS.value(
            "max_centroid_distance", max_centroid_distance
        ),
        "min_obs_cc": DEFAULTS.value("min_obs_cc", min_obs_cc),
        "min_obs_ct": DEFAULTS.value("min_obs_ct", min_obs_ct),
        "remove_airquakes": DEFAULTS.value("remove_airquakes", remove_airquakes),
        "iterations": iterations,
    }
    datum = float(km_model(velocity_model)["depth"].values[0])
    # For the output only: the picks are read from the objects, and the
    # output (of the catalog's object kind) keeps the catalog's.
    tables = T.to_tables(catalog, read_picks=False)
    numbers = event_numbers(catalog)
    events, objects = _events(catalog, numbers, datum)
    n = len(events)
    if solver is None:
        solver = "svd" if n <= DEFAULTS["auto_svd_events"] else "lsqr"
    if solver not in ("svd", "lsqr"):
        raise ValueError("solver must be 'svd' or 'lsqr'")
    if solver == "svd" and n > MAX_SVD_EVENTS:
        raise ValueError(
            f"the HypoDD build's SVD takes at most {MAX_SVD_EVENTS} events"
        )
    opt["solver"] = solver
    stas = _Stations(stations)
    with working_directory(workdir) as wd:
        _write(
            wd, "event.dat", "".join(f"{_event_line(e)}\n" for e in events.itertuples())
        )
        files = {"event": "event.dat", "station": "station.dat"}
        if use_catalog and catalog_dt is None:
            text, _ = _phase_file(events, objects, stas)
            _write(wd, "phase.dat", text)
            _write(wd, "station.dat", stas.text(datum))
            _write(
                wd,
                "ph2dt.inp",
                "* ph2dt.inp\n* station file:\nstation.dat\n* phase file:\n"
                "phase.dat\n* MINWGHT MAXDIST MAXSEP MAXNGH MINLNK MINOBS MAXOBS\n"
                + " ".join(str(v) for v in ph2dt_values)
                + "\n",
            )
            run_program("ph2dt", ["ph2dt.inp"], cwd=wd, timeout=timeout)
            path = os.path.join(wd, "dt.ct")
            if os.path.exists(path) and os.path.getsize(path):
                files["ct"] = "dt.ct"
        elif use_catalog:
            text, rows = _dt_file(catalog_dt, numbers, events, stas, "ct")
            _write(wd, "dt.ct", text)
            if rows:
                files["ct"] = "dt.ct"
        if cross_dt is not None:
            text, rows = _dt_file(cross_dt, numbers, events, stas, "cc")
            _write(wd, "dt.cc", text)
            if rows:
                files["cc"] = "dt.cc"
        if "ct" not in files and "cc" not in files:
            raise ValueError("no differential time data to relocate with")
        # After ph2dt, which writes an event.dat of its own, with coordinates
        # rounded to 1e-4 degrees and depths to 1 m.
        _write(
            wd, "event.dat", "".join(f"{_event_line(e)}\n" for e in events.itertuples())
        )
        data = (
            "both"
            if "ct" in files and "cc" in files
            else next(k for k in ("ct", "cc") if k in files)
        )
        if "ct" not in files:
            opt["min_obs_ct"] = 0
        _write(wd, "station.dat", stas.text(datum))
        _write(wd, "hypoDD.inp", _hypodd_inp(files, velocity_model, data, opt))
        proc = run_program("hypoDD", ["hypoDD.inp"], cwd=wd, timeout=timeout)
        out = os.path.join(wd, "hypoDD.reloc")
        if not os.path.exists(out):
            raise ProgramError("hypoDD", proc.returncode, proc.stdout, proc.stderr)
        reloc = _read_reloc(out)
    by_number = {v: k for k, v in numbers.items()}
    reloc = reloc[reloc["number"].isin(list(by_number))] if len(reloc) else reloc
    results = {}
    if len(reloc):
        results["origins"] = _origins(reloc, by_number, datum, solver == "svd")
    return T.output_results(catalog, tables, results)
