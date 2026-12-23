"""Relative relocation of earthquake clusters with GrowClust."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Iterable
from typing import Any, cast

import numpy as np
import pandas as pd
from obspy import Catalog, Inventory, UTCDateTime
from obspy.core.event import OriginUncertainty, QuantityError

import seis
from seis.core import to_catalog
from seis.core._relative import (
    check_differential_times,
    event_numbers,
    station_codes,
)
from seis.core.velocity import _nodes
from seis.exceptions import ProgramError
from seis.test.reference import km_model
from seis.test.reference._events import attach_origin, make_origin, reference_origin
from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory

PROGRAM = "growclust"

#: The parameters of the control file that `relocate()` takes in ``settings``,
#: and their values without them: the rewrite's (None: `control_file()` works
#: it out from the events and stations).
CONTROL = {
    "vpvs_factor": 1.732,
    "rayparam_min": 0.0,
    "tt_dep0": 0.0,
    "tt_dep1": None,
    "tt_ddep": None,
    "tt_del0": 0.0,
    "tt_del1": None,
    "tt_ddel": None,
    "rpsavgmin": 0.0,
    "rmincut": 0.0,
    "iponly": 0,
}

#: Those of the namelist (``&growclust_params``). One that isn't given is not
#: written: the value compiled into grow_params.f90 applies.
NAMELIST = (
    "distmax",
    "distmax2",
    "nclustshiftmin",
    "hshiftmax",
    "vshiftmax",
    "rmedmax",
    "boxwid",
    "nit",
    "irelonorm",
    "tdifmax",
    "samp_type",
)

#: The lengths among the settings: given in m, written in km.
_LENGTHS = {"distmax", "distmax2", "hshiftmax", "vshiftmax", "boxwid"}

#: Limits compiled into growclust (vendor/growclust/SRC).
MAX_DEPTH_NODES = 201
MAX_DISTANCE_NODES = 501
MAX_BOOTSTRAP = 100

CATALOG_COLUMNS = [
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "second",
    "evid",
    "latitude",
    "longitude",
    "depth",
    "magnitude",
    "qid",
    "cluster",
    "n_branch",
    "n_pairs",
    "n_diff_p",
    "n_diff_s",
    "rms_p",
    "rms_s",
    "eh",
    "ez",
    "et",
    "latitude_cat",
    "longitude_cat",
    "depth_cat",
]


def read_catalog(path) -> pd.DataFrame:
    """Read a GrowClust relocated catalog (out.growclust_cat) file."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=CATALOG_COLUMNS)
    return df


def _magnitude(event) -> float:
    mag = event.preferred_magnitude() or (
        event.magnitudes[0] if event.magnitudes else None
    )
    return mag.mag if mag is not None and mag.mag is not None else 0.0


def _code(value) -> str:
    """A network or station code as text; missing (None, NaN) is ""."""
    return "" if value is None or pd.isna(value) else str(value)


def _number(value) -> float:
    """A coordinate as a float; missing (None, NaN) is NaN."""
    return math.nan if value is None or pd.isna(value) else float(value)


def _station_rows(stations) -> pd.DataFrame:
    """
    One row per network and station: network, station, latitude,
    longitude, elevation (m, the sensor's: less the burial depth), from
    the first channel (row) listed for it, or an Inventory station's own
    coordinates when it has no channel.
    Missing codes are "" and missing coordinates NaN. Read directly from
    the Inventory or DataFrame, independently of `seis.core.stations`,
    which the rewrite uses.
    """
    rows = {}
    if isinstance(stations, seis.Inventory):
        stations = stations.to_obspy()
    if isinstance(stations, Inventory):
        for net in stations:
            for sta in net:
                item = sta.channels[0] if sta.channels else sta
                depth = getattr(item, "depth", None) or 0.0
                rows.setdefault(
                    (_code(net.code), _code(sta.code)),
                    (item.latitude, item.longitude, _number(item.elevation) - depth),
                )
    elif isinstance(stations, pd.DataFrame):
        for r in stations.itertuples(index=False):
            depth = getattr(r, "depth", 0.0)
            depth = 0.0 if pd.isna(depth) else depth
            rows.setdefault(
                (_code(r.network), _code(r.station)),
                (r.latitude, r.longitude, _number(r.elevation) - depth),
            )
    else:
        raise TypeError("stations must be an Inventory or a pandas DataFrame")
    return pd.DataFrame(
        [(*key, *map(_number, value)) for key, value in rows.items()],
        columns=["network", "station", "latitude", "longitude", "elevation"],
    )


#: Events per block of `_max_distance_km()` (memory: block x stations).
_DISTANCE_BLOCK = 4096


def _max_distance_km(events, coords) -> float:
    """Largest epicentral distance (km, 6371 km sphere) between an event
    and a station, from (latitude, longitude) pairs, ignoring NaN
    coordinates (0 when none are left), in blocks of events."""
    e = np.radians(np.array(events, dtype=float).reshape(-1, 2))
    s = np.radians(np.array(list(coords), dtype=float).reshape(-1, 2))
    lat2, lon2 = s[:, 0], s[:, 1]
    best = 0.0
    for k in range(0, len(e), _DISTANCE_BLOCK):
        lat1, lon1 = e[k : k + _DISTANCE_BLOCK, :1], e[k : k + _DISTANCE_BLOCK, 1:]
        h = (
            np.sin((lat2 - lat1) / 2) ** 2
            + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
        )
        d = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
        if np.isfinite(d).any():
            best = max(best, float(np.nanmax(d)))
    return best


def datum_model(velocity_model: pd.DataFrame, datum_km: float) -> pd.DataFrame:
    """
    The part of a layered model (depths km below sea level) below the datum
    (km above sea level), starting at it: the layer the datum lies in
    starts at the datum, so a model starting below the datum has its top
    layer extended up to it, and layers above it are dropped.
    """
    model = km_model(velocity_model)
    top = -datum_km
    tops = [float(d) for d in model["depth"].values]
    # The last layer starting at or above the datum (the first if none).
    first = max([k for k, d in enumerate(tops) if d <= top], default=0)
    below = model[first:].reset_index(drop=True)
    below.loc[0, "depth"] = top
    return below


def write_inputs(
    workdir,
    catalog: Catalog,
    stations: seis.Inventory | Inventory | pd.DataFrame,
    differential_times: pd.DataFrame,
    velocity_model: pd.DataFrame,
    fill_cc: float | None = None,
) -> tuple[dict[str, int], float, float]:
    """
    Write the event list, station list, cross-correlation data and velocity
    model. Returns the event numbers by event id (as
    `seis.core._relative.event_numbers()` gives them), and the maximum
    event depth and station distance (km) used to size the travel-time
    tables.

    The model's depths are km below sea level. GrowClust reads its model in
    depths below its datum, the mean elevation of the listed stations
    (station list format 2), so the model is written shifted to that datum:
    its top layer extended up to the datum, or the part above the datum
    cut off (see `datum_model()`).

    The numbers the original relocates with are written in full (`.17g`
    gives back every double), so that it reads the values seis uses, to
    its own precision; it reads them list-directed. Only origin seconds
    (to 0.1 ms) and magnitudes (to 0.01) are rounded, which pass through to
    the output alone.

    An event whose reference origin lacks a time, latitude, longitude or
    depth is left out of the event list, and its differential times with
    it (the original stops at a pair it has no event for), as
    `seis.locate.growclust.relocate()` leaves it out. The stations are those
    of the other differential times: GrowClust's datum is their mean
    elevation.
    """
    numbers = event_numbers(catalog)
    dt = check_differential_times(differential_times)
    # GrowClust's rxcor (which min_cc selects on) is the correlation
    # coefficient as given, or fill_cc where there is none, never weight.
    # Computed here, not by the rewrite's code, so that the oracle checks its
    # mapping.
    dt = dt.assign(rxcor=dt["cc"] if "cc" in dt.columns else np.nan)
    if fill_cc is not None:
        dt = dt.fillna({"rxcor": fill_cc})
    if dt["rxcor"].isna().any():
        raise ValueError("cc is missing in some rows: give fill_cc")
    depths, located, listed = [], [], set()
    with open(os.path.join(workdir, "evlist.txt"), "w") as fh:
        for event, (key, number) in zip(catalog, numbers.items(), strict=True):
            origin = reference_origin(event)
            if (
                origin is None
                or origin.time is None
                or origin.latitude is None
                or origin.longitude is None
                or origin.depth is None
            ):
                continue
            listed.add(key)
            t = origin.time
            depth = origin.depth / 1000.0
            depths.append(depth)
            located.append((origin.latitude, origin.longitude))
            sec = t.second + t.microsecond / 1e6
            fh.write(
                f"{t.year} {t.month} {t.day} {t.hour} {t.minute} {sec:.4f} "
                f"{origin.latitude:.17g} {origin.longitude:.17g} {depth:.17g} "
                f"{_magnitude(event):.2f} 0.0 0.0 0.0 "
                f"{number}\n"
            )
    dt = dt[dt["event_id_1"].isin(listed) & dt["event_id_2"].isin(listed)]
    stas = _station_rows(stations)
    used = set(zip(dt["network"], dt["station"], strict=True))
    stas = stas[
        [(n, s) in used for n, s in zip(stas["network"], stas["station"], strict=True)]
    ]
    missing = used - set(zip(stas["network"], stas["station"], strict=True))
    if missing:
        warnings.warn(
            f"No coordinates for {len(missing)} station(s); their differential "
            f"times are dropped: {sorted(missing)[:10]}",
            stacklevel=3,
        )
        keep = [
            (n, s) not in missing
            for n, s in zip(dt["network"], dt["station"], strict=True)
        ]
        dt = dt[keep]
    codes = station_codes(zip(stas["network"], stas["station"], strict=True), 5)
    coords, elevations = {}, []
    with open(os.path.join(workdir, "stlist.txt"), "w") as fh:
        for row in stas.itertuples(index=False):
            code = codes[(row.network, row.station)]
            coords[code] = (row.latitude, row.longitude)
            elevations.append(row.elevation)
            fh.write(
                f"{code} {row.latitude:.17g} {row.longitude:.17g} "
                f"{row.elevation:.17g}\n"
            )

    # The time written is dt less any origin time correction (which the
    # original does not read).
    otc = (
        dt["origin_time_correction"].fillna(0.0).to_numpy(dtype=float)
        if "origin_time_correction" in dt.columns
        else 0.0
    )
    dt = dt.assign(dt=dt["dt"] - otc)
    # READ_XCORDATA reads dt and rxcor list-directed from lines of up to
    # 100 characters. Rounding rxcor to four decimals reorders near-tied
    # pairs, and with them which mergers the original accepts.
    with open(os.path.join(workdir, "xcordata.txt"), "w") as fh:
        for (e1, e2), group in dt.groupby(["event_id_1", "event_id_2"], sort=False):
            fh.write(f"# {numbers[e1]} {numbers[e2]} 0.0\n")
            for row in group.itertuples(index=False):
                fh.write(
                    f"{codes[(row.network, row.station)]} {row.dt:.17g} "
                    f"{row.rxcor:.17g} {row.phase}\n"
                )

    # GrowClust's datum: the mean elevation (km) of the listed stations
    # (its MEAN of slelevs; 0 for none). A NaN elevation makes the
    # original's datum NaN, so only finite ones count here.
    finite = [e for e in elevations if math.isfinite(e)]
    datum_km = sum(finite) / len(finite) / 1000.0 if finite else 0.0
    bottom = max(
        max(depths, default=10.0) * 2 + 20.0,
        float(velocity_model["depth"].values[-1]) / 1000.0 + 10.0,
    )
    model = datum_model(velocity_model, datum_km)
    depth, vp = _nodes(model, bottom, "P")
    _, vs = _nodes(model, bottom, "S")
    with open(os.path.join(workdir, "vzmodel.txt"), "w") as fh:
        for d, p, s in zip(depth + datum_km, vp, vs, strict=True):
            fh.write(f"{d:.17g} {p:.17g} {s:.17g}\n")
    return (
        numbers,
        max(depths, default=10.0),
        _max_distance_km(located, coords.values()),
    )


def control_file(max_depth: float, max_distance: float, values: dict) -> str:
    """
    Return the GrowClust control (.inp) file: ``max_depth`` and
    ``max_distance`` in km (as `write_inputs()` returns them), which size the
    travel-time tables, and the ``values`` of its parameters by the options
    and ``settings`` of `relocate()`, in seis's units (m, s/m), written in
    GrowClust's km and s/km.
    """
    v: dict = {**CONTROL, **values}
    dep1 = math.ceil(max_depth * 1.5 + 10.0)
    del1 = math.ceil(max_distance + 20.0)
    table = {
        "tt_dep1": dep1,
        "tt_ddep": max(0.5, math.ceil(dep1 / (MAX_DEPTH_NODES - 1) * 10) / 10),
        "tt_del1": del1,
        "tt_ddel": max(1.0, math.ceil(del1 / (MAX_DISTANCE_NODES - 1) * 10) / 10),
    }
    given = {k: x for k, x in v.items() if k.startswith("tt_") and x is not None}
    table |= {k: x / 1000.0 for k, x in given.items()}
    lines = [
        "* seis GrowClust run",
        "1",
        "evlist.txt",
        "2",
        "stlist.txt",
        "1 12",
        "xcordata.txt",
        "vzmodel.txt",
        "vzfine.txt",
        "tt.pg",
        "tt.sg",
        f"{v['vpvs_factor']} {v['rayparam_min'] * 1000.0}",
        "{tt_dep0} {tt_dep1} {tt_ddep}".format(**table),
        "{tt_del0} {tt_del1} {tt_ddel}".format(**table),
        f"{v['min_cc']} {v['max_station_distance'] / 1000.0} {v['max_rms']}",
        f"{v['rpsavgmin']} {v['rmincut']} {v['min_obs']} {v['iponly']}",
        f"{v['n_bootstrap']} 1",
        "out.growclust_cat",
        "out.growclust_clust",
        "out.growclust_log",
        "out.growclust_boot",
    ]
    return "\n".join(lines) + "\n"


def relocate(
    catalog: Catalog,
    stations: seis.Inventory | Inventory | pd.DataFrame,
    velocity_model: pd.DataFrame,
    *,
    differential_times: pd.DataFrame,
    fill_cc: float | None = None,
    min_cc: float = 0.6,
    max_station_distance: float = 80_000.0,
    max_rms: float = 0.2,
    min_obs: int = 0,
    n_bootstrap: int = 0,
    seed: int = 0,
    settings: dict | None = None,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = None,
) -> Catalog:
    """
    Relocate a catalog with the original GrowClust (Trugman & Shearer, 2017).

    Parameters
    ----------
    catalog
        An ObsPy catalog. The starting locations are the events' reference
        origins (the preferred one if the event holds it, else the last).
    stations
        Inventory or DataFrame with the station coordinates (the first
        channel or row of a station). Station elevations are used: event
        depths are taken relative to the mean station elevation (the
        datum, station list format 2) during relocation.
    velocity_model
        Layered model used to compute travel-time tables, depths in m
        below sea level and velocities in m/s as everywhere in seis. It
        is written to GrowClust in km below the datum, its top layer
        extended up to the datum or the part above it cut off, as
        `seis.locate.growclust.relocate()` does (`datum_model()`).
    differential_times
        Table with columns event_id_1, event_id_2 (event ids as
        `seis.core._relative.event_numbers()` names them), network,
        station, location, channel, phase (P/S), dt (travel time 1 minus
        travel time 2, s), weight and kind (not read), and optionally cc, the
        cross-correlation coefficient that GrowClust reads as rxcor (as
        given), and origin_time_correction (s, subtracted from
        dt; NaN none). Unlike the rewrite, no ``cc`` value is refused: the
        original reads what it is given. See
        `seis.locate.catalog_differential_times()`.
    fill_cc, min_cc, max_station_distance, max_rms, min_obs, n_bootstrap, seed
        As in `seis.locate.growclust.relocate()`: rmin, delmax, rmsmax,
        ngoodmin, nboot (at most 100) and iseed of GrowClust.
    settings
        As in `seis.locate.growclust.relocate()`, and three that seis has
        not, as rows of the table are left out instead: ``rmincut``,
        ``iponly`` and ``tdifmax``.
    workdir
        Directory in which to keep the run files; a temporary one is used
        and deleted when None.
    timeout
        Seconds after which the run is aborted.

    Returns
    -------
    A copy of the catalog in which every relocated event (part of a
    cluster) has a new preferred origin. Cluster membership and residuals
    are stored in origin comments. Unrelocated events are unchanged.
    """
    control = dict(settings or {})
    namelist = {k: control.pop(k) for k in NAMELIST if k in control}
    namelist = {k: v / 1000.0 if k in _LENGTHS else v for k, v in namelist.items()}
    if seed:
        namelist["iseed"] = seed
    if unknown := sorted(set(control) - set(CONTROL)):
        raise ValueError(f"settings: no {unknown}")
    control |= dict(
        min_cc=min_cc,
        max_station_distance=max_station_distance,
        max_rms=max_rms,
        min_obs=min_obs,
        n_bootstrap=n_bootstrap,
    )
    if not 0 <= n_bootstrap <= MAX_BOOTSTRAP:
        raise ValueError(f"n_bootstrap must be between 0 and {MAX_BOOTSTRAP}")
    catalog = to_catalog(catalog)  # (a copy, to add origins to)
    with working_directory(workdir) as wd:
        _, max_depth, max_distance = write_inputs(
            wd, catalog, stations, differential_times, velocity_model, fill_cc
        )
        with open(os.path.join(wd, "growclust.inp"), "w") as fh:
            fh.write(control_file(max_depth, max_distance, control))
        args = ["growclust.inp"]
        if namelist:
            with open(os.path.join(wd, "params.nml"), "w") as fh:
                fh.write("&growclust_params\n")
                for key, value in namelist.items():
                    fh.write(f"  {key} = {value}\n")
                fh.write("/\n")
            args.append("params.nml")
        proc = run_program("growclust", args, cwd=wd, timeout=timeout)
        out = os.path.join(wd, "out.growclust_cat")
        if not os.path.exists(out) or os.path.getsize(out) == 0:
            raise ProgramError("growclust", proc.returncode, proc.stdout, proc.stderr)
        result = read_catalog(out)
    _add_origins(catalog, result, n_bootstrap)
    return catalog


def _add_origins(catalog: Catalog, result: pd.DataFrame, n_bootstrap: int) -> None:
    # itertuples gives namedtuples (the stubs say plain tuples)
    for row in cast(Iterable[Any], result.itertuples(index=False)):
        if not 1 <= row.evid <= len(catalog):
            continue
        if row.n_branch <= 1:
            continue  # not relocated
        time = UTCDateTime(
            int(row.year), int(row.month), int(row.day), int(row.hour), int(row.minute)
        ) + float(row.second)
        origin = make_origin(
            PROGRAM,
            time=time,
            latitude=float(row.latitude),
            longitude=float(row.longitude),
            depth=float(row.depth) * 1000.0,
            comments=[
                f"GrowClust cluster {row.cluster} with {row.n_branch} events; "
                f"{row.n_pairs} pairs, {row.n_diff_p} P and {row.n_diff_s} S "
                f"differential times; rms P {row.rms_p:.3f} s, rms S {row.rms_s:.3f} s"
            ],
            depth_type="from location",
        )
        if n_bootstrap > 0 and row.eh >= 0:
            origin.origin_uncertainty = OriginUncertainty(
                horizontal_uncertainty=float(row.eh) * 1000.0,
                preferred_description="horizontal uncertainty",
            )
            origin.depth_errors = QuantityError(uncertainty=float(row.ez) * 1000.0)
            origin.time_errors = QuantityError(uncertainty=float(row.et))
        attach_origin(catalog[row.evid - 1], origin)
