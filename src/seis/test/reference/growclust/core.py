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
from seis.core import to_catalog, to_obspy
from seis.core._relative import (
    check_differential_times,
    event_numbers,
    station_codes,
)
from seis.core.velocity import check_layered_model, layer_nodes, layered_model
from seis.exceptions import ProgramError
from seis.test.reference import km_model
from seis.test.reference._events import attach_origin, make_origin, reference_origin
from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory
from seis.warnings import MissingCorrelationWarning

PROGRAM = "growclust"

#: Values written to the control file for keywords given as None (those of
#: the rewrite, `seis.locate.growclust.DEFAULTS`, in seis's units: m and
#: s/m). The namelist parameters (``distmax`` ... ``samp_type``) given as
#: None are not written, so the values compiled into grow_params.f90 apply.
DEFAULTS = {
    "min_cc": 0.6,
    "max_pair_station_distance": 80000.0,
    "max_rms": 0.2,
    "min_pair_cc": 0.0,
    "min_cc_keep": 0.0,
    "min_good": 0,
    "p_only": False,
    "n_bootstrap": 0,
    "min_ray_parameter": 0.0,
}

#: The namelist (``&growclust_params``) name of each flat keyword.
NAMELIST = {
    "distmax": "distmax",
    "distmax2": "distmax2",
    "nclustshiftmin": "nclustshiftmin",
    "hshiftmax": "hshiftmax",
    "vshiftmax": "vshiftmax",
    "rmedmax": "rmedmax",
    "boxwid": "boxwid",
    "n_iterations": "nit",
    "norm": "irelonorm",
    "tdifmax": "tdifmax",
    "seed": "iseed",
    "samp_type": "samp_type",
}

#: The namelist keywords that are lengths: given in m, written in km.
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
    return layered_model(
        np.array([top, *tops[first + 1 :]]),
        model["vp"].values[first:],
        model["vs"].values[first:],
        name=model.attrs.get("name", "seis"),
    )


def write_inputs(
    workdir,
    catalog: Catalog,
    stations: seis.Inventory | Inventory | pd.DataFrame,
    differential_times: pd.DataFrame,
    velocity_model: pd.DataFrame,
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
    if "cc" not in dt.columns:
        if len(dt):
            warnings.warn(
                f"the {len(dt)} differential time(s) have no cc column, so "
                "GrowClust's rxcor is set to 1.0 for all of them",
                MissingCorrelationWarning,
                stacklevel=2,
            )
        dt = dt.assign(cc=np.nan)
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

    # GrowClust's rxcor (which min_cc selects on) is the correlation
    # coefficient as given, or 1.0 where none was measured (NaN), never
    # weight; the time written is dt less any origin time correction (which
    # the original does not read). Computed here, not by the rewrite's code,
    # so that the oracle checks its mapping.
    cc = dt["cc"].to_numpy(dtype=float)
    otc = (
        dt["origin_time_correction"].fillna(0.0).to_numpy(dtype=float)
        if "origin_time_correction" in dt.columns
        else 0.0
    )
    dt = dt.assign(rxcor=np.where(np.isnan(cc), 1.0, cc), dt=dt["dt"] - otc)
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
    depth, vp = layer_nodes(model, bottom, "P")
    _, vs = layer_nodes(model, bottom, "S")
    with open(os.path.join(workdir, "vzmodel.txt"), "w") as fh:
        for d, p, s in zip(depth + datum_km, vp, vs, strict=True):
            fh.write(f"{d:.17g} {p:.17g} {s:.17g}\n")
    return (
        numbers,
        max(depths, default=10.0),
        _max_distance_km(located, coords.values()),
    )


def control_file(
    max_depth: float,
    max_distance: float,
    *,
    min_cc: float,
    max_pair_station_distance: float,
    max_rms: float,
    min_pair_cc: float,
    min_cc_keep: float,
    min_good: int,
    p_only: bool,
    n_bootstrap: int,
    vp_vs: float,
    min_ray_parameter: float,
) -> str:
    """Return the GrowClust control (.inp) file: ``max_depth`` and
    ``max_distance`` in km (as `write_inputs()` returns them),
    ``max_pair_station_distance`` in m and ``min_ray_parameter`` in s/m (seis's
    units), written in GrowClust's km and s/km."""
    dep1 = math.ceil(max_depth * 1.5 + 10.0)
    ddep = max(0.5, math.ceil(dep1 / (MAX_DEPTH_NODES - 1) * 10) / 10)
    del1 = math.ceil(max_distance + 20.0)
    ddel = max(1.0, math.ceil(del1 / (MAX_DISTANCE_NODES - 1) * 10) / 10)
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
        f"{vp_vs} {min_ray_parameter * 1000.0}",
        f"0.0 {dep1} {ddep}",
        f"0.0 {del1} {ddel}",
        f"{min_cc} {max_pair_station_distance / 1000.0} {max_rms}",
        f"{min_pair_cc} {min_cc_keep} {min_good} {1 if p_only else 0}",
        f"{n_bootstrap} 1",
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
    min_cc: float | None = None,
    max_pair_station_distance: float | None = None,
    max_rms: float | None = None,
    min_pair_cc: float | None = None,
    min_cc_keep: float | None = None,
    min_good: int | None = None,
    p_only: bool | None = None,
    n_bootstrap: int | None = None,
    min_ray_parameter: float | None = None,
    distmax: float | None = None,
    distmax2: float | None = None,
    nclustshiftmin: int | None = None,
    hshiftmax: float | None = None,
    vshiftmax: float | None = None,
    rmedmax: float | None = None,
    boxwid: float | None = None,
    n_iterations: int | None = None,
    norm: int | None = None,
    tdifmax: float | None = None,
    seed: int | None = None,
    samp_type: int | None = None,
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
        travel time 2, s), weight (not read), and optionally cc, the
        cross-correlation coefficient that GrowClust reads as rxcor (as
        given; 1.0 where NaN, none measured, or the column is missing,
        which also warns), and origin_time_correction (s, subtracted from
        dt; NaN none). Unlike the rewrite, no ``cc`` value is refused: the
        original reads what it is given. See
        `seis.locate.catalog_differential_times()`.
    min_cc, max_pair_station_distance, max_rms
        rmin, delmax and rmsmax of GrowClust: the correlation and station
        distance (m) used for event-pair similarity, and the maximum RMS
        residual allowed for a cluster merge.
    min_pair_cc, min_cc_keep, min_good, p_only
        Data cutoffs (rpsavgmin, rmincut, ngoodmin, iponly).
    n_bootstrap
        Number of bootstrap resamples (at most 100) for location errors.
    min_ray_parameter
        Minimum P ray parameter (s/m) for the travel-time tables, to avoid
        predicting head waves (rayparam_min; negative selects 1/7.5 s/km).
    distmax, distmax2, nclustshiftmin, hshiftmax, vshiftmax, rmedmax, boxwid, ...
        ``n_iterations``, ``norm``, ``tdifmax``, ``seed`` and ``samp_type`` too:
        The algorithm parameters compiled into grow_params.f90 (``norm`` is
        irelonorm, ``seed`` iseed, ``n_iterations`` nit), written to a namelist when
        given; lengths in m, written in km.
    workdir
        Directory in which to keep the run files; a temporary one is used
        and deleted when None.
    timeout
        Seconds after which the run is aborted.

    None takes the default: `DEFAULTS` for the control-file values,
    the compiled value for the namelist ones (the rewrite's defaults,
    `seis.locate.growclust.DEFAULTS`, are the same).

    Returns
    -------
    A copy of the catalog in which every relocated event (part of a
    cluster) has a new preferred origin. Cluster membership and residuals
    are stored in origin comments. Unrelocated events are unchanged.
    """
    given = {k: v for k, v in locals().items() if k in DEFAULTS}
    control: dict[str, Any] = {
        k: DEFAULTS[k] if v is None else v for k, v in given.items()
    }
    namelist = {
        NAMELIST[k]: v / 1000.0 if k in _LENGTHS else v
        for k, v in locals().items()
        if k in NAMELIST and v is not None
    }
    if not 0 <= control["n_bootstrap"] <= MAX_BOOTSTRAP:
        raise ValueError(f"n_bootstrap must be between 0 and {MAX_BOOTSTRAP}")
    catalog = to_obspy(catalog)  # (an ordinary copy, to add origins to)
    with working_directory(workdir) as wd:
        _, max_depth, max_distance = write_inputs(
            wd, catalog, stations, differential_times, velocity_model
        )
        model = check_layered_model(velocity_model)
        vp_vs = float((model["vp"].values / model["vs"].values).mean())
        with open(os.path.join(wd, "growclust.inp"), "w") as fh:
            fh.write(control_file(max_depth, max_distance, vp_vs=vp_vs, **control))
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
    _add_origins(catalog, result, control["n_bootstrap"])
    return to_catalog(catalog)  # (frozen, as every catalog seis returns)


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
