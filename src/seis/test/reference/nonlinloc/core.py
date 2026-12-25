"""Locate earthquakes with NonLinLoc (Vel2Grid, Grid2Time, NLLoc)."""

from __future__ import annotations

import math
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from obspy import Catalog
from obspy.core.event import ResourceIdentifier
from obspy.io.nlloc.core import read_nlloc_hyp

from seis.core import to_catalog
from seis.core.earth import GridModel, LayeredModel, ModelLike, model_for
from seis.core.select import first_picks
from seis.core.stations import StationLookup, StationsLike
from seis.exceptions import ProgramError
from seis.test.reference._events import (
    attach_origin,
    creation_info,
    new_id,
    pick_table,
    reference_origin,
)
from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory

PROGRAM = "nonlinloc"
KM_PER_DEG = 111.19492664455873

#: Spacing (km) of the travel-time grids and of the search, and how far the
#: search reaches beyond the stations and epicentres.
_GRID_SPACING = 0.5
_SEARCH_SPACING = 1.0
_MARGIN = 30.0
#: Uncertainty (s) of picks without one.
_DEFAULT_UNCERTAINTY = 0.05

_ONSET = {"impulsive": "i", "emergent": "e"}
_POLARITY = {"positive": "U", "negative": "D"}


@dataclass
class Grid:
    """Geometry of a NonLinLoc run in projected km around (lat0, lon0)."""

    lat0: float
    lon0: float
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def project(self, lat: float, lon: float) -> tuple[float, float]:
        """Approximate projection, used only to size the grids."""
        x = (lon - self.lon0) * KM_PER_DEG * math.cos(math.radians(self.lat0))
        y = (lat - self.lat0) * KM_PER_DEG
        return x, y


def station_label(network: str, station: str, location: str) -> str:
    """NonLinLoc station label of a SEED network, station and location."""
    return f"{network}_{station}_{location or '--'}"


def _layer_lines(model: ModelLike, z_top: float) -> list[str]:
    """
    The LAYER lines (km, km/s) of a model of layers or of points with gradients
    between them, whose first velocities go on up to ``z_top``. Velocities of S that
    the model doesn't have are written as 0.
    """
    model = model_for("NonLinLoc", model)
    if isinstance(model, GridModel):
        raise ValueError(
            "NonLinLoc's reference takes layers or gradients, and this is a "
            "GridModel: Vel2Grid makes the grids of a 1D model"
        )
    table = model.to_frame().select_dtypes("number") / 1000.0
    depth, vp = table.iloc[:, 0].to_numpy(), table["vp"].to_numpy()
    vs = table["vs"].to_numpy() if "vs" in table else np.zeros_like(vp)
    if isinstance(model, LayeredModel):
        rows = [(z, p, 0.0, s, 0.0) for z, p, s in zip(depth, vp, vs, strict=True)]
        rows[0] = (min(depth[0], z_top), *rows[0][1:])
    else:
        rows = [(z_top, vp[0], 0.0, vs[0], 0.0)] if z_top < depth[0] else []
        for i, thick in enumerate(np.diff(depth)):
            if thick > 0:  # (two points at one depth: a boundary)
                p_grad, s_grad = (np.diff(v[i : i + 2])[0] / thick for v in (vp, vs))
                rows.append((depth[i], vp[i], p_grad, vs[i], s_grad))
        rows.append((depth[-1], vp[-1], 0.0, vs[-1], 0.0))
    return [
        f"LAYER {z:.4f} {p:.4f} {p_grad:.8f} {s:.4f} {s_grad:.8f} 2.7 0.0"
        for z, p, p_grad, s, s_grad in rows
    ]


def _usable(picks: pd.DataFrame) -> pd.DataFrame:
    """
    The picks `seis.locate.nonlinloc.locate` uses: those with a time and
    without an infinite or negative uncertainty. The others get one warning,
    and have no part in the grids and the stations.
    """
    uncertainty = picks["uncertainty"].to_numpy(dtype=np.float64)
    bad = picks["time"].isna() | np.isinf(uncertainty) | (uncertainty < 0)
    if bad.any():
        warnings.warn(
            f"{int(bad.sum())} pick(s) without a time or with an infinite or "
            f"negative time uncertainty skipped: {picks['pick_id'][bad].tolist()[:10]}",
            stacklevel=3,
        )
    return picks[~bad]


def _size_grid(lookup, picks, catalog, max_depth_km) -> Grid:
    lats, lons, elevs = [], [], []
    for row in picks.itertuples(index=False):
        coords = lookup.get(
            row.network, row.station, row.location, row.channel, row.time
        )
        if coords is not None:
            lats.append(coords.latitude)
            lons.append(coords.longitude)
            elevs.append(coords.elevation - (coords.depth or 0.0))
    if not lats:
        raise ValueError("no picked channel has coordinates")
    lat0, lon0 = float(np.mean(lats)), float(np.mean(lons))
    grid = Grid(lat0, lon0, 0, 0, 0, 0, 0, 0)
    pts = [grid.project(la, lo) for la, lo in zip(lats, lons, strict=True)]
    depths = []
    for event in catalog:
        origin = reference_origin(event)
        if origin is not None and origin.latitude is not None:
            pts.append(grid.project(origin.latitude, origin.longitude))
            if origin.depth is not None:
                depths.append(origin.depth / 1000.0)
    xs, ys = zip(*pts, strict=True)
    grid.x_min, grid.x_max = min(xs) - _MARGIN, max(xs) + _MARGIN
    grid.y_min, grid.y_max = min(ys) - _MARGIN, max(ys) + _MARGIN
    grid.z_min = math.floor(-max(elevs) / 1000.0) - 1.0
    if max_depth_km is None:
        max_depth_km = max([40.0, *(1.5 * d + 10.0 for d in depths)])
    grid.z_max = float(max_depth_km)
    return grid


def control_file(
    grid: Grid,
    model: ModelLike,
    stations: dict[str, tuple[float, float, float, float]],
    phase: str,
) -> str:
    """Return a NonLinLoc control file computing ``phase`` travel times."""
    grid_spacing, search_spacing = _GRID_SPACING, _SEARCH_SPACING
    # The 2D travel-time grids must reach from each station to the far
    # corners of the search grid.
    corners = [
        (x, y) for x in (grid.x_min, grid.x_max) for y in (grid.y_min, grid.y_max)
    ]
    reach = 0.0
    for lat, lon, _, _ in stations.values():
        sx, sy = grid.project(lat, lon)
        reach = max(reach, *(math.hypot(cx - sx, cy - sy) for cx, cy in corners))
    ny = math.ceil(reach * 1.05 / grid_spacing) + 2
    nx_loc = math.ceil((grid.x_max - grid.x_min) / search_spacing) + 1
    ny_loc = math.ceil((grid.y_max - grid.y_min) / search_spacing) + 1
    nz_loc = math.ceil((grid.z_max - grid.z_min) / search_spacing) + 1
    # (as deep as the search grid: NLLoc locates nothing on a deeper one)
    nz = math.ceil((nz_loc - 1) * search_spacing / grid_spacing) + 1
    model = model_for("NonLinLoc", model)
    lines = [
        "CONTROL 1 54321",
        f"TRANS AZIMUTHAL_EQUIDIST WGS-84 {grid.lat0:.6f} {grid.lon0:.6f} 0.0",
        "VGOUT ./model/layer",
        "VGTYPE P",
        *(["VGTYPE S"] if "vs" in model._numbers else []),
        f"VGGRID 2 {ny} {nz} 0.0 0.0 {grid.z_min:.4f} {grid_spacing} {grid_spacing} "
        f"{grid_spacing} SLOW_LEN",
        *_layer_lines(model, grid.z_min),
        f"GTFILES ./model/layer ./time/layer {phase}",
        "GTMODE GRID2D ANGLES_YES",
        *(
            f"GTSRCE {label} LATLON {lat:.6f} {lon:.6f} {depth:.4f} {elev:.4f}"
            for label, (lat, lon, elev, depth) in stations.items()
        ),
        "GT_PLFD 1.0e-3 0",
        "LOCSIG seis",
        "LOCCOM seis NonLinLoc run",
        "LOCFILES ./seis.obs NLLOC_OBS ./time/layer ./loc/seis",
        "LOCHYPOUT SAVE_NLLOC_ALL NLL_FORMAT_VER_2 FILENAME_PUBLIC_ID",
        "LOCSEARCH OCT 10 10 5 0.01 20000 1000 0 1",
        f"LOCGRID {nx_loc} {ny_loc} {nz_loc} {grid.x_min:.4f} {grid.y_min:.4f} "
        f"{grid.z_min:.4f} {search_spacing} {search_spacing} {search_spacing} "
        "PROB_DENSITY SAVE",
        "LOCMETH EDT_OT_WT 9999.0 4 -1 -1 -1 6 -1.0 1",
        "LOCGAU 0.2 0.0",
        "LOCGAU2 0.02 0.05 2.0",
        "LOCPHASEID P P p Pn Pg",
        "LOCPHASEID S S s Sn Sg",
        "LOCQUAL2ERR 0.1 0.5 1.0 2.0 99999.9",
        "LOCANGLES ANGLES_YES 5",
        "LOCPHSTAT 9999.0 -1 9999.0 1.0 1.0 9999.9 -9999.9 9999.9",
    ]
    return "\n".join(lines) + "\n"


def write_observations(path, catalog, picks, lookup, default_uncertainty) -> tuple:
    """
    Write the NLLOC_OBS file. Returns the station coordinates by label and
    a mapping (event number, label, phase) -> pick id.
    """
    stations: dict[str, tuple[float, float, float, float]] = {}
    pick_ids: dict[tuple[int, str, str], str] = {}
    blocks = []
    missing = set()
    for index, _event in enumerate(catalog):
        lines = [f"PUBLIC_ID {index + 1}"]
        for row in picks[picks["event_index"] == index].itertuples(index=False):
            coords = lookup.get(
                row.network, row.station, row.location, row.channel, row.time
            )
            if coords is None:
                missing.add(f"{row.network}.{row.station}.{row.location}.{row.channel}")
                continue
            # the label of the receiver, as seis.locate.nonlinloc.locate's
            label = station_label(coords.network, coords.station, coords.location)
            stations.setdefault(
                label,
                (
                    coords.latitude,
                    coords.longitude,
                    coords.elevation / 1000.0,
                    (coords.depth or 0.0) / 1000.0,
                ),
            )
            key = (index + 1, label, row.phase)
            if key in pick_ids:
                warnings.warn(
                    f"Event {index}: more than one {row.phase} pick for {label}; "
                    "using the first.",
                    stacklevel=3,
                )
                continue
            pick_ids[key] = row.pick_id
            t = row.time
            # seis.locate.nonlinloc.locate's rule: the shared derived
            # uncertainty as one standard deviation (pick_table); missing (NaN)
            # or 0 takes the default
            unc = row.uncertainty
            if np.isnan(unc) or unc == 0:
                unc = default_uncertainty
            sec = t.second + t.microsecond / 1e6
            lines.append(
                f"{label} ? {row.channel or '?'} {_ONSET.get(row.onset, '?')} "
                f"{row.phase} {_POLARITY.get(row.polarity, '?')} "
                f"{t.year:04d}{t.month:02d}{t.day:02d} {t.hour:02d}{t.minute:02d} "
                f"{sec:7.4f} GAU {unc:.3e} -1.00e+00 -1.00e+00 -1.00e+00 1.0"
            )
        if len(lines) > 1:
            blocks.append("\n".join(lines))
    if missing:
        warnings.warn(
            f"No coordinates for {len(missing)} channel(s), their picks are "
            f"skipped: {sorted(missing)[:10]}",
            stacklevel=3,
        )
    with open(path, "w") as fh:
        fh.write("\n\n".join(blocks) + "\n")
    return stations, pick_ids


def read_hypocenters(loc_dir) -> list[tuple[int, str, str]]:
    """
    Read the per-event hypocenter-phase files of a NLLoc run. Returns
    (public id, location status, NLLOC block) tuples for blocks whose
    PUBLIC_ID is an integer (the seis event number).
    """
    out = []
    for path in sorted(Path(loc_dir).glob("*.grid0.loc.hyp")):
        if ".sum." in path.name:
            continue
        text = path.read_text(errors="replace")
        for block in re.findall(r"^NLLOC .*?^END_NLLOC[^\n]*", text, flags=re.M | re.S):
            first = block.splitlines()[0]
            status = first.split('"')[3] if first.count('"') >= 4 else ""
            match = re.search(r"^PUBLIC_ID\s+(\S+)", block, flags=re.M)
            if match and match.group(1).isdigit():
                out.append((int(match.group(1)), status, block))
    return out


def locate(
    catalog: Catalog,
    stations: StationsLike,
    velocity_model: ModelLike,
    *,
    max_depth: float | None = None,
    workdir: str | os.PathLike | None = None,
) -> Catalog:
    """
    Locate the events of a catalog with NonLinLoc.

    A 1D model is gridded (Vel2Grid), P and S travel-time grids are computed
    for every picked station with the eikonal finite-difference solver
    (Grid2Time, 2D mode), and each event is located with the oct-tree
    search of NLLoc. Grids are centred on the picked stations and extend
    30 km beyond the stations and catalog epicenters. Lengths are m,
    written to the control file in NonLinLoc's km.

    Parameters
    ----------
    catalog
        Events with P and S picks.
    stations
        Inventory or DataFrame with the coordinates of the picked channels.
        Station elevations and burial depths are honoured.
    velocity_model
        A `seis.LayeredModel()` or `seis.GradientModel()`, a table of layers, or
        the path of a file; its first velocities go on up to the highest station.
        Without ``vs`` only P picks locate.
    max_depth
        Bottom of the grids (m), at the next node of the search grid; by
        default 40000 m or 1.5 times the deepest catalog depth plus 10000 m.
    workdir
        Directory in which to keep the run files; a temporary one is used
        and deleted when None.

    Returns
    -------
    A copy of the catalog in which every located event has a new preferred
    origin (with uncertainty ellipsoid, quality and arrivals linked to the
    original picks). Events NonLinLoc rejected are unchanged.
    """
    catalog = to_catalog(catalog)  # (a copy, to add origins to)
    velocity_model = model_for("NonLinLoc", velocity_model)
    lookup = StationLookup(stations)
    picks = first_picks(_usable(pick_table(catalog)))
    phases = ("P", "S") if "vs" in velocity_model._numbers else ("P",)
    picks = picks[picks["phase"].isin(phases)]
    if picks.empty:
        return catalog
    grid = _size_grid(
        lookup,
        picks,
        catalog,
        None if max_depth is None else max_depth / 1000.0,
    )
    with working_directory(workdir) as wd:
        for sub in ("model", "time", "loc"):
            os.makedirs(os.path.join(wd, sub), exist_ok=True)
        station_coords, pick_ids = write_observations(
            os.path.join(wd, "seis.obs"), catalog, picks, lookup, _DEFAULT_UNCERTAINTY
        )
        for phase in phases:
            with open(os.path.join(wd, f"nll_{phase}.in"), "w") as fh:
                fh.write(
                    control_file(
                        grid,
                        velocity_model,
                        station_coords,
                        phase,
                    )
                )
        run_program("Vel2Grid", ["nll_P.in"], cwd=wd)
        for phase in phases:
            run_program("Grid2Time", [f"nll_{phase}.in"], cwd=wd)
        proc = run_program("NLLoc", ["nll_P.in"], cwd=wd)
        results = read_hypocenters(os.path.join(wd, "loc"))
        if not results:
            raise ProgramError("NLLoc", proc.returncode, proc.stdout, proc.stderr)
    _add_origins(catalog, results, pick_ids)
    return catalog


def _add_origins(catalog: Catalog, results, pick_ids) -> None:
    rejected = []
    for event_number, status, block in results:
        if not 1 <= event_number <= len(catalog):
            continue
        if status != "LOCATED":
            rejected.append((event_number - 1, status))
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nll_event = read_nlloc_hyp(block)[0]
        origin = nll_event.origins[0]
        # ObsPy's hyp reader leaves the ellipsoid axes in the file's km
        ellipsoid = origin.origin_uncertainty.confidence_ellipsoid
        if ellipsoid is not None:
            for axis in (
                "semi_major_axis_length",
                "semi_minor_axis_length",
                "semi_intermediate_axis_length",
            ):
                if getattr(ellipsoid, axis) is not None:
                    setattr(ellipsoid, axis, getattr(ellipsoid, axis) * 1000.0)
        nll_picks = {str(p.resource_id): p for p in nll_event.picks}
        arrivals = []
        for arrival in origin.arrivals:
            nll_pick = nll_picks.get(str(arrival.pick_id))
            if nll_pick is None:
                continue
            label = nll_pick.waveform_id.station_code
            pick_id = pick_ids.get((event_number, label, arrival.phase))
            if pick_id is None:
                continue
            arrival.pick_id = ResourceIdentifier(pick_id)
            arrival.resource_id = new_id(PROGRAM, "arrival")
            arrivals.append(arrival)
        origin.arrivals = arrivals
        origin.resource_id = new_id(PROGRAM, "origin")
        origin.method_id = ResourceIdentifier("smi:local/seis/method/nonlinloc")
        origin.creation_info = creation_info(PROGRAM)
        attach_origin(catalog[event_number - 1], origin)
    if rejected:
        warnings.warn(
            f"NonLinLoc did not locate {len(rejected)} event(s): "
            + ", ".join(f"{i}:{s}" for i, s in rejected[:20]),
            stacklevel=3,
        )
