"""Focal mechanisms from P polarities (and S/P ratios) with HASH."""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from typing import Any, cast

import numpy as np
import pandas as pd

from seis.core import _warn
from seis.core import tables as T
from seis.core._params import check_settings
from seis.core.stations import StationsLike
from seis.core.velocity import _nodes
from seis.exceptions import ProgramError
from seis.source.hash import SETTINGS
from seis.source.hash._catalog import (
    SOLUTION_COLUMNS,
    Inputs,
    check_sp_ratios,
    collect,
    mechanism_rows,
    models,
)
from seis.test.reference import km_model
from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory
from seis.warnings import EventSkippedWarning, FitFailedWarning

#: Limits compiled into hash_seis (see vendor/hash/*.inc).
MAX_VELOCITY_MODELS = 10
MAX_TABLE_DEPTH = 100000.0  # m (100 km)
MAX_TRIALS = 500
MAX_OBSERVATIONS = 1000
MIN_GRID_SPACING = 2.0
#: Acceptable mechanisms printed per event (HASH's nmax0).
MAX_OUTPUT = 500


@dataclass
class Mechanism:
    """One solution of HASH's output: of the event with input index ``index``."""

    index: int
    solution: int  # 1 for the preferred one
    n_solutions: int
    strike: float
    dip: float
    rake: float
    fault_plane_uncertainty: float
    aux_plane_uncertainty: float
    n_polarities: int
    n_sp_ratios: int
    misfit: float
    sp_misfit: float
    station_distribution_ratio: float
    probability: float
    azimuthal_gap: float
    takeoff_gap: float
    n_acceptable: int
    quality: str


def _velocity_file(path, model: pd.DataFrame) -> None:
    """MK_TABLE's velocity file (km, km/s) of a seis 1D model (m, m/s)."""
    model = km_model(model)
    tops = model["depth"].values
    bottom = max(200.0, float(tops[-1]) + 100.0)
    depth, vel = _nodes(model, bottom, "P")
    depth = depth - tops[0]
    with open(path, "w") as fh:
        for d, v in zip(depth, vel, strict=True):
            fh.write(f"{d:.4f} {v:.4f}\n")


def write_input(
    path,
    inputs: Inputs,
    *,
    azimuth_uncertainty: float,
    top: float = 0.0,
) -> None:
    """
    Write the seis HASH driver input file of ``inputs`` (events numbered
    from 1 in their order). ``inputs`` and ``top`` are in seis's metres; the
    file is in HASH's km. Depths are written below ``top`` (m below sea
    level), the surface of the velocity models, and takeoff angles from the
    upward vertical (HASH's convention; 0 when the tables provide them). The
    horizontal error of an event is 0: the driver reads it for nothing.
    """
    obs = inputs.observations
    # itertuples gives namedtuples (the stubs say plain tuples)
    events = cast(Iterable[Any], inputs.events.itertuples(index=False))
    with open(path, "w") as fh:
        for k, ev in enumerate(events):
            lo, hi = inputs.offsets[k], inputs.offsets[k + 1]
            fh.write(
                f"{k + 1} {hi - lo} {ev.latitude:.6f} {ev.longitude:.6f} "
                f"{(ev.depth - top) / 1000.0:.4f} 0 "
                f"{ev.depth_error / 1000.0:.4f}\n"
            )
            for ob in obs.iloc[lo:hi].itertuples(index=False):
                the = 0.0 if math.isnan(ob.takeoff) else 180.0 - ob.takeoff
                fh.write(
                    f"{ob.azimuth:.3f} {the:.3f} {azimuth_uncertainty:.3f} "
                    f"{ob.takeoff_sigma:.3f} {ob.distance / 1000.0:.4f} {ob.polarity} "
                    f"{0 if ob.impulsive else 1} {ob.log_sp:.5f}\n"
                )


def read_output(path) -> tuple[list[Mechanism], pd.DataFrame, pd.DataFrame]:
    """Read the seis HASH driver output: mechanisms, acceptable planes, rays."""
    mechs, planes, obs = [], [], []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "MECH":
                v = parts[1:]
                mechs.append(
                    Mechanism(
                        index=int(v[0]) - 1,
                        solution=int(v[1]),
                        n_solutions=int(v[2]),
                        strike=float(v[3]),
                        dip=float(v[4]),
                        rake=float(v[5]),
                        fault_plane_uncertainty=float(v[6]),
                        aux_plane_uncertainty=float(v[7]),
                        n_polarities=int(v[8]),
                        n_sp_ratios=int(v[9]),
                        misfit=float(v[10]),
                        sp_misfit=float(v[11]),
                        station_distribution_ratio=float(v[12]),
                        probability=float(v[13]),
                        azimuthal_gap=float(v[14]),
                        takeoff_gap=float(v[15]),
                        n_acceptable=int(v[16]),
                        quality=v[17] if len(v) > 17 else "",
                    )
                )
            elif parts[0] == "PLANE":
                planes.append((int(parts[1]) - 1, *map(float, parts[2:5])))
            elif parts[0] == "OBS":
                obs.append(
                    (
                        int(parts[1]) - 1,
                        int(parts[2]) - 1,
                        float(parts[3]),
                        float(parts[4]),
                    )
                )
    planes_df = pd.DataFrame(planes, columns=["event_index", "strike", "dip", "rake"])
    obs_df = pd.DataFrame(
        obs, columns=["event_index", "observation", "azimuth", "takeoff_hash"]
    )
    return mechs, planes_df, obs_df


def focal_mechanisms(
    catalog,
    stations: StationsLike | None = None,
    velocity_model: pd.DataFrame | Sequence[pd.DataFrame] | None = None,
    *,
    sp_ratios: pd.DataFrame | None = None,
    min_picks: int = 8,
    max_azimuthal_gap: float = 90.0,
    max_takeoff_gap: float = 60.0,
    max_station_distance: float = 120_000.0,
    bad_fraction: float = 0.1,
    depth_uncertainty: float | None = None,
    n_trials: int = 30,
    settings: dict | None = None,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = None,
):
    """
    Compute focal mechanisms of a catalog with the original HASH v1.2.

    The catalog is read as `seis.source.hash.focal_mechanisms()` reads it (the
    same events, observations and warnings; any input kind, returned as
    the input's kind). The parameters it shares with
    `seis.source.hash.focal_mechanisms()` have the same names, meanings and
    defaults; it has no ``seed``, and no ``nmax0`` and ``dep2`` in
    ``settings``, as it works within the limits compiled into HASH: up to 10
    velocity models, which must share their surface depth; tables to 100000 m
    below the models' surface (deeper events are skipped) and to 300000 m
    distance; at most 500 trials and 1000 observations per event; a grid spacing
    of at least 2 degrees; whole-degree gap limits. Each event's preferred
    solution and its multiples are added as focal mechanisms; ``catalog`` is not
    changed.
    """
    T.check_input(catalog)
    known = SETTINGS | check_settings(
        settings, SETTINGS, ("nmax0", "dep2"), "the original, which fixes it"
    )
    if known["dang"] < MIN_GRID_SPACING:
        raise ValueError(f"dang must be at least {MIN_GRID_SPACING}")
    if not 1 <= n_trials <= MAX_TRIALS:
        raise ValueError(f"n_trials must be between 1 and {MAX_TRIALS}")
    gaps = (
        _whole("max_azimuthal_gap", max_azimuthal_gap),
        _whole("max_takeoff_gap", max_takeoff_gap),
    )
    check_sp_ratios(sp_ratios)
    model_list = [] if velocity_model is None else models(velocity_model)
    top = 0.0
    if model_list:
        if len(model_list) > MAX_VELOCITY_MODELS:
            raise ValueError(f"give 1 to {MAX_VELOCITY_MODELS} velocity models")
        if stations is None:
            raise ValueError("stations: needed with a velocity_model")
        tops = {float(m["depth"].values[0]) for m in model_list}
        if len(tops) > 1:
            raise ValueError("HASH needs velocity models with the same surface depth")
        (top,) = tops
    inputs = collect(
        catalog,
        stations,
        bool(model_list),
        sp_ratios=sp_ratios,
        takeoff_uncertainty=known["sthe"],
        depth_uncertainty=depth_uncertainty,
        bottom=top + MAX_TABLE_DEPTH if model_list else None,
    )
    _warn.warn_events(
        EventSkippedWarning,
        "skipped",
        [f"{e} ({why})" for e, why in inputs.skipped.items()],
    )
    counts = np.diff(inputs.offsets)
    if (counts > MAX_OBSERVATIONS).any():
        big = inputs.events["event_id"].iloc[int(np.argmax(counts > MAX_OBSERVATIONS))]
        raise ValueError(f"event {big} has more than {MAX_OBSERVATIONS} observations")
    results = {}
    if len(inputs.events):
        mechs = _run(
            inputs,
            model_list,
            top,
            sp_ratios is not None,
            control=f"{min_picks} {gaps[0]} {gaps[1]} "
            f"{known['dang']} {n_trials} {MAX_OUTPUT} {bad_fraction} "
            f"{max_station_distance / 1000.0} "
            f"{known['cangle']} {known['prob_max']}",
            sp_noise=known["qbadfac"],
            azimuth_uncertainty=known["sazi"],
            workdir=workdir,
            timeout=timeout,
        )
        reasons = {"E": "gap too large", "F": "too few observations or none acceptable"}
        ok = [m.quality not in ("E", "F") and m.strike < 999 for m in mechs]
        good = pd.DataFrame(
            [asdict(m) for m, keep in zip(mechs, ok, strict=True) if keep],
            columns=["index", *SOLUTION_COLUMNS[1:]],
        ).rename(columns={"index": "event"})
        results["focal_mechanisms"] = mechanism_rows(inputs, good)
        ids = inputs.events["event_id"].to_numpy(dtype=object)
        _warn.warn_events(
            FitFailedWarning,
            "without a mechanism",
            [
                f"{ids[m.index]} ({m.quality}: {reasons.get(m.quality, '')})"
                for m, keep in zip(mechs, ok, strict=True)
                if not keep
            ],
        )
    return T.output_results(catalog, inputs.tables, results)


def _whole(name: str, value) -> int:
    """A gap limit as the whole degrees HASH reads."""
    if value != int(value):
        raise ValueError(f"HASH reads {name} in whole degrees, got {value}")
    return int(value)


def _run(
    inputs: Inputs,
    model_list: list[pd.DataFrame],
    top: float,
    use_amp: bool,
    *,
    control: str,
    sp_noise: float,
    azimuth_uncertainty: float,
    workdir,
    timeout,
) -> list[Mechanism]:
    """Run hash_seis on ``inputs`` and read its mechanisms."""
    with working_directory(workdir) as wd:
        write_input(
            os.path.join(wd, "hash.inp"),
            inputs,
            azimuth_uncertainty=azimuth_uncertainty,
            top=top,
        )
        lines = [
            "hash.inp",
            "hash.out",
            control,
            f"{int(use_amp)} {sp_noise}",
            f"{1 if model_list else 0}",
        ]
        if model_list:
            lines.append(str(len(model_list)))
            for k, model in enumerate(model_list):
                name = f"vz{k + 1}.txt"
                _velocity_file(os.path.join(wd, name), model)
                lines.append(name)
        proc = run_program(
            "hash_seis", cwd=wd, stdin="\n".join(lines) + "\n", timeout=timeout
        )
        out = os.path.join(wd, "hash.out")
        if not os.path.exists(out):
            raise ProgramError("hash_seis", proc.returncode, proc.stdout, proc.stderr)
        mechs, _, _ = read_output(out)
    return mechs
