"""Arrival times of a known model for the tests of
`seis.locate.invert_velocity_model()`, and runs of VELEST."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from seis._seis import velocity as bindings

from seis import examples, locate
from seis.core import velocity
from seis.test.reference._programs import run_program

EARTH = velocity.layered_model(
    [0.0, 3000.0, 8000.0, 15000.0],
    [5000.0, 5700.0, 6200.0, 6800.0],
    [2900.0, 3300.0, 3550.0, 3900.0],
)


def make(seed=0, n_events=60, noise=0.05, delay=0.15, off=0.06, earth=EARTH):
    """The event tables, inventory, start model and truth of made-up
    earthquakes: velocities of the start model that are wrong by ``off`` (a
    part of them), delays of the stations and ``noise`` of the picks (s, both
    standard deviations)."""
    layers = earth.rename(columns={"depth": "depth_min"})
    ex = examples.make_synthetic(
        n_events=n_events, velocity_model=layers, pick_noise=noise, seed=seed,
        event_radius=25000.0, depth_min=1000.0, depth_max=18000.0,
    )  # fmt: skip
    rng = np.random.default_rng(seed)
    picks = ex.catalog.picks.copy()
    codes = np.unique(picks["station"])
    delays = pd.DataFrame(
        delay * rng.normal(size=(len(codes), 2)), codes, ["p_delay", "s_delay"]
    )
    delays -= delays.mean()
    is_s = (picks["phase_hint"] == "S").to_numpy()
    late = delays.loc[picks["station"]].to_numpy()[np.arange(len(picks)), is_s * 1]
    picks["time"] += pd.to_timedelta(late, unit="s")
    start = earth.copy()
    while True:
        for v in ("vp", "vs"):
            start[v] = earth[v] * np.exp(off * rng.normal(size=len(earth)))
        if all(
            start[v].is_monotonic_increasing or not earth[v].is_monotonic_increasing
            for v in ("vp", "vs")
        ):
            break
    return SimpleNamespace(
        tables=ex.catalog.replace(picks=picks), inventory=ex.inventory, start=start,
        earth=earth, delays=delays, truth=ex.truth,
    )  # fmt: skip


def first_arrivals(tops, v, depth, height, distance) -> np.ndarray:
    """The times of the first arrivals at receivers ``height`` above sea level
    from sources below them, from the formulas of the direct ray and of the
    head waves: the first layer has no top."""
    bottoms = np.append(tops[1:], np.inf)
    tops = np.append(-np.inf, tops[1:])

    def crossed(below, above):
        """How much of each layer (columns) is between two depths."""
        inside = np.minimum.outer(below, bottoms) - np.maximum.outer(above, tops)
        return np.clip(inside, 0.0, None)

    h = crossed(depth, -height)
    fast = np.where(h > 0.0, v, 0.0).max(axis=1, keepdims=True)
    ratio = np.where(h > 0.0, v / fast, 0.0)

    def cosine(slope):
        """In each layer, for the slope of the ray in the fastest one."""
        return np.sqrt((1.0 + slope**2 * (1.0 - ratio**2)) / (1.0 + slope**2))

    low = np.zeros_like(fast)
    high = distance[:, None] / np.where(ratio == 1.0, h, 0.0).sum(1, keepdims=True)
    for _ in range(60):
        slope = 0.5 * (low + high)
        tangent = ratio * slope / np.hypot(1.0, slope) / cosine(slope)
        short = np.sum(h * tangent, axis=1, keepdims=True) < distance[:, None]
        low, high = np.where(short, slope, low), np.where(short, high, slope)
    first = np.sum(h / v / cosine(low), axis=1)
    for top, u in zip(tops[1:], v[1:], strict=True):
        top = np.full_like(depth, top)
        h = crossed(top, depth) + crossed(top, -height)
        slower = np.where(h > 0.0, v, 0.0)
        there = (top > depth) & (slower.max(axis=1) < u)
        sine = np.where(there[:, None], slower / u, 0.0)
        cos = np.sqrt(1.0 - sine**2)
        there &= np.sum(h * sine / cos, axis=1) <= distance
        time = distance / u + np.sum(h * cos / v, axis=1)
        first = np.where(there, np.minimum(first, time), first)
    return first


def columns(**kw) -> dict[str, dict[str, np.ndarray]]:
    """The tables that ``seis._seis.velocity.invert()`` takes, of `make()`."""
    data = make(**kw)
    with mock.patch.object(bindings, "invert", wraps=bindings.invert) as spy:
        locate.invert_velocity_model(
            data.tables, data.inventory, data.start, n_trials=0
        )
    names = ("layers", "stations", "events", "picks")
    return dict(zip(names, spy.call_args.args, strict=True))


def _degrees(value: float, width: int, letters: str) -> str:
    return f"{abs(value):{width}.4f}{letters[int(value < 0)]}"


def velest(tables, places, start, *, iterations=20, vthet=1.0, stathet=0.1):
    """The layers, delays and hypocentres of VELEST from the model ``start``,
    with its usual damping. Its format has names of 4 letters, and velocities,
    times and depths of 0.01 km/s, s and km; the last station of ``places`` is
    the one whose P delay is 0."""
    origins = tables.origins.set_index("event_id")
    control = [
        "made-up earthquakes",
        f"{places.latitude.mean():.3f} {-places.longitude.mean():.3f} 0 0.0 0 0.0 0",
        f"{len(tables.events)} 0 0.0",
        "0 0",
        "500.0 0 0.0 0.2 5.0 0",
        "2 1.0 1.75 2",
        f"0.01 0.01 0.01 {vthet} {stathet}",
        "1 0 0 1 1",
        "1 1 1 0",
        "0 0 0 0 0 0 0",
        f"0.0001 {iterations} 1",
        "model.mod", "stations.sta", *[""] * 5, "events.cnv", "", "main.out", "",
        "final.cnv", "stations.out", *[""] * 8,
    ]  # fmt: skip
    model = ["start"]
    for v in ("vp", "vs"):
        model.append(f"{len(start):2d}")
        top = start["depth"].to_numpy() / 1000.0
        # (the first layer has to begin above the stations)
        top[0] = -3.0
        for speed, z in zip(start[v] / 1000.0, top, strict=True):
            model.append(f"{speed:5.2f}     {z:7.2f}  {1.0:7.3f}")
    stations = ["(a4,f7.4,a1,1x,f8.4,a1,1x,i4,1x,i1,1x,i3,1x,f5.2,2x,f5.2,3x,i1)"]
    for i, p in enumerate(places.itertuples(), 1):
        where = f"{_degrees(p.latitude, 7, 'NS')} {_degrees(p.longitude, 8, 'EW')}"
        rest = f"{round(p.elevation):4d} 1 {i:3d} {0.0:5.2f}  {0.0:5.2f}   1"
        stations.append(f"{p.station:4}{where} {rest}")
    stations.append("")
    events = []
    for event_id, picks in tables.picks.groupby("event_id", sort=False):
        o = origins.loc[event_id]
        # (its clock has hundredths of a second)
        second = o.time.floor("10ms")
        where = f"{_degrees(o.latitude, 7, 'NS')} {_degrees(o.longitude, 8, 'EW')}"
        clock = f"{second:%y%m%d %H%M} {second.second + second.microsecond / 1e6:5.2f}"
        events.append(f"{clock} {where}{o.depth / 1000.0:7.2f}{1.0:7.2f} 0")
        seconds = (picks["time"] - second).dt.total_seconds()
        codes = picks["station"].str.ljust(4) + picks["phase_hint"].astype(str)
        items = [f"{c}0{t:6.2f}" for c, t in zip(codes, seconds, strict=True)]
        events += ["".join(items[i : i + 6]) for i in range(0, len(items), 6)] + [""]
    with tempfile.TemporaryDirectory() as cwd:
        for name, lines in (
            ("velest.cmn", control), ("model.mod", model),
            ("stations.sta", stations), ("events.cnv", events),
        ):  # fmt: skip
            Path(cwd, name).write_text("\n".join(lines) + "\n")
        run_program("velest", cwd=cwd)
        main, final = (
            Path(cwd, name).read_text(errors="replace")
            for name in ("main.out", "final.cnv")
        )
    # What follows "Velocity model 1" and "2", and the headings of the station
    # corrections of P and S, for the last time.
    number = r" +(-?\d+\.\d+)"
    layers = [
        re.findall(f"^{number}{number}{number} *$", block, re.MULTILINE)[: len(start)]
        for block in re.split(r"Velocity model +[12]\n", main)[-2:]
    ]
    corrections = [
        re.findall(f"(\\S+){number}{number}", block)[: len(places)]
        for block in re.split(r"stn  [ps]tcor  \S+ *\n", main)[-2:]
    ]
    delays = {
        name: pd.Series({station: float(delay) for station, delay, _ in of})
        for name, of in zip(("p_delay", "s_delay"), corrections, strict=True)
    }
    depth = re.findall(f"^[\\d .]+[NS][\\d .]+[EW]{number}", final, re.MULTILINE)
    return SimpleNamespace(
        vp=1000.0 * np.array([v for v, *_ in layers[0]], dtype=float),
        vs=1000.0 * np.array([v for v, *_ in layers[1]], dtype=float),
        delays=pd.DataFrame(delays),
        depth=1000.0 * np.array(depth, dtype=float),
    )
