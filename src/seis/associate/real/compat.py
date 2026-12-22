"""
REAL's command-line interface, computed by seis's port, with REAL's
conventions in place of seis's ([Conventions](../about/conventions.qmd)):
its units (degrees of arc at 111.19 km, km, km/s), its option strings and
its files. LOC-FLOW scripts that run

```
REAL -D2016/10/14/42.75 -R0.1/20/0.04/2/5 -S3/2/8/2/0.5/0.1/1.2/0 \\
    -V6.2/3.3 station.dat pickdir
```

run the same association with

```python
import seis.associate.real.compat as real

real.run("station.dat", "pickdir", D="2016/10/14/42.75", R="0.1/20/0.04/2/5",
         S="3/2/8/2/0.5/0.1/1.2/0", V="6.2/3.3", directory=".")
```

which writes REAL's ``catalog_sel.txt``, ``phase_sel.txt``,
``hypolocSA.dat`` and ``hypophase.dat``. The options are REAL's strings,
read as REAL reads them (fields after the first unreadable one keep REAL's
defaults), and are required, as REAL requires them; ``G=`` with ``ttime``
gives a travel-time table. The association reproduces REAL's exactly
(``legacy_real=True`` of `seis.associate.real.associate()`).

Differences: the simulated-annealing relocation draws from seis's seeded
random streams (``seed``), so it is reproducible where REAL's, seeded from
the clock, is not; magnitudes are not computed (``nan`` in the ``_sel``
files, ``0`` in the others, as REAL writes them for picks without
amplitudes: use `seis.source` for magnitudes); dates are calendar dates
(REAL writes day 32 past the end of a month); REAL's fixed limits (500
stations, 20000 picks a station and phase) are gone, and the resolution
file (``ires=1``) is not written.
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np

from seis._seis import real as _real
from seis.io._source import write_text

#: A C ``%d`` (leading whitespace skipped).
_INT = re.compile(r"\s*[+-]?\d+")

#: A C ``%lf`` (leading whitespace skipped).
_FLOAT = re.compile(
    r"\s*[+-]?(?:(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|inf(?:inity)?|nan)",
    re.IGNORECASE,
)

#: REAL's options: their fields' types and how many are required.
_OPTIONS = {
    "D": ("dddf", 3),
    "R": ("fffffffff", 5),
    "S": ("ddddffffffd", 7),
    "V": ("ffffd", 2),
    "G": ("ffff", 4),
}

#: REAL's output files.
FILES = ("catalog_sel.txt", "phase_sel.txt", "hypolocSA.dat", "hypophase.dat")


def _scan(flag: str, text: str) -> list:
    """The fields of REAL's option ``-<flag><text>``, read as REAL's
    ``sscanf`` reads them: up to the first unreadable field."""
    kinds, required = _OPTIONS[flag]
    values: list = []
    pos = 0
    for i, kind in enumerate(kinds):
        if i and not text.startswith("/", pos):
            break
        pos += bool(i)
        m = (_INT if kind == "d" else _FLOAT).match(text, pos)
        if m is None:
            break
        values.append(int(m.group()) if kind == "d" else float(m.group()))
        pos = m.end()
    if len(values) < required:
        raise ValueError(
            f"-{flag}{text}: REAL needs at least {required} fields, read {len(values)}"
        )
    return values


def _settings(d, r, s, v) -> dict:
    """The settings of `seis.associate.real.associate()` (REAL's units) of
    REAL's options."""
    if len(r) == 8:
        raise ValueError("-R: give both latref0 and lonref0, or neither")
    if len(s) > 10 and s[10] == 1:
        raise ValueError("-S: the resolution file (ires=1) is not supported")
    settings = {
        "search_radius": r[0],
        "max_depth": r[1],
        "horizontal_spacing": r[2],
        "depth_spacing": r[3],
        "min_interevent_time": r[4],
        "max_azimuthal_gap": r[5] if len(r) > 5 else 360.0,
        "max_station_distance": r[6] if len(r) > 6 else 180.0,
        "latitude_center": d[3] if len(d) > 3 else 0.0,
        "vp0": v[0],
        "vs0": v[1],
        "surface_p_velocity": v[2] if len(v) > 2 else 1.0e6,
        "surface_s_velocity": v[3] if len(v) > 3 else 1.0e6,
        "use_elevation": len(v) > 4 and v[4] != 0,
        "min_p_picks": s[0],
        "min_s_picks": s[1],
        "min_picks": s[2],
        "min_p_and_s_picks": s[3],
        "std0": s[4],
        "dtps": s[5],
        "nrt": s[6],
        "drt": s[7] if len(s) > 7 else 0.5,
        "nxd": s[8] if len(s) > 8 else 0.5,
        "rsel": s[9] if len(s) > 9 else 4.0,
    }
    # REAL centres the grid on the initiating station unless both are given
    # and not its -10000 sentinels (REAL.c 523-525)
    if len(r) > 8 and not (r[7] < -999 and r[8] < -999):
        settings["search_center"] = (r[7], r[8])
    for name in ("min_p_picks", "min_s_picks", "min_picks", "min_p_and_s_picks"):
        settings[name] = max(settings[name], 0)
    return settings


def _inputs(station, pickdir) -> tuple[dict, dict]:
    """The stations with a pick file and their picks, as REAL reads them."""
    st = _real.parse_stations(Path(station).read_text())
    keep: list[int] = []
    picks: dict[str, list] = {
        k: [] for k in ("time", "station", "phase", "weight", "amp")
    }
    for i, (net, sta) in enumerate(zip(st["network"], st["station"], strict=True)):
        found = False
        for phase, name in enumerate(("P", "S")):
            path = Path(pickdir) / f"{net}.{sta}.{name}.txt"
            if not path.is_file():
                continue
            found = True
            p = _real.parse_picks(path.read_text())
            n = len(p["time"])
            picks["time"].append(p["time"])
            picks["weight"].append(p["weight"])
            picks["amp"].append(p["amplitude"])
            picks["station"].append(np.full(n, len(keep), dtype=np.int64))
            picks["phase"].append(np.full(n, phase, dtype=np.int64))
        if found:
            keep.append(i)
    stations = {k: np.asarray(st[k])[keep] for k in st}
    joined = {
        k: np.concatenate(v)
        if v
        else np.empty(0, np.int64 if k in ("station", "phase") else float)
        for k, v in picks.items()
    }
    return stations, joined


def _clock(day: np.datetime64, t: float) -> tuple[str, int, int, float]:
    """The date (``YYYY MM DD``), hour, minute and second of ``t`` s after
    midnight of ``day``, on calendar dates (REAL truncates toward zero and
    writes day 32 after a month's end, or negative clock fields before
    ``day``)."""
    days = math.floor(t / 86400)
    hh = math.floor((t - days * 86400) / 3600)
    mm = math.floor((t - days * 86400 - hh * 3600) / 60)
    ss = t - days * 86400 - hh * 3600 - mm * 60
    date = (day + np.timedelta64(days, "D")).astype(object)
    return f"{date.year:04d} {date.month:02d} {date.day:02d}", hh, mm, ss


#: REAL's C formats of its output lines (``REAL.c`` 869-931).
_EVENT = "%5d %25s %12.3f %7.4f %7.4f %8.4f %6.2f %6.3f %5.3f %3d %3d %3d %3d %6.2f\n"
_PICK = "%5s %8s %5s %12.4f %9.4f %5.2e %7.4f %8.4f %8.4f\n"
_HYPO = "%s %02d %02d %6.3f %7.4f %8.4f %7.3f %5.2f"
_HYPO_TAIL = " %4d %7.3f %6.3f %6d\n"
_HYPOPHASE_TAIL = " 0 0 0 %6d\n"
_HYPOPHASE_PICK = "%5s %7.3f 1 %s\n"


def _printf(form: str, *values) -> str:
    """``values`` printed by the C format ``form``."""
    return form % values


def _write(out: dict, stations: dict, amp: np.ndarray, day, directory: Path) -> None:
    """REAL's four output files of the association ``out``."""
    n = len(out["time"])
    starts = np.searchsorted(out["pick_event"], np.arange(n + 1))
    catalog, phases, hypo, hypophase = [], [], [], []
    for i in range(n):
        date, hh, mm, ss = _clock(day, out["grid_time"][i])
        line = _printf(
            _EVENT,
            i + 1,
            f"{date} {hh:02d}:{mm:02d}:{ss:06.3f}",
            out["grid_time"][i],
            out["std"][i],
            out["grid_latitude"][i],
            out["grid_longitude"][i],
            out["grid_depth"][i],
            math.nan,
            math.nan,
            out["n_p"][i],
            out["n_s"][i],
            out["n_picks"][i],
            out["n_p_and_s"][i],
            out["gap"][i],
        )
        catalog.append(line)
        phases.append(line)
        head = _printf(
            _HYPO,
            *_clock(day, out["time"][i]),
            out["latitude"][i],
            out["longitude"][i],
            out["depth"][i],
            0.0,
        )
        tail = (out["n_picks"][i], out["gap"][i], out["rms"][i], i + 1)
        hypo.append(head + _printf(_HYPO_TAIL, *tail))
        hypophase.append("# " + head + _printf(_HYPOPHASE_TAIL, i + 1))
        for j in range(starts[i], starts[i + 1]):
            k = out["pick_station"][j]
            phase = "PS"[out["pick_phase"][j]]
            t = out["pick_time"][j]
            phases.append(
                _printf(
                    _PICK,
                    stations["network"][k],
                    stations["station"][k],
                    phase,
                    t,
                    t - out["grid_time"][i],
                    amp[out["pick_row"][j]],
                    out["pick_grid_residual"][j],
                    out["pick_weight"][j],
                    out["pick_grid_backazimuth"][j],
                )
            )
            station = stations["station"][k]
            hypophase.append(
                _printf(_HYPOPHASE_PICK, station, t - out["time"][i], phase)
            )
    os.makedirs(directory, exist_ok=True)
    for name, lines in zip(FILES, (catalog, phases, hypo, hypophase), strict=True):
        write_text(directory / name, "".join(lines))


def run(
    station,
    pickdir,
    ttime=None,
    *,
    D: str,
    R: str,
    V: str,
    S: str,
    G: str | None = None,
    directory=".",
    seed: int = 0,
) -> None:
    """
    Run REAL's association on REAL's files, with REAL's options.

    Parameters
    ----------
    station : str or os.PathLike
        REAL's station list (``station.dat``; longitude, latitude,
        network, station, channel and elevation in km).
    pickdir : str or os.PathLike
        REAL's pick directory (``<NET>.<STA>.P.txt`` and ``.S.txt``: time
        in s after midnight of ``D``'s day, weight and amplitude). A
        station without pick files is left out, as REAL leaves it out.
    ttime : str or os.PathLike, optional
        REAL's travel-time table (``ttdb.txt``), with ``G``.
    D : str
        REAL's ``-D``: ``year/month/day/lat_center``.
    R : str
        REAL's ``-R``:
        ``rx/rh/dx/dh/tint[/gap/GCarc0/latref0/lonref0]`` (degrees, km,
        degrees, km, s, degrees, degrees, degrees, degrees).
    V : str
        REAL's ``-V``: ``vp0/vs0[/s_vp0/s_vs0/ielev]`` (km/s).
    S : str
        REAL's ``-S``:
        ``np0/ns0/nps0/npsboth0/std0/dtps/nrt[/drt/nxd/rsel/ires]``
        (counts, s, s, ratios).
    G : str, optional
        REAL's ``-G``: ``trx/trh/tdx/tdh`` of ``ttime`` (degrees, km,
        degrees, km); without it the travel times are straight rays at
        ``vp0`` and ``vs0``.
    directory : str or os.PathLike, default "."
        Where to write REAL's output files (created if missing).
    seed : int, default 0
        Seed of the relocation's random streams.

    Raises
    ------
    ValueError
        If an option has fewer fields than REAL needs, ``ttime`` and
        ``G`` are not given together, ``ires`` is 1, or a file cannot be
        read.
    """
    if (ttime is None) != (G is None):
        raise ValueError("give the travel-time table ttime and -G together")
    d, r, v, s = (_scan(f, x) for f, x in (("D", D), ("R", R), ("V", V), ("S", S)))
    settings = _settings(d, r, s, v)
    if G is None or ttime is None:
        model = (v[0], v[1])
    else:
        g = _scan("G", G)
        t = _real.parse_table(Path(ttime).read_text())
        model = _real.TravelTimeTable(
            *(
                t[k]
                for k in (
                    "distance",
                    "depth",
                    "p_time",
                    "s_time",
                    "p_ray_parameter",
                    "s_ray_parameter",
                    "p_vertical_slowness",
                    "s_vertical_slowness",
                )
            ),
            g=tuple(g),
            _native=True,
            _irregular=True,
        )
    stations, picks = _inputs(station, pickdir)
    out = _real.associate(
        stations["latitude"],
        stations["longitude"],
        stations["elevation"],
        picks["time"],
        picks["station"],
        picks["phase"],
        picks["weight"],
        model=model,
        station_network=stations["network"],
        station_code=stations["station"],
        _native=True,
        legacy_real=True,
        seed=seed,
        **settings,
    )
    day = np.datetime64(f"{d[0]:04d}-{d[1]:02d}-01", "D") + np.timedelta64(
        d[2] - 1, "D"
    )
    _write(out, stations, picks["amp"], day, Path(directory))


__all__ = ["FILES", "run"]
