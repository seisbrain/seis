"""The arrivals, paths and pierce points of numpy arrays, as the binding gives
them, and TauP Java's `TauP_Time` as an oracle
(`tests/oracle_tests/test_taup.py`).

`SEIS_TAUP_JAR` names the TauP jar (TauP 2.x, whose interactive
`TauP_Time` reads distances and `h` depth changes from stdin), and
`SEIS_JAVA` the Java executable (else `java` on PATH).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from seis.taup import core

JAR_VARIABLE = "SEIS_TAUP_JAR"
JAVA_VARIABLE = "SEIS_JAVA"


def _call(name, depth, distance, receiver_depth, phases, velocity_model, *extra):
    """The binding's method ``name`` for depths and distances (m) that
    broadcast together."""
    queries = np.broadcast_arrays(
        *(
            np.atleast_1d(np.asarray(v, float))
            for v in (depth, distance, receiver_depth)
        )
    )
    model = core._model(velocity_model)
    return getattr(model, name)(*queries, core._phase_list(phases), *extra)


def travel_times(z, x, *, phases, receiver_depth=0.0, velocity_model="iasp91"):
    return _call("travel_times", z, x, receiver_depth, phases, velocity_model)


def ray_paths(z, x, *, phases, receiver_depth=0.0, velocity_model="iasp91"):
    return _call("ray_paths", z, x, receiver_depth, phases, velocity_model)


def pierce_points(z, x, *, phases, receiver_depth=0.0, extra_depths=()):
    extra = np.atleast_1d(np.asarray(extra_depths, float))
    return _call("pierce_points", z, x, receiver_depth, phases, "iasp91", extra)


def java() -> str | None:
    """The Java executable, or None."""
    return os.environ.get(JAVA_VARIABLE) or shutil.which("java")


def jar() -> Path | None:
    """The TauP jar, or None."""
    path = os.environ.get(JAR_VARIABLE)
    return Path(path) if path and Path(path).is_file() else None


def have_taup_java() -> bool:
    """Whether Java and the TauP jar are there."""
    return java() is not None and jar() is not None


def taup_time(model: str, depths, distances, phases) -> dict:
    """TauP Java's arrivals of `phases` in `model` for every source depth
    (km) and distance (degrees, two decimals): {(distance, depth): [(name,
    time s, ray parameter s/deg, takeoff, incidence, purist distance,
    purist name), ...]}, in TauP's order (by time)."""
    commands = []
    for depth in depths:
        commands += ["h", f"{depth}", *(f"{d:.2f}" for d in distances)]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.txt"
        subprocess.run(
            [
                java(),
                "-cp",
                str(jar()),
                "edu.sc.seis.TauP.TauP_Time",
                "-mod",
                model,
                "-h",
                f"{depths[0]}",
                "-ph",
                ",".join(phases),
                "-o",
                str(out),
            ],
            input="\n".join([*commands, "q", ""]),
            capture_output=True,
            text=True,
            check=True,
            timeout=600,
        )
        text = out.read_text()
    arrivals = defaultdict(list)
    for line in text.splitlines():
        parts = line.replace("=", " ").split()
        if len(parts) != 9:
            continue
        try:
            dist, depth = float(parts[0]), float(parts[1])
            numbers = [float(v) for v in parts[3:8]]
        except ValueError:
            continue
        arrivals[(dist, depth)].append((parts[2], *numbers, parts[8]))
    return dict(arrivals)


def taup_points(
    tool: str,
    model: str,
    depth: float,
    phases,
    *,
    deg=None,
    evt=None,
    sta=None,
    pierce=(),
) -> list:
    """TauP Java's `TauP_Path` or `TauP_Pierce` (``tool``, "path" or
    "pierce") for a source at ``depth`` (km) at ``deg`` degrees, or from
    ``evt`` to ``sta`` (latitude, longitude): [(phase, purist name, time s,
    ray parameter s/deg, points), ...] in TauP's order (by phase), each
    points array with TauP's columns (path: distance degrees, radius km;
    pierce: distance degrees, depth km, time s; then latitude and longitude
    with ``evt`` and ``sta``; distances negative for a ray that leaves away
    from the receiver), with pierce points at the depths ``pierce`` (km)
    too."""
    where = (
        ["-deg", f"{deg}"]
        if deg is not None
        else ["-evt", *map(str, evt), "-sta", *map(str, sta)]
    )
    extra = ["-pierce", ",".join(map(str, pierce))] if pierce else []
    name = {"path": "TauP_Path", "pierce": "TauP_Pierce"}[tool]
    out = subprocess.run(
        [
            java(),
            "-cp",
            str(jar()),
            f"edu.sc.seis.TauP.{name}",
            "-mod",
            model,
            "-h",
            f"{depth}",
            "-ph",
            ",".join(phases),
            *where,
            *extra,
            "-o",
            "stdout",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    ).stdout
    blocks = []
    for line in out.splitlines():
        if line.startswith(">"):
            parts = line[1:].split()
            name, _, purist = parts[0].rstrip(")").partition("(")
            blocks.append((name, purist or name, float(parts[2]), float(parts[-2]), []))
        elif line.strip() and blocks:
            blocks[-1][4].append([float(v) for v in line.split()])
    return [(*block[:4], np.array(block[4])) for block in blocks]
