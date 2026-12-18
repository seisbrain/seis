"""Run TauP Java's `TauP_Time` as an oracle (`tests/oracle_tests/test_taup.py`).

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

JAR_VARIABLE = "SEIS_TAUP_JAR"
JAVA_VARIABLE = "SEIS_JAVA"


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
