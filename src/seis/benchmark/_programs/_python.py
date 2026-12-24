"""Originals that are Python packages with an environment of their own, named by
an environment variable. A script runs in one process of that environment and
times each repetition itself, so starting Python and importing do not count."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

#: Reads the inputs, calls the script's ``run(given)`` once for the warm-up and
#: once per repetition, and writes the seconds of each repetition.
_MAIN = """
if __name__ == "__main__":
    import contextlib, io, json, sys, time, warnings
    import numpy as np

    warnings.simplefilter("ignore")
    folder, reps = sys.argv[1], int(sys.argv[2])
    with np.load(f"{folder}/in.npz") as arrays:
        given = {k: arrays[k] for k in arrays.files}
    given |= json.loads(str(given.pop("settings")))
    given = prepare(given)
    seconds = []
    for _ in range(reps + 1):
        with contextlib.redirect_stdout(io.StringIO()):
            start = time.perf_counter()
            run(given)
            seconds.append(time.perf_counter() - start)
    print(json.dumps(seconds[1:]))
"""


def version(variable: str, package: str) -> str | None:
    """The version of ``package`` in the environment whose Python ``variable``
    names, None without one."""
    python = os.environ.get(variable)
    if not python:
        return None
    code = f"import importlib.metadata as m; print(m.version({package!r}))"
    try:
        run = subprocess.run([python, "-c", code], capture_output=True, text=True)
    except OSError:
        return None
    return run.stdout.strip() or None


def missing(variable: str, package: str, wanted: str) -> str | None:
    """Why the ``wanted`` version of ``package`` cannot run, else None."""
    if version(variable, package) == wanted:
        return None
    return f"{package} {wanted} not found (set {variable} to its Python)"


def seconds(
    variable: str, script: str, arrays: dict, settings: dict, reps: int
) -> list[dict[str, float]]:
    """The time of each of ``reps`` calls of the ``run`` of ``script``, after one
    that is not counted, on what its ``prepare`` makes of the inputs."""
    import numpy as np  # not at the top: `seis --help` reads this module

    with tempfile.TemporaryDirectory(prefix="seis-benchmark-") as tmp:
        np.savez(Path(tmp) / "in.npz", **arrays, settings=json.dumps(settings))
        path = Path(tmp) / "original.py"
        path.write_text(script + _MAIN)
        command = [os.environ[variable], str(path), tmp, str(reps)]
        # (what runs in parallel starts processes of its own)
        one = {f"{x}_NUM_THREADS": "1" for x in ("OMP", "OPENBLAS", "MKL")}
        run = subprocess.run(
            command, capture_output=True, text=True, env=os.environ | one
        )
    if run.returncode:
        raise RuntimeError(f"the original failed:\n{run.stderr[-3000:]}")
    return [{"native": s} for s in json.loads(run.stdout)]
