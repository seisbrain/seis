"""SeisDvv.jl, run through Julia, as the oracle of the dv/v measurements."""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from seis._seis.dvv import DEFAULTS

#: The SeisDvv.jl and SeisNoise.jl commits the oracle pins (``setup.jl``).
SEISDVV_COMMIT = "0f8fa8fb79e4c82f81de94305fa327bc79470a97"
SEISNOISE_COMMIT = "a8c5aa1b8d86f738fd13c0591ef15e660e23bdb0"

#: The environment variables naming the Julia project and executable.
PROJECT_VARIABLE = "SEIS_SEISDVV_PROJECT"
JULIA_VARIABLE = "SEIS_JULIA"

_HERE = Path(__file__).resolve().parent

#: The Julia script that runs the jobs, and the one that makes the project.
DRIVER = _HERE / "seisdvv.jl"
SETUP = _HERE / "setup.jl"


def julia() -> str | None:
    """The Julia executable: ``SEIS_JULIA``, else ``julia`` on the PATH."""
    return os.environ.get(JULIA_VARIABLE) or shutil.which("julia")


def project() -> Path | None:
    """The pinned SeisDvv.jl project (``SEIS_SEISDVV_PROJECT``), if it holds
    a ``Manifest.toml``."""
    path = os.environ.get(PROJECT_VARIABLE)
    if path and (Path(path) / "Manifest.toml").is_file():
        return Path(path)
    return None


def have_seisdvv() -> bool:
    """Whether Julia and the SeisDvv.jl project are both found."""
    return julia() is not None and project() is not None


def setup_project(path, *, executable: str | None = None) -> None:
    """Make the pinned SeisDvv.jl project in ``path`` (``setup.jl``; downloads
    the packages, several GB with their CUDA dependency)."""
    exe = executable or julia()
    if exe is None:
        raise FileNotFoundError(f"no Julia: set {JULIA_VARIABLE} or put julia on PATH")
    subprocess.run([exe, str(SETUP), str(path)], check=True)


def segments(n, sampling_rate, start_lag, lag_window, side) -> np.ndarray:
    """The lag window's runs of samples, rows of (first sample, length), as
    `seis.dvv` takes them (acausal first)."""
    lo, hi = lag_window
    bounds = {
        "causal": [(lo, hi)],
        "acausal": [(-hi, -lo)],
        "both": [(-hi, -lo), (lo, hi)],
    }[side]
    if side == "both":  # those that the traces have
        if start_lag * sampling_rate > -1e-6:
            bounds = bounds[1:]
        elif start_lag * sampling_rate + n - 1 < 1e-6:
            bounds = bounds[:1]
    rows = []
    for a, b in bounds:
        first = math.ceil((a - start_lag) * sampling_rate - 1e-6)
        last = math.floor((b - start_lag) * sampling_rate + 1e-6)
        if first < 0 or last > n - 1:
            raise ValueError("lag_window reaches outside the traces")
        rows.append((first, last - first + 1))
    return np.array(rows, dtype=np.int64)


#: What the driver, as the binding, calls two of seis's options.
_BAND = {"frequency_min": "freqmin", "frequency_max": "freqmax"}


def _params(
    method: str, n, sampling_rate, start_lag, params
) -> tuple[dict, np.ndarray]:
    given = {_BAND.get(name, name): value for name, value in params.items()}
    p: dict = {**DEFAULTS[method], **given}
    lo, hi = (float(v) for v in p.pop("lag_window"))
    seg = segments(n, sampling_rate, start_lag, (lo, hi), p["side"])
    lag = start_lag + np.arange(n) / sampling_rate
    p["min_lag"], p["max_lag"] = lo, hi
    p["sampling_rate"] = sampling_rate
    if method in ("mwcs", "wcc") and p["window_step"] is None:
        p["window_step"] = (
            round(p["window_length"] * sampling_rate) // 2
        ) / sampling_rate
    ends = [i for first, count in seg for i in (first, first + count - 1)]
    t_max = max(abs(lag[i]) for i in ends)
    if method == "dtw":
        p["max_shift"] = max(math.ceil(p["max_dvv"] * t_max * sampling_rate), 1)
    if method == "stretching" and p["n_stretch"] is None:
        # seis's default grid (seis_dvv::stretching::grid_points).
        half = max(math.ceil(4 * p["max_dvv"] * p["freqmax"] * t_max), 1)
        p["n_stretch"] = 2 * half + 1
    return p, seg


def run(jobs, *, repeat: int = 0) -> list[dict]:
    """
    Run SeisDvv.jl on ``jobs`` in one Julia process.

    Each job is a dict of ``method`` (``"stretching"``, ``"mwcs"``,
    ``"wcc"`` or ``"dtw"``), ``reference`` (1-D), ``current`` (2-D, one trace
    per row), ``sampling_rate``, ``start_lag`` and ``params`` (seis's
    keywords of the method). Returns one dict of 2-D arrays (current traces x
    values) per job, in seis's units: ``dvv`` and ``dvv_error`` (fractions)
    and the method's others (see ``seisdvv.jl``); with ``repeat``, also
    ``elapsed``, the mean wall time (s) of ``repeat`` full runs after a run
    on the first current trace that compiles the code.
    """
    exe, proj = julia(), project()
    if exe is None or proj is None:
        raise FileNotFoundError(
            f"SeisDvv.jl oracle missing: set {JULIA_VARIABLE} (or put julia on "
            f"PATH) and {PROJECT_VARIABLE} to a project made by {SETUP}"
        )
    with tempfile.TemporaryDirectory(prefix="seis-seisdvv-") as tmp:
        root = Path(tmp)
        for k, job in enumerate(jobs):
            ref = np.ascontiguousarray(job["reference"], dtype=np.float64)
            cur = np.atleast_2d(np.asarray(job["current"], dtype=np.float64))
            fs, start = float(job["sampling_rate"]), float(job["start_lag"])
            p, seg = _params(job["method"], len(ref), fs, start, job.get("params", {}))
            # The driver reads one sample past each segment's end (MWCS, WCC):
            # a zero sample after the traces keeps that in bounds. No window
            # holds it.
            ref = np.append(ref, 0.0)
            cur = np.hstack([cur, np.zeros((len(cur), 1))])
            d = root / f"job{k:05d}"
            d.mkdir()
            (d / "method.txt").write_text(job["method"])
            (d / "params.txt").write_text(
                "".join(f"{name} {value}\n" for name, value in p.items())
            )
            np.save(d / "input_reference.npy", ref)
            np.save(d / "input_current.npy", cur)
            np.save(d / "input_lag.npy", start + np.arange(len(ref)) / fs)
            np.save(d / "input_segments.npy", seg)
        command = [exe, f"--project={proj}", str(DRIVER), str(root), str(repeat)]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"SeisDvv.jl failed:\n{done.stderr[-4000:]}")
        results = []
        for k in range(len(jobs)):
            d = root / f"job{k:05d}"
            out = {
                f.stem: np.load(f)
                for f in d.glob("*.npy")
                if not f.stem.startswith("input_")
            }
            if "elapsed" in out:
                out["elapsed"] = float(out["elapsed"][0])
            results.append(out)
        return results
