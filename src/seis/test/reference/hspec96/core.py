"""Run hprep96, hspec96 and hpulse96 on a layered model."""

from __future__ import annotations

import math
import os

import numpy as np

from seis.test.reference._programs import run_program
from seis.test.reference._workdir import working_directory

#: hpulse96's trace order.
CPS_ORDER = (
    "ZDD", "RDD", "ZDS", "RDS", "TDS", "ZSS", "RSS", "TSS", "ZEX", "REX",
    "ZVF", "RVF", "ZHF", "RHF", "THF",
)  # fmt: skip

#: The factor from hpulse96's units and signs to seis's: cm per 1e20
#: dyne-cm or 1e15 dyne to m per N·m or N; its vertical force is downward
#: and its THF is the response to a force along -T.
TO_SEIS = {
    **{c: 1.0e-15 for c in CPS_ORDER[:10]},
    "ZVF": -1.0e-12,
    "RVF": -1.0e-12,
    "ZHF": 1.0e-12,
    "RHF": 1.0e-12,
    "THF": -1.0e-12,
}

_BOUNDARY_FLAG = {"free": "-TF", "halfspace": "-TH", "rigid": "-TR"}


def _model96(model) -> str:
    """A model96 file (km, km/s, g/cm³; Q 0 for none) of a model table."""
    lines = [
        "MODEL.01", "seis reference", "ISOTROPIC", "KGS", "FLAT EARTH", "1-D",
        "CONSTANT VELOCITY", "LINE08", "LINE09", "LINE10", "LINE11",
        " H VP VS RHO QP QS ETAP ETAS FREFP FREFS",
    ]  # fmt: skip
    top = model["top"].to_numpy()
    thick = np.append(np.diff(top), 0.0) / 1000.0

    def q(v):
        return v if math.isfinite(v) else 0.0

    for h, (_, row) in zip(thick, model.iterrows(), strict=True):
        lines.append(
            f"{h:.6f} {row.vp / 1000:.6f} {row.vs / 1000:.6f} "
            f"{row.density / 1000:.6f} {q(row.qp)} {q(row.qs)} 0 0 1 1"
        )
    return "\n".join(lines) + "\n"


def read_file96(text: str) -> list[tuple[str, float, np.ndarray]]:
    """The traces of hpulse96's file96 output: (component, t0, samples)."""
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        name = lines[i].strip()
        if name not in CPS_ORDER:
            i += 1
            continue
        npts = int(lines[i + 1].split()[-1])
        t0 = float(lines[i + 2].split()[-1])
        values: list[float] = []
        i += 3
        while len(values) < npts:
            values.extend(float(v) for v in lines[i].split())
            i += 1
        out.append((name, t0, np.array(values)))
    return out


#: hprep96's NL, hprep96's NDST and hpulse96's NSAMP.
_MAX_LAYERS, _MAX_DISTANCES, _MAX_FFT = 200, 500, 16384


def compute_arrays(
    velocity_model,
    *,
    source_depths,
    distances,
    receiver_depths=None,
    sampling_rate: float,
    duration: float,
    xleng: float | None = None,
    top_boundary: str = "free",
    reduction_velocity: float = math.inf,
    time_shift: float = 0.0,
    workdir: str | os.PathLike | None = None,
    timeout: float | None = 600.0,
) -> dict:
    """
    The basis traces of hprep96, hspec96 and ``hpulse96 -STEP``, in seis's
    convention (as `seis.greens.hspec96.compute_arrays()`).

    Parameters
    ----------
    velocity_model : pandas.DataFrame, xarray.Dataset or path
        As for `seis.greens.hspec96.compute()`.
    source_depths, distances, receiver_depths : array_like of float
        The grid (m; depths below the model top); receivers at the top if
        None. One run per
        source and receiver depth.
    sampling_rate, duration : float
        Hz and s: ``round(duration * sampling_rate) + 1`` samples.
    xleng : float, optional
        Bouchon's source spacing (m, hprep96 ``-XL``); hprep96's choice if
        None.
    top_boundary : str, default "free"
        ``"free"``, ``"halfspace"`` or ``"rigid"`` (hprep96 ``-TF``,
        ``-TH``, ``-TR``).
    reduction_velocity : float, default inf
        m/s (the dfile's ``VRED``, 0 for inf).
    time_shift : float, default 0.0
        The dfile's ``TSHIFT`` (s).
    workdir : path, optional
        Keep the files of the runs there (one subdirectory per depth pair).
    timeout : float, optional
        Seconds per program run.

    Returns
    -------
    dict
        ``data`` (source depth, receiver depth, distance, component, time;
        components in seis's order, m per N·m or N), ``t0`` (source depth,
        receiver depth, distance), ``dt``, ``xleng`` (m, per source and
        receiver depth) and the grid.
    """
    from seis.core.velocity import _layer_table
    from seis.greens._store import MODEL_COLUMNS

    model = _layer_table(velocity_model, MODEL_COLUMNS, program="hspec96")
    sd = np.atleast_1d(np.asarray(source_depths, dtype=np.float64))
    rd = np.atleast_1d(
        np.asarray([0.0] if receiver_depths is None else receiver_depths, float)
    )
    d = np.atleast_1d(np.asarray(distances, dtype=np.float64))
    dt = 1.0 / float(sampling_rate)
    n = round(float(duration) * float(sampling_rate)) + 1
    # the original's fixed arrays: NL layers (with the two depths inserted),
    # NDST distances, NSAMP samples of the FFT
    if len(model) + 2 > _MAX_LAYERS:
        raise ValueError(f"the original takes at most {_MAX_LAYERS - 2} layers")
    if len(d) > _MAX_DISTANCES:
        raise ValueError(f"the original takes at most {_MAX_DISTANCES} distances")
    if 1 << max(n - 1, 1).bit_length() > _MAX_FFT:
        raise ValueError(f"the original takes at most {_MAX_FFT} samples")
    vred = reduction_velocity / 1000.0 if math.isfinite(reduction_velocity) else 0.0
    dfile = "".join(f"{r / 1000.0} {dt} {n} {time_shift} {vred}\n" for r in d)
    names = list(CPS_ORDER)
    seis_order = [
        "ZSS", "RSS", "TSS", "ZDS", "RDS", "TDS", "ZDD", "RDD", "ZEX", "REX",
        "ZVF", "RVF", "ZHF", "RHF", "THF",
    ]  # fmt: skip
    data = np.zeros((len(sd), len(rd), len(d), len(seis_order), n))
    t0 = np.zeros((len(sd), len(rd), len(d)))
    xl = np.zeros((len(sd), len(rd)))
    with working_directory(workdir) as wd:
        for i, hs in enumerate(sd):
            for j, hr in enumerate(rd):
                run = wd / f"pair-{i}-{j}"
                run.mkdir(exist_ok=True)
                (run / "model.mod").write_text(_model96(model))
                (run / "dfile").write_text(dfile)
                args = ["-M", "model.mod", "-d", "dfile", "-ALL"]
                args += [
                    "-HS",
                    f"{hs / 1000.0}",
                    "-HR",
                    f"{hr / 1000.0}",
                ]
                args.append(_BOUNDARY_FLAG[top_boundary])
                if xleng is not None:
                    args += ["-XL", f"{xleng / 1000.0}"]
                run_program("hprep96", args, cwd=run, timeout=timeout)
                header = (run / "hspec96.dat").read_text().splitlines()
                xl[i, j] = float(header[6].split()[0]) * 1000.0
                run_program("hspec96", [], cwd=run, timeout=timeout)
                f96 = run_program(
                    "hpulse96", ["-D", "-i", "-STEP"], cwd=run, timeout=timeout
                ).stdout
                traces = read_file96(f96)
                assert len(traces) == len(d) * len(names), "hpulse96 output"
                for k, (name, start, values) in enumerate(traces):
                    m = k // len(names)
                    c = seis_order.index(name)
                    data[i, j, m, c] = values[:n] * TO_SEIS[name]
                    t0[i, j, m] = start
    return {
        "data": data,
        "t0": t0,
        "dt": dt,
        "xleng": xl,
        "source_depths": sd,
        "receiver_depths": rd,
        "distances": d,
        "components": seis_order,
    }
