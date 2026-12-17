"""TauP: `seis.taup` against ObsPy's `obspy.taup` on the bundled models
(iasp91, ak135 and PREM, from ObsPy's own model files).

``load`` gets models ready to use: ObsPy loads the tau models it ships
prebuilt (``.npz``), seis builds them from the model files (as it does on
the first use of a bundled model). ``build`` builds tau models from model
files in both: ObsPy's ``build_taup_model`` (which writes the ``.npz``
that ``TauPyModel`` then loads) against seis's reader and build. ``table``
computes every arrival of the phases P and S in iasp91 on a grid of
distances (0 to 100 degrees) by 100 source depths (0 to 99 km): ObsPy
with ``get_travel_times`` per distance and depth (one depth-corrected
model per depth), seis with `seis.taup.travel_times_arrays` over the
whole grid at once. Both compute the same arrivals; neither picks the
first (`seis.taup.travel_time_table` does that, with its own phase
groups, which ObsPy has no counterpart of)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import obspy.taup

from seis import taup
from seis._seis import taup as _taup
from seis.benchmark._harness import Case

TITLE = "TauP"
SHORT = "ObsPy"
ORIGINAL = "ObsPy 1.5.2 obspy.taup (Python and C)"
CASES = {
    "load": Case("models", (1, 3), quick=(1,), realistic=3, label="load models"),
    "build": Case("models", (1, 3), quick=(1,), realistic=3, label="build models"),
    "table": Case(
        "queries",
        (1_000, 10_000, 100_000),
        quick=(1_000,),
        realistic=100_000,
        label="P and S arrivals, 100 depths",
    ),
}
MODELS = ("iasp91.tvel", "ak135.tvel", "prem.nd")
DEPTHS = 100
RADIUS = 6371.0


def _model_files(n: int) -> list[Path]:
    data = Path(obspy.taup.__file__).parent / "data"
    return [data / name for name in MODELS[:n]]


def setup(case, size):
    if case != "table":
        return _model_files(size)
    n = max(1, size // DEPTHS)
    depths = np.linspace(0.0, 99.0, DEPTHS)  # km
    degrees = np.linspace(100.0 / n, 100.0, n)
    return depths, degrees


def _build(path: Path):
    parse = _taup.parse_nd if path.suffix == ".nd" else _taup.parse_tvel
    p = parse(path.read_text())
    return _taup.Model.from_profile(
        path.stem,
        p["depth"],
        p["vp"],
        p["vs"],
        p.get("moho"),
        p.get("cmb"),
        p.get("iocb"),
    )


def run_seis(case, inputs, threads):
    if case != "table":
        for path in inputs:
            _build(path)
        return None
    depths, degrees = inputs
    z = np.repeat(depths * 1000.0, len(degrees))
    x = np.tile(np.radians(degrees) * RADIUS * 1000.0, len(depths))
    taup.travel_times_arrays(z, x, phases=["P", "S"], velocity_model="iasp91")
    return None


def run_original(case, inputs, threads):
    if case == "load":
        for path in inputs:
            obspy.taup.TauPyModel(path.stem, cache=False)
        return None
    if case == "build":
        from obspy.taup.taup_create import build_taup_model

        with tempfile.TemporaryDirectory() as tmp:
            for path in inputs:
                build_taup_model(str(path), output_folder=tmp, verbose=False)
                obspy.taup.TauPyModel(str(Path(tmp) / f"{path.stem}.npz"))
        return None
    depths, degrees = inputs
    model = obspy.taup.TauPyModel("iasp91")
    for depth in depths:
        for degree in degrees:
            model.get_travel_times(depth, degree, ["P", "S"])
    return None
