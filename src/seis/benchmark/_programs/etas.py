"""The ETAS model: `fit_etas` against the inversion of etas 4.1.0 on random
catalogs of the model, longer and longer ones of the same region and rates.
etas starts from the parameters that made the catalog, seis from its own guess.
etas runs in an environment of its own (`VARIABLE`) and is timed there."""

from __future__ import annotations

import numpy as np

from seis import catalog
from seis.benchmark._harness import Case
from seis.benchmark._programs import _data, _python

TITLE = "ETAS model"
SHORT = "etas"
ORIGINAL = "etas 4.1.0 (Python: NumPy, SciPy)"
VARIABLE = "SEIS_ETAS_PYTHON"
VERSION = "4.1.0"
CASES = {
    "fit": Case("years", (2, 5, 10, 20), quick=(2,), realistic=10, label="fit"),
}
#: The model of the catalogs (SI units), of magnitudes from 2.95 up.
MODEL = {
    "background_rate": 0.4,
    "k": 0.2,
    "alpha": 1.5,
    "c": 600.0,
    "p": 1.1,
    "tau": 1e8,
    "d": 1e6,
    "gamma": 1.2,
    "q": 1.7,
    "b_value": 1.0,
    "reference_magnitude": 2.95,
}
REGION = [(34.0, -119.0), (34.0, -115.0), (37.0, -115.0), (37.0, -119.0)]
COMPLETENESS, MAGNITUDE_BIN = 3.0, 0.1
START = np.datetime64("2010-01-01")
DAY = 86400.0

_SCRIPT = """
import numpy as np
import pandas as pd
from etas import inversion


def prepare(given):
    events = pd.DataFrame({k: given.pop(k) for k in
        ("time", "latitude", "longitude", "magnitude")})
    events["time"] = pd.to_datetime(events["time"])
    return given | {"catalog": events, "shape_coords": given["shape_coords"].tolist()}


def run(given):
    given = given | {"catalog": given["catalog"].copy()}
    fit = inversion.ETASParameterCalculation(given)
    fit.prepare()
    fit.invert()
"""


def missing() -> str | None:
    return _python.missing(VARIABLE, "etas", VERSION)


def setup(case, size):
    end = START + np.timedelta64(365 * size, "D")

    def make():
        tables, _ = catalog.simulate_etas(MODEL, REGION, START, end, seed=1)
        events = tables.origins[["event_id", "time", "latitude", "longitude"]]
        magnitudes = tables.magnitudes.set_index("event_id")["magnitude"]
        magnitude = magnitudes[events["event_id"]].to_numpy()
        bins = np.round(magnitude / MAGNITUDE_BIN) * MAGNITUDE_BIN
        return {"events": events.assign(magnitude=np.round(bins, 1))}

    return _data.cached(f"etas-{size}", make), end


def run_seis(case, inputs, threads):
    tables, end = inputs
    catalog.fit_etas(
        tables,
        COMPLETENESS,
        REGION,
        time_min=START,
        time_max=end,
        magnitude_bin=MAGNITUDE_BIN,
    )


def first_guess() -> dict[str, float]:
    """`MODEL` in the terms of etas, which are in days and km."""
    m, days = MODEL, np.logspace(-9, 6, 1_000_001)
    c, tau, rho = m["c"] / DAY, m["tau"] / DAY, m["q"] - 1
    decay = np.trapezoid((days + c) ** -m["p"] * np.exp(-days / tau), days)
    corners = np.radians(REGION)
    south, north = corners[:, 0].min(), corners[:, 0].max()
    width = np.ptp(corners[:, 1])
    area = 6371.0**2 * width * (np.sin(north) - np.sin(south))  # km2
    return {
        "log10_mu": np.log10(m["background_rate"] / area),
        "log10_k0": np.log10(m["k"] * rho / np.pi / decay),
        "a": m["alpha"] + rho * m["gamma"],
        "log10_c": np.log10(c),
        "omega": m["p"] - 1,
        "log10_tau": np.log10(tau),
        "log10_d": np.log10(m["d"] / 1e6),
        "gamma": m["gamma"],
        "rho": rho,
    }


def original_inputs(inputs) -> tuple[dict, dict]:
    """The arrays and the settings that etas gets."""
    tables, end = inputs
    rows = tables["events"]
    names = ("latitude", "longitude", "magnitude")
    arrays = {k: rows[k].to_numpy(float) for k in names}
    arrays["time"] = rows["time"].to_numpy("datetime64[ns]")
    settings = {
        "auxiliary_start": str(START),
        "timewindow_start": str(START),
        "timewindow_end": str(end),
        "mc": COMPLETENESS,
        "delta_m": MAGNITUDE_BIN,
        "coppersmith_multiplier": 100,
        "earth_radius": 6371.0,
        "theta_0": first_guess(),
    }
    return arrays | {"shape_coords": np.array(REGION)}, settings


def run_original_batch(case, inputs, threads, reps):
    return _python.seconds(VARIABLE, _SCRIPT, *original_inputs(inputs), reps)
