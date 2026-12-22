"""Helpers of the ``seis.catalog`` tests: catalogs of known b-value, and
SeismoStats, the reference implementation."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

#: The variable that names the Python of an environment with SeismoStats 1.0.1.
SEISMOSTATS_VARIABLE = "SEIS_SEISMOSTATS_PYTHON"

LN10 = np.log(10.0)


def sample(rng, n: int, b: float = 1.0, lowest: float = 0.95) -> np.ndarray:
    """``n`` magnitudes from ``lowest`` up that follow the
    Gutenberg-Richter law of slope ``b``."""
    return lowest + rng.exponential(1 / (b * LN10), n)


def rounded(magnitudes, magnitude_bin: float) -> np.ndarray:
    """The magnitudes rounded to ``magnitude_bin`` (0: as they are)."""
    if not magnitude_bin:
        return magnitudes
    return np.round(np.round(magnitudes / magnitude_bin) * magnitude_bin, 9)


def event_table(magnitudes, minutes=None) -> dict[str, pd.DataFrame]:
    """A catalog (a mapping of tables) of events ``minutes`` after 2024
    begins, one a minute by default."""
    n = len(magnitudes)
    minutes = np.arange(n) if minutes is None else minutes
    columns = {
        "event_id": [f"event {i}" for i in range(n)],
        "time": pd.Timestamp("2024-01-01") + pd.to_timedelta(minutes, "min"),
        "latitude": np.zeros(n),
        "longitude": np.zeros(n),
        "magnitude": magnitudes,
    }
    return {"events": pd.DataFrame(columns)}


def have_seismostats() -> bool:
    """Whether `SEISMOSTATS_VARIABLE` names a file."""
    return Path(os.environ.get(SEISMOSTATS_VARIABLE, "")).is_file()


#: SeismoStats is AGPL-3, so it runs in a process of its own.
_SEISMOSTATS = """
import json, sys, warnings
sys.tracebacklimit = 0
import numpy as np
from seismostats.analysis import (
    BPositiveBValueEstimator, ClassicAValueEstimator, ClassicBValueEstimator,
    estimate_mc_b_stability, estimate_mc_maxc)

warnings.simplefilter("ignore")
out = []
for case in json.load(sys.stdin):
    m, bin_, mc = np.array(case["magnitudes"]), case["magnitude_bin"], case["mc"]
    b, a, plus = (
        ClassicBValueEstimator(), ClassicAValueEstimator(), BPositiveBValueEstimator()
    )
    b.calculate(m, mc=mc, delta_m=bin_)
    result = {"b": float(b.b_value), "b_std": float(b.std), "n": int(b.n)}
    a.calculate(m, mc=mc, delta_m=bin_, m_ref=0.0, b_value=b.b_value)
    result["a"] = float(a.a_value)
    plus.calculate(m, mc=float(m.min()), delta_m=bin_, dmc=case["dmc"])
    result |= {"plus": float(plus.b_value), "plus_std": float(plus.std)}
    result["plus_n"] = int(plus.n)
    if bin_:
        result["maxc"] = float(estimate_mc_maxc(m, fmd_bin=bin_)[0])
    if 0 < bin_ <= 0.2:  # (at least two cutoffs in its range of 0.5)
        mc, info = estimate_mc_b_stability(m, delta_m=bin_, stop_when_passed=False)
        result["stability"] = None if mc is None else float(mc)
        result["cutoffs"] = [float(x) for x in info["mcs_tested"]]
        result["instability"] = [float(x) for x in info["diff_bs"]]
    out.append(result)
print(json.dumps(out))
"""


def seismostats(cases: list[dict]) -> list[dict]:
    """SeismoStats's results for ``cases`` of ``magnitudes``,
    ``magnitude_bin``, ``mc`` and ``dmc`` (its smallest difference)."""
    text = json.dumps([{**c, "magnitudes": list(c["magnitudes"])} for c in cases])
    python = os.environ[SEISMOSTATS_VARIABLE]
    run = subprocess.run(
        [python, "-c", _SEISMOSTATS],
        input=text,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    return json.loads(run.stdout.splitlines()[-1])  # (it prints lines of its own)
