"""Made-up surface waves of known velocities, and the programs that measure
dispersion too, in an environment of their own."""

from __future__ import annotations

import numpy as np
from catalog_helpers import run_elsewhere

import seis
from seis import surface

#: The environment variable naming the Python that has swprocess (GPL-3), SeisLib
#: and NoisePy, whose releases need older versions of Python and of others.
DISPERSION_VARIABLE = "SEIS_DISPERSION_PYTHON"


def curve(model, periods, kind, *, wave, mode=0) -> np.ndarray:
    """The velocities of one mode, NaN where the model lacks it."""
    table = surface.dispersion(model, periods, wave=wave, n_modes=mode + 1)
    of = (table.velocity_type == kind) & (table["mode"] == mode)
    return table.velocity[of].to_numpy()


# --------------------------------------------------------- two stations, a crust


def pulse(
    truth, distance, *, npts=2048, step=1.0, first=-1024, wave="rayleigh", ahead=0.25
):
    """What sources all around two stations ``distance`` apart leave in their
    correlation: cos(kr - pi/4) at each frequency, at both sides of zero lag; or
    those in line with them, with ``ahead`` 0. The first sample is ``first``
    samples after zero lag."""
    f = np.fft.rfftfreq(npts, step)
    band = np.clip((f - 1 / 100) * 150, 0, 1) * np.clip((0.3 - f) * 10, 0, 1)
    use = band > 0
    c = truth(1.0 / f[use], wave, "phase")
    spectrum = np.zeros(len(f), complex)
    kr = 2.0 * np.pi * f[use] * distance / c
    spectrum[use] = band[use] * np.cos(kr - ahead * np.pi) / np.sqrt(kr)
    return np.roll(np.fft.irfft(spectrum, npts), -first)


def correlations(x, *, step=1.0, first=None, channel="HHZ") -> seis.Patch:
    """A patch of correlations, a row for each, of which nothing else is known;
    zero lag is in the middle without the ``first`` sample's lag."""
    x = np.atleast_2d(x)
    first = -(x.shape[1] // 2) if first is None else first
    lag = step * (first + np.arange(x.shape[1]))
    ids = [f"XX.S{k}..{channel}" for k in range(len(x))]
    return seis.Patch(x, {"lag_time": lag, "seed_id": ids}, ("seed_id", "lag_time"))


# --------------------------------------------------------------- a line on a soil

CHANNELS, SPACING, RATE, SAMPLES = 48, 2.0, 500.0, 1000


def shots(truth, n=1, *, second=0.0, noise=0.1, seed=0, back=False) -> seis.Patch:
    """``n`` shots before a line, of a pulse of 20 Hz: each with the fundamental
    mode of ``truth(periods, mode)``, a ``second`` one and noise of its own."""
    rng = np.random.default_rng(seed)
    f = np.fft.rfftfreq(SAMPLES, 1.0 / RATE)
    on = (f > 2.5) & (f < 80.0)
    x = np.arange(CHANNELS) * SPACING
    shape = (f[on] / 20) ** 2 * np.exp(1 - (f[on] / 20) ** 2 - 0.2j * np.pi * f[on])
    u = np.zeros((CHANNELS, len(f)), complex)
    for mode, size in enumerate((1.0, second)):
        if size:
            late = (x[::-1] if back else x)[:, None] / truth(1 / f[on], mode)
            wave = size * shape * np.exp(-2j * np.pi * f[on] * late)
            u[:, on] += np.where(np.isfinite(late), wave, 0.0)
    u = np.fft.irfft(u, SAMPLES)
    data = u + noise * np.abs(u).max() * rng.normal(size=(n, *u.shape))
    coords = {
        "shot": np.arange(n),
        "distance": seis.get_coord(x, units="m"),
        "time": np.arange(SAMPLES) / RATE * 1e9 * np.timedelta64(1, "ns"),
    }
    return seis.Patch(data, coords, ("shot", "distance", "time"))


# ------------------------------------------------------------ the other programs

_ELSEWHERE = """
import ast, importlib.util, json, sys, warnings
from pathlib import Path
sys.tracebacklimit = 0
warnings.simplefilter("ignore")
import numpy as np


def swprocess(x, step, places, velocities, band):
    from swprocess.array1d import Array1D
    from swprocess.sensor1c import Sensor1C
    from swprocess.source import Source
    from swprocess.wavefieldtransforms import WavefieldTransformRegistry

    line = [Sensor1C(t, step, x=p, y=0, z=0) for t, p in zip(x, places)]
    kind = WavefieldTransformRegistry.create_class("phaseshift")
    settings = {"fmin": band[0], "fmax": band[1]}
    f, power = kind.transform(Array1D(line, Source(-10, 0, 0)), velocities, settings)
    image = kind(f, velocities, power)
    image.normalize()
    return f, power, image.find_peak_power()


def seislib_earthquake(x, step, distances, reference, periods):
    from obspy import Stream, Trace, UTCDateTime
    from obspy.core import AttribDict
    from seislib.eq import TwoStationMethod

    records = [Stream([Trace(t, {"delta": step})]) for t in x]
    for record, distance in zip(records, distances):
        record[0].stats.sac = AttribDict(dist=distance)
    pair = TwoStationMethod(reference, periods[0], periods[-1], len(periods))
    pair.preprocess(*records, otime=UTCDateTime(0).timestamp, fs=1 / step)
    return pair.measure_dispersion().T


def seislib_noise(x, step, distance, reference, periods):
    from seislib.an import extract_dispcurve

    f = np.fft.rfftfreq(len(x), step)
    on = (f > 1 / periods[-1]) & (f < 1 / periods[0])
    spectrum = np.fft.rfft(x).real[on]
    return extract_dispcurve(f[on], spectrum, distance, reference, cmin=2)[1].T


def noisepy(x, step, distance, periods, velocities):
    import pycwt, scipy.interpolate

    # The one function, as its module imports others that the release lacks; and
    # what noisepy/imaging/dispersion_analysis.py, a script, does before it.
    folder = importlib.util.find_spec("noisepy").submodule_search_locations[0]
    source = Path(folder, "functions_2019/noise_module.py").read_text()
    found = [f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)]
    found = [f for f in found if f.name == "extract_dispersion"]
    exec(compile(ast.Module(found, []), "noise_module.py", "exec"), globals())
    first, last = distance / velocities[-1] / step, distance / velocities[0] / step
    k = np.arange(int(first), int(last))
    cwt, _, f, *_ = pycwt.cwt(x[k], step, 1 / 12, -1, -1, "morlet")
    on = (f >= 1 / periods[-1]) & (f <= 1 / periods[0])
    power = np.abs(cwt[on]) ** 2
    image = scipy.interpolate.interp2d(distance / (k * step), 1 / f[on], power)
    image = image(velocities, periods)
    image /= image.max(axis=1, keepdims=True)
    return extract_dispersion(image, periods, velocities)


call, given = json.load(sys.stdin)
given = {k: np.array(v) if isinstance(v, list) else v for k, v in given.items()}
print(json.dumps([np.asarray(a).tolist() for a in globals()[call](**given)]))
"""


def elsewhere(call: str, **given) -> list[np.ndarray]:
    """What ``swprocess``, ``seislib_earthquake``, ``seislib_noise`` or
    ``noisepy`` gives, see the script."""
    given = {k: np.asarray(v).tolist() for k, v in given.items()}
    results = run_elsewhere(DISPERSION_VARIABLE, _ELSEWHERE, [call, given])
    return [np.array(a) for a in results]
