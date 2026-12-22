"""
The true errors of `seis.surface.invert_dispersion()` over those it states, with
its defaults: the numbers of ``docs/about/surface.qmd``, which describes the
earths drawn and the two start models of each.
"""

import warnings

import numpy as np
import pandas as pd

import seis.warnings as sw
from seis import surface
from seis.core import velocity

R, L, P, G = "rayleigh", "love", "phase", "group"
# interfaces between, Vs at the top, Vs of the half-space, periods, data, top of
# the start model's half-space, and its line: depths and Vs
SETTINGS = {
    "site": (
        [2, 45], [120, 300], [500, 1200], [0.05, 0.8],
        [(R, P)], 57, ([0, 30], [200, 700]),
    ),
    "basin": (
        [150, 4500], [400, 900], [2600, 3500], [0.5, 8],
        [(R, P), (R, G)], 5700, ([0, 5e3], [800, 3e3]),
    ),
    "crust": (
        [1500, 45e3], [2300, 3400], [4250, 4650], [4, 50],
        [(R, P), (R, G), (L, P), (L, G)], 57e3, ([0, 4e4], [3200, 4500]),
    ),
}  # fmt: skip


def layers(tops, vs):
    vp = velocity.vp_from_vs(vs)
    return velocity.layered_model(tops, vp, vs, density=velocity.density_from_vp(vp))


def runs(rng, between, top, bottom, periods, data, deepest, line):
    """Whether it warned, and true over stated errors, from both start models."""
    n = rng.integers(3, 7)
    tops = np.r_[0.0, np.sort(np.exp(rng.uniform(*np.log(between), n)))]
    a, b = rng.uniform(*top), rng.uniform(*bottom)
    vs = np.r_[a, a + (b - a) * np.sort(rng.uniform(0.0, 1.0, n - 1)), b]
    for i in np.flatnonzero(rng.uniform(size=n - 1) < 0.2) + 1:
        vs[i] = vs[i - 1] * rng.uniform(0.8, 0.95)
    earth, periods = layers(tops, vs), np.geomspace(*periods, 16)
    curves = [
        surface.dispersion(earth, periods, wave=wave)[f"{of}_velocity"][0]
        .to_dataframe("velocity").reset_index()
        .assign(wave=wave, velocity_type=of)
        for wave, of in data
    ]  # fmt: skip
    d = pd.concat(curves, ignore_index=True).dropna().assign(mode=0)
    d["uncertainty"] = 0.01 * d.velocity
    d["velocity"] += d.uncertainty * rng.normal(size=len(d))
    first = min((d.velocity * d.period).min() / 4, deepest / 19)
    z = np.r_[0.0, np.cumsum(np.linspace(first, 2 * deepest / 19 - first, 19))]
    inside = np.linspace(z, np.r_[z[1:], 1.15 * z[-1]], 101)[:-1]
    true = vs[np.searchsorted(tops, inside, side="right") - 1].mean(0)
    middle = np.r_[(z[1:] + z[:-1]) / 2, z[-1]]
    c = d[(d.wave == R) & (d.velocity_type == P)]
    third = np.interp(middle, c.velocity * c.period / 3, 1.1 * c.velocity)
    for start in (np.interp(middle, *line), third):
        with warnings.catch_warnings(record=True) as given:
            warnings.simplefilter("always")
            model, errors, _ = surface.invert_dispersion(d, layers(z, start))
        warned = any(w.category is sw.PoorFitWarning for w in given)
        yield warned, ((model.vs.to_numpy() - true) / errors.vs_uncertainty).to_numpy()


if __name__ == "__main__":
    warnings.simplefilter("ignore", sw.ExtrapolationWarning)
    for name, setting in SETTINGS.items():
        rng = np.random.default_rng(2026)
        out = [r for _ in range(160) for r in runs(rng, *setting)]
        warned, e = (np.array(x) for x in zip(*out, strict=True))
        for which, x in (("all", e), ("without a warning", e[~warned])):
            each = np.sqrt((x**2).mean(1))
            print(
                f"{name}, {which}: {len(x)} runs, rms {np.sqrt((x**2).mean()):.1f}, "
                f"median {np.median(each):.2f}, above 3 in {(each > 3).sum()}; layers "
                f"within 1: {(abs(x) < 1).mean():.0%}, 2: {(abs(x) < 2).mean():.0%}"
            )
