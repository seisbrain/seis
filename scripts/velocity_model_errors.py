"""
The true errors of `seis.locate.invert_velocity_model()` over those it states:
the numbers of ``docs/about/velocity_model.qmd``, which describes the earths.
"""

import warnings

import numpy as np
import pandas as pd

import seis.warnings as sw
from seis import LayeredModel, examples, locate

TOPS = np.array([0.0, 3000.0, 8000.0, 15000.0])
VP = np.array([5000.0, 5700.0, 6200.0, 6800.0])
START = LayeredModel(depth_min=TOPS, vp=VP, vs=VP / 1.73).to_frame()
#: What is wrong with the data, for each setting: how many picks are 2 s off, and
#: how far the tops of the earth are from those of the model (m).
SETTINGS = {
    "as assumed": (0.0, 0.0),
    "1 % of the picks 2 s off": (0.01, 0.0),
    "5 % of the picks 2 s off": (0.05, 0.0),
    "tops 500 m off": (0.0, 500.0),
    "tops 1000 m off": (0.0, 1000.0),
}


def earth(rng, moved):
    """An earth whose velocities are as far from the start model as its default
    uncertainties say, and grow with depth."""
    while True:
        vp, vs = (START[v] * np.exp(0.1 * rng.normal(size=4)) for v in ("vp", "vs"))
        tops = np.r_[0.0, TOPS[1:] + moved * rng.normal(size=3)]
        steps = [np.diff(vp), np.diff(vs), np.diff(tops) - 1000.0, vp - 1.5 * vs]
        if min(s.min() for s in steps) > 0.0:
            return LayeredModel(depth_min=tops, vp=vp, vs=vs).to_frame()


def run(seed, wrong, moved):
    """Whether it warned, the true over the stated errors of the velocities,
    delays, depths and origin times, and the errors of the first (%, s, m, s)."""
    rng = np.random.default_rng(seed)
    truth = earth(rng, moved)
    data = examples.make_synthetic(
        n_events=60, velocity_model=truth, pick_noise=0.05, seed=seed,
        event_radius=25000.0, depth_min=1000.0, depth_max=18000.0,
    )  # fmt: skip
    picks = data.catalog.picks.copy()
    stations = np.unique(picks["station"])
    late = rng.normal(0.0, 0.15, (len(stations), 2))
    late[:, 0] -= late[:, 0].mean()
    is_s = (picks["phase_hint"] == "S").to_numpy(dtype=int)
    shift = late[np.searchsorted(stations, picks["station"]), is_s]
    shift += (
        2.0 * rng.choice([-1.0, 1.0], len(picks)) * (rng.random(len(picks)) < wrong)
    )
    picks["time"] += pd.to_timedelta(shift, unit="s")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        located, _, layers, delays, _ = locate.invert_velocity_model(
            data.catalog.replace(picks=picks), data.inventory, START
        )
    warned = any(w.category is sw.PoorFitWarning for w in caught)
    names = ["vp", "vs"]
    if moved:
        # The time through each layer of the model, in the earth and the model.
        fine = np.linspace(0.0, 1.0, 1001)[:-1]
        inside = np.append(TOPS, 18000.0)
        z = inside[:-1, None] + np.diff(inside)[:, None] * fine
        rows = truth.iloc[np.searchsorted(truth["depth_min"], z.ravel(), "right") - 1]
        slowness = 1.0 / rows[names].to_numpy().reshape(*z.shape, 2)
        true = 1.0 / slowness.mean(axis=1)
    else:
        true = truth[names].to_numpy()
    v = layers[names].to_numpy()
    doubt = layers[[f"{n}_uncertainty" for n in names]].to_numpy()
    d = delays[["p_delay", "s_delay"]].to_numpy()
    d_doubt = delays[["p_delay_uncertainty", "s_delay_uncertainty"]].to_numpy()
    o = located.origins[located.origins["preferred"]].merge(
        data.truth, on="event_id", suffixes=("", "_true")
    )
    depth = (o["depth"] - o["depth_true"]).to_numpy()
    time = (o["time"] - o["time_true"]).dt.total_seconds().to_numpy()
    return warned, {
        "velocities": ((v - true) / doubt, 100.0 * (v / true - 1.0)),
        "delays": ((d - late) / d_doubt, d - late),
        "depths": (depth / o["depth_uncertainty"].to_numpy(), depth),
        "origin times": (time / o["time_uncertainty"].to_numpy(), time),
    }


if __name__ == "__main__":
    n = 100
    for setting, (wrong, moved) in SETTINGS.items():
        warned, results = zip(
            *(run(seed, wrong, moved) for seed in range(n)), strict=True
        )
        print(f"{setting}: {sum(warned)} of {n} runs warned")
        for what in results[0]:
            ratio, error = (
                np.abs(np.concatenate([np.ravel(r[what][k]) for r in results]))
                for k in (0, 1)
            )
            within = [f"{np.mean(ratio < k):.0%} within {k}" for k in (1, 2)]
            print(f"  {what:12}  median error {np.median(error):.3g}", *within)
