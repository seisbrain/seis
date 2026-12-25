"""Centroid moment tensors with ISOLA (Sokos & Zahradník; ISOLA-BaBoo 2024)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from seis._patch._convert import warn_skipped
from seis._patch._spool import _spool
from seis._seis import isola as _isola
from seis.citations import cite
from seis.core import _lanes, _warn
from seis.core import tables as T
from seis.core._checks import in_order, not_negative, positive
from seis.core._params import Defaults, check_settings, compiled_names, takes_settings
from seis.core._uncertainty import ONE_SIGMA
from seis.core.earth import ModelLike, model_for
from seis.core.select import _located_origins
from seis.core.stations import StationLookup, StationsLike, warn_sea_level
from seis.core.traveltime import _first_arrival
from seis.exceptions import GreensStoreError
from seis.source.isola import _catalog as C
from seis.warnings import (
    EventSkippedWarning,
    MissingStationWarning,
    MissingWaveformWarning,
    RiskySettingWarning,
    SearchEdgeWarning,
)

#: Trial-source data per call of the elementary seismograms (bytes).
CHUNK_BYTES = 256 * 2**20

#: The parameters of the binding that are options of `moment_tensors()`.
_OPTIONS = ("mode", "time_shift", "covariance", "seed")

SETTINGS = Defaults({k: v for k, v in _isola.DEFAULTS.items() if k not in _OPTIONS})
"""
The ``settings`` of `moment_tensors()` and their defaults, in SI units. Give
only those that you change. The function's docstring says what each one does.
"""

#: The settings of what is prepared here for the binding's search.
_PREPARED = (
    "horizontal_spacing",
    "noise_length",
    "source_time_function",
    "source_duration",
    "datum",
    "receiver_depth",
)

#: The settings that a covariance uses, of those that not all of them use.
_OF_COVARIANCE = {
    "none": ("data_variance",),
    "toeplitz": ("regularization",),
    "nonstationary": ("moving_window", "regularization"),
    "noise": ("noise_length", "regularization"),
}

#: The settings of the posterior, which the modes "double_couple" and "fixed"
#: have not.
_OF_POSTERIOR = ("n_samples", "data_variance")

_INVERSION_TYPES = {
    "full": "general",
    "deviatoric": "zero trace",
    "double_couple": "double couple",
    "fixed": "double couple",
}
_STF_TYPES = {"triangle": "triangle", "boxcar": "box car"}

#: The columns of the ``trials`` of `moment_tensors()`.
_TRIALS = {
    "event_id": "str",
    "latitude": "float64",
    "longitude": "float64",
    "depth": "float64",
    "time": "datetime64[ns]",
    "correlation": "float64",
    "variance_reduction": "float64",
    "double_couple": "float64",
}


class MomentTensors(NamedTuple):
    """What `moment_tensors()` finds."""

    #: The catalog with the new moment tensors.
    catalog: Any
    #: A row for each trial source of each event: how well it fits.
    trials: pd.DataFrame


@cite(
    "sokos2008",
    "sokos2013",
    "zahradnik2018isola",
    "zahradnik2025isola2024",
    "zahradnik2026baboo",
    "zahradnik2025isolababoo",
    "vackar2017",
    "kikuchi1991",
)
@compiled_names(
    freqmin="frequency_min",
    freqmax="frequency_max",
    time_shift=("time_shift_min", "time_shift_max"),
)
@takes_settings(SETTINGS)
def moment_tensors(
    catalog,
    stations: StationsLike,
    velocity_model: ModelLike | None,
    waveforms,
    *,
    frequency_min: float,
    frequency_max: float,
    window_length: float,
    store=None,
    trial_depths: float | Sequence[float] | None = None,
    search_radius: float = 0.0,
    time_shift_min: float = -10.0,
    time_shift_max: float = 10.0,
    mode: str = "deviatoric",
    covariance: str = "none",
    seed: int = 0,
    station_settings: pd.DataFrame | None = None,
    settings: Mapping | None = None,
) -> MomentTensors:
    """
    Compute the centroid moment tensors of a catalog's events.

    ISOLA (Sokos & Zahradník, 2008) fits the records of each event with the
    seismograms of a 1D model, at trial depths and times around its origin, and
    takes the tensor, depth and time that fit best.

    Parameters
    ----------
    catalog : path, Catalog, Event, EventTables or pandas.DataFrame
        Located events: anything `seis.core.to_tables()` reads.
    stations : path, Inventory or pandas.DataFrame
        A station file, an inventory (seis's or ObsPy's), or a table with ``network``,
        ``station``, ``latitude``, ``longitude`` and ``elevation`` (m).
    velocity_model : LayeredModel, pandas.DataFrame, str, PathLike or None
        The layers, with ``vs``, ``density``, ``qp`` and ``qs``: a model, a table or the
        path of a file. None with a ``store``.
    waveforms : Spool, Patch, Stream or mapping
        The records of all events, or a mapping of event ids to those of each:
        velocity or displacement, without the instrument response, at one
        sampling rate. Those that state no unit (``data_units``) are taken as
        velocity. A station needs three components, without a gap in the window.
    frequency_min, frequency_max : float
        The band (Hz) in which the records are fitted. ``frequency_max`` can be at most
        a quarter of the sampling rate.
    window_length : float
        Length (s) of the records from the origin time on. The S waves of the
        farthest station must be in it: its distance over 2000 m/s holds them.
    store : seis.synthetic.Store, optional
        Green's functions computed before, for the distances of the stations and
        the trial depths, in place of ``velocity_model``.
    trial_depths : float or sequence of float, optional
        Depths (m below sea level) that are tried; by default the origin's and
        those 1 to 5 km above and below it.
    search_radius : float, default 0.0
        Half the width (m) of the square around the epicenter in which positions
        are tried; with 0 the epicenter alone.
    time_shift_min, time_shift_max : float, default -10.0 and 10.0
        First and last trial time (s after the origin time) at which the source
        starts.
    mode : str, default "deviatoric"
        What the tensor can be: ``"full"``, ``"deviatoric"`` (no change of volume,
        so no collapse and no explosion), ``"double_couple"``, or ``"fixed"``, the
        strike, dip and rake of the setting ``mechanism``, of which only the moment
        is found.
    covariance : str, default "none"
        How the noise of the data is described: ``"none"`` (white noise, with
        uncertainties only if the setting ``data_variance`` says how strong it is),
        ``"noise"`` (from the records before the event, four times
        ``window_length`` of them), or from the residuals, ``"toeplitz"`` or
        ``"nonstationary"``.
    seed : int, default 0
        Seed of the random numbers.
    station_settings : pandas.DataFrame, optional
        The stations to use, by ``network`` and ``station``, and where they differ
        ``weight``, ``frequency_min``, ``frequency_max`` (Hz), and ``use_z``,
        ``use_n`` and ``use_e``, False to leave a component out. All stations by
        default.
    settings : dict, optional
        The other parameters, only those you change, such as
        ``{"time_shift_step": 0.5}``:

        - ``mechanism``, default None: For ``mode="fixed"``: strike, dip and rake
          (degrees).
        - ``horizontal_spacing``, default 1000: Spacing (m) of the positions within
          ``search_radius``.
        - ``time_shift_step``, default None: Step of the trial times (s); None: one
          sample.
        - ``source_time_function``, default "step": Of the source: ``"step"``,
          ``"triangle"`` or ``"boxcar"``, which start at the trial time: the
          centroid's time is that of their middle, half the duration later.
        - ``source_duration``, default None: Duration (s) of a triangle or boxcar.
        - ``datum``, default None: Elevation (m) of the model's top; None: the
          ground of each station.
        - ``receiver_depth``, default None: Depth (m) of all receivers below the
          model's top; None: that of each sensor.
        - ``n_bootstrap``, default 100: Bootstrap resamples of the stations; 0 for
          none. None are made of a single station.
        - ``noise_length``, default None: For ``covariance="noise"``: seconds before
          the origin time in which the noise is measured; None: four times
          ``window_length``.
        - ``n_samples``, default 3000: Samples of the tensor from which its
          uncertainties come, at least 2; none with the modes ``"double_couple"``
          and ``"fixed"``, and no effect with ``"none"`` without ``data_variance``.
        - ``data_variance``, default None: For ``"none"``: variance of the noise
          (m²) in the filtered displacement; None: no uncertainties.
        - ``moving_window``, default None: For ``"nonstationary"``: window (s) in
          which the size of the residuals is taken; None: 301 samples.
        - ``regularization``, default 0.01: For ``"toeplitz"``, ``"nonstationary"``
          and ``"noise"``: share of the largest variance that is added to the
          diagonal.

    Returns
    -------
    catalog : Catalog or EventTables
        The catalog, of the kind given. Each event that was inverted has a new
        preferred focal mechanism with its ``moment_tensor`` (N·m), nodal planes
        and a comment on the fit, a centroid origin and a new
        preferred magnitude Mw.
    trials : pandas.DataFrame
        A row per trial source of each event that was inverted: ``event_id``;
        ``latitude``, ``longitude`` (degrees) and ``depth`` (m) of the source;
        and at its best trial time the ``time`` of the centroid, the
        ``correlation``, the ``variance_reduction`` (%) and the share of the
        ``double_couple`` (0 to 1), all four missing where no time has a solution.
        The correlation (0 to 1) is that of the records, whitened if there is a
        ``covariance``, with the seismograms of the solution: the catalog has the
        trial where it is highest.

    Examples
    --------
    An earthquake made with `seis.synthetic`, and its tensor from the records:

    ```python
    import numpy as np
    import pandas as pd

    import seis.source.isola as isola
    from seis import core, source, synthetic

    model = pd.DataFrame({"depth_min": [0.0, 3000.0], "vp": [5000.0, 6200.0],
                          "vs": [2900.0, 3600.0], "density": [2500.0, 2800.0],
                          "qp": [300.0, 600.0], "qs": [150.0, 300.0]})
    stations = pd.DataFrame({"network": "XX", "station": ["A", "B", "C"],
                             "latitude": [0.3, -0.2, 0.05],
                             "longitude": [0.1, 0.3, -0.4], "elevation": 0.0})
    events = core.EventTables(
        events=pd.DataFrame({"event_id": ["example"], "time": ["2024-01-01"],
                             "latitude": 0.0, "longitude": 0.0, "depth": 8000.0}))
    store = synthetic.hspec96.compute(model, source_depths=[7000.0, 8000.0, 9000.0],
                                   distances=np.arange(30e3, 50e3, 1e3),
                                   sampling_rate=2.0, duration=110.0, lead=10.0)
    truth = source.double_couple_tensor(30.0, 60.0, 90.0, 1e15)
    src = synthetic.source(0.0, 0.0, 8000.0, "2024-01-01", moment_tensor=truth)
    records = synthetic.seismograms(store, src, stations, quantity="velocity")
    out = isola.moment_tensors(
        events, stations, None, records, store=store,
        frequency_min=0.02, frequency_max=0.1, window_length=100.0,
        trial_depths=[7000.0, 8000.0, 9000.0],
    )
    (mt,) = out.catalog.focal_mechanisms["moment_tensor"].iloc[0]
    print(mt.scalar_moment, mt.double_couple, mt.variance_reduction)
    print(out.trials[["depth", "correlation", "double_couple"]])
    ```

    More in the [ISOLA guide](../user-guide/isola.qmd).
    """
    return _moment_tensors(False, **locals())


def _moment_tensors(
    legacy: bool,
    catalog,
    stations,
    velocity_model,
    waveforms,
    *,
    frequency_min,
    frequency_max,
    window_length,
    store,
    trial_depths,
    search_radius,
    time_shift_min,
    time_shift_max,
    mode,
    covariance,
    seed,
    station_settings,
    settings,
) -> MomentTensors:
    """`moment_tensors()`, or that of `seis.source.isola.legacy`."""
    from seis.synthetic import _pairs

    if (velocity_model is None) == (store is None):
        raise ValueError("give either a velocity_model or a store")
    settings = check_settings(settings, SETTINGS)
    params: dict[str, Any] = dict(mode=mode, covariance=covariance, seed=seed)
    shifts = {"time_shift_min": time_shift_min, "time_shift_max": time_shift_max}
    for name, value in (params | shifts).items():
        if value is None:
            raise ValueError(f"{name}: must not be None")
    params["time_shift"] = in_order("time_shift", *shifts.values(), equal=True)
    _isola.check_params(**params, **settings)
    others = {name for names in _OF_COVARIANCE.values() for name in names}
    others -= {*_OF_COVARIANCE[covariance]}
    settings = check_settings(settings, SETTINGS, others, f"covariance={covariance!r}")
    if mode in ("double_couple", "fixed"):
        settings = check_settings(settings, SETTINGS, _OF_POSTERIOR, f"mode={mode!r}")
    if mode == "fixed":  # (a resample would find the same mechanism)
        settings = check_settings(
            settings, SETTINGS, ("n_bootstrap",), f"mode={mode!r}"
        )
        params["n_bootstrap"] = 0
    params |= settings
    opts = {k: params.pop(k, SETTINGS[k]) for k in _PREPARED}
    low = not_negative("frequency_min", frequency_min)
    frequency_min, frequency_max = in_order("frequency", low, frequency_max)
    window_length = positive("window_length", window_length)
    if max(map(abs, params["time_shift"])) >= window_length:
        raise ValueError(
            "time_shift_min and time_shift_max: must be shorter than window_length "
            f"({window_length:g} s), got {params['time_shift']}"
        )
    horizontal_spacing = opts["horizontal_spacing"]
    search_radius = not_negative("search_radius", search_radius)
    if 0 < search_radius < horizontal_spacing:
        raise ValueError(
            "search_radius: smaller than horizontal_spacing, it has no effect, got "
            f"{search_radius} and {horizontal_spacing}"
        )
    if trial_depths is not None:
        depths = np.asarray(trial_depths, dtype=np.float64)
        if depths.ndim > 1 or not depths.size or not np.isfinite(depths).all():
            raise ValueError("trial_depths: must be one or more finite depths")
        trial_depths = np.unique(depths)
    noise_length = None
    if covariance == "noise":
        noise_length = opts["noise_length"] or 4.0 * window_length
    station_settings = C.check_station_settings(station_settings)
    model = None
    if velocity_model is not None:  # (as a store has it)
        model = _pairs.model_table(model_for("ISOLA", velocity_model))
    layers = _from_top(model if store is None else store.velocity_model)
    lookup = StationLookup(stations)
    tables = T.given_tables(catalog)
    refs = _located_origins(tables)
    missing_waveforms: dict[str, list[str]] = {}
    missing_stations: list[str] = []
    no_elevation: list[str] = []
    skipped: list[str] = []
    refused: list[str] = []
    short: list[str] = []
    logs: list[str] = []
    events, trials = [], []
    shared = None if isinstance(waveforms, Mapping) else _lanes.lanes(waveforms)
    for origin in C.rows_of(refs):
        lanes = shared
        if lanes is None:
            lanes = _lanes.lanes(_spool(waveforms.get(origin.event_id, []), logs))
        rec = C.records(
            origin,
            lanes,
            lookup,
            station_settings,
            window_length=window_length,
            frequency_min=frequency_min,
            frequency_max=frequency_max,
            noise_length=noise_length,
            datum=opts["datum"],
            receiver_depth=opts["receiver_depth"],
            missing_waveforms=missing_waveforms,
            missing_stations=missing_stations,
            no_elevation=no_elevation,
        )
        if rec is None:
            skipped.append(f"{origin.event_id} (no usable station)")
            continue
        # (the model's top is the lowest ground of the event's stations)
        top = 0.0 - rec.stations["top"].min()
        depths = np.array([origin.depth]) if trial_depths is None else trial_depths
        if depths[0] <= top:
            which = "the catalog's depth" if trial_depths is None else "a trial depth"
            skipped.append(
                f"{origin.event_id} ({which}, {depths[0]:g} m, is not below the "
                f"model's top at {top:g} m: give deeper trial_depths, or a higher top "
                "with the setting datum)"
            )
            continue
        if trial_depths is None:
            depths = origin.depth + C.DEPTH_OFFSETS
            depths = depths[depths > top]
        points = C.trial_sources(origin, depths, horizontal_spacing, search_radius)
        if store is not None and (
            why := _beyond_store(store, points, rec, opts["datum"])
        ):
            skipped.append(f"{origin.event_id} ({why})")
            continue
        try:
            out = _invert(rec, points, origin, model, store, opts, params, legacy)
        except GreensStoreError:
            raise
        except ValueError as e:
            refused.append(str(e))
            skipped.append(f"{origin.event_id} ({e})")
            continue
        if not out["tensor"][out["best_point"], out["best_shift"]].any():
            # the fixed mechanism's moment is negative wherever it fits
            skipped.append(
                f"{origin.event_id} (the fixed mechanism fits only with a "
                "negative moment: try its rake + 180)"
            )
            continue
        short.extend(_before_s(rec, origin, layers))
        # rows now: the records and grids of each event are not kept
        events.append(_event_rows(origin, rec, points, out, opts, mode, layers))
        trials.append(_trials(origin, points, out, opts))
    if refused and len(refused) == len(refs):
        raise ValueError(refused[0])  # (no fault of an event, but of the call)
    warn_skipped(list(dict.fromkeys(logs)))
    _warn.warn_events(
        MissingStationWarning,
        "without coordinates",
        missing_stations,
        noun="station(s)",
    )
    warn_sea_level(no_elevation)
    for why, names in missing_waveforms.items():
        _warn.warn_events(MissingWaveformWarning, why, names, noun="station(s)")

    _warn.warn_events(
        RiskySettingWarning,
        "whose window ends before the S waves at some stations: give a longer "
        "window_length=",
        short,
    )
    _warn.warn_events(EventSkippedWarning, "without a moment tensor", skipped)
    results = _rows(events) if events else {}
    none = pd.DataFrame(columns=[*_TRIALS]).astype(_TRIALS)
    return MomentTensors(
        T.output_results(catalog, tables, results),
        pd.concat(trials, ignore_index=True) if trials else none,
    )


def _beyond_store(store, points: pd.DataFrame, rec, datum: float | None) -> str | None:
    """Why ``store`` cannot be used: the trial sources, below the model's top at
    each station, are not all among its source depths; None if they are."""
    depth = points["depth"].to_numpy()
    top = rec.stations["top"].to_numpy()
    need = depth.min() + top.min(), depth.max() + top.max()
    have = store.index["source_depth_min"].min(), store.index["source_depth_max"].max()
    if have[0] <= need[0] + 1e-6 and need[1] <= have[1] + 1e-6:
        return None
    above, advice = "the datum", ""
    if datum is None:
        above = "the stations' elevations"
        advice = ", or give the settings datum and receiver_depth=0"
    return (
        f"the store's source depths ({have[0]:.10g} to {have[1]:.10g} m) do not cover "
        f"the trial depths plus {above} ({need[0]:.10g} to {need[1]:.10g} m): compute "
        f"the store for these, give other trial_depths={advice}"
    )


def _check_ends(store, points: np.ndarray, until: np.ndarray) -> None:
    """``ValueError`` if the traces of ``store`` at ``points`` (rows of source
    depth, receiver depth and distance) end before the window does (``until``, s)
    and before the slowest S wave of its model, if it has one: the final values that
    follow would stand for waves."""
    from seis.synthetic import _synth

    vs = store.velocity_model["vs"]
    slowest = np.hypot(points[:, 0] - points[:, 1], points[:, 2]) / vs[vs > 0].min()
    missing = (np.fmin(until, slowest) - _synth.ends(store, points)).max()
    if missing > 1e-6:
        held = (store.index["time_max"] - store.index["lead"]).min()
        raise ValueError(
            "the store's seismograms end before the S waves: compute it with a "
            f"duration of {math.ceil(held + missing)} s or more"
        )


def _from_top(model) -> pd.DataFrame:
    """The layers with their depths below the model's top, as those of the sources
    are (the top of a whole space is -inf)."""
    return model.assign(depth=(model["depth"] - model["depth"].min()).fillna(0.0))


def _before_s(rec, origin, model) -> list[str]:
    """The event, if the window ends before the direct S wave can be at one of
    the stations: a straight ray at the fastest S velocity above the source."""
    dist = C.geometry(pd.DataFrame([origin]), rec.stations)[0][0]
    depth = np.maximum(origin.depth + rec.stations["top"].to_numpy(), 0.0)
    fastest = np.array([model["vs"][model["depth"] <= z].max() for z in depth])
    end = rec.start + (rec.data.shape[-1] - 1) / rec.sampling_rate
    late = np.hypot(dist, depth) > fastest * end
    if not late.any():
        return []
    return [
        f"{origin.event_id} ({end.max():.3g} s; {late.sum()} of {len(late)} stations)"
    ]


def _first_p(rec, source, model) -> float:
    """When the first P wave of ``source`` is at the nearest station (s after its
    time)."""
    if model.empty:  # (a store may have none)
        return math.inf
    dist = C.geometry(pd.DataFrame([source]), rec.stations)[0][0]
    top, receiver = rec.stations[["top", "receiver_depth"]].to_numpy()[dist.argmin()]
    depth = max(source.depth + top, receiver)
    return _first_arrival(model, depth, dist.min(), "P", receiver)[0]


def _invert(
    rec, points, origin, model, store, opts, params: dict, legacy: bool
) -> dict:
    """The binding's results for one event."""
    from seis import synthetic
    from seis.synthetic import _pairs, _synth

    dist, az, baz = C.geometry(points, rec.stations)
    depth = points["depth"].to_numpy(dtype=np.float64)
    top = rec.stations["top"].to_numpy()
    rdepth = rec.stations["receiver_depth"].to_numpy()
    rate, ns, motion = rec.sampling_rate, len(rec.stations), rec.motion
    n = rec.data.shape[-1]
    frequency_max = float(rec.frequency_max.max())
    if frequency_max > rate / 4:
        raise ValueError(
            "frequency_max: can be at most a quarter of the sampling rate, got "
            f"{frequency_max:g} Hz for records of {rate:g} Hz"
        )
    if store is not None:
        pairs = depth[:, None] + top, np.tile(rdepth, (len(depth), 1)), dist
        until = np.tile(rec.start + (n - 1) / rate, len(depth))
        _check_ends(store, np.column_stack([x.ravel() for x in pairs]), until)
    else:
        try:
            store = _pairs.for_pairs(
                model,
                distances=dist,
                source_depths=depth[:, None] + top[None, :],
                receiver_depths=rdepth,
                frequency_max=frequency_max,
                sampling_rate=rate,
                duration=(n - 1) / rate + float(np.max(rec.start)),
                components=synthetic.MOMENT_COMPONENTS,
            )
        except GreensStoreError as e:
            names = rec.stations["network"] + "." + rec.stations["station"]
            raise GreensStoreError(
                f"event {origin.event_id}, stations {', '.join(names)}: {e}; take a "
                "lower frequency_max or leave out the farthest stations "
                "(station_settings), or compute a store covering them, in parts if "
                "need be (seis.synthetic.hspec96.compute, seis.synthetic.concat), and "
                "give it as store="
            ) from e
    stf = opts["source_time_function"]
    per_point = ns * 3 * 6 * n * 8
    chunk = max(1, CHUNK_BYTES // per_point)

    def elementary(start, stop):
        k = stop - start
        out = _synth.basis_arrays(
            store,
            source_depth=(depth[start:stop, None] + top[None, :]).ravel(),
            receiver_depth=np.tile(rdepth, k),
            distance=dist[start:stop].ravel(),
            azimuth=az[start:stop].ravel(),
            back_azimuth=baz[start:stop].ravel(),
            elements=C.ELEMENTS,
            source_time_function=stf,
            duration=opts["source_duration"],
            quantity=motion,
            components=C.COMPONENTS,
            sampling_rate=rate,
            highest=frequency_max,
            start=np.tile(rec.start, k),
            npts=n,
        )
        return out["data"].reshape(k, ns, 3, 6, n)

    # (filtered from rest, an offset would be a step at the window's start)
    noise = rec.noise
    if noise is not None:
        noise = noise - np.median(noise, axis=-1, keepdims=True)
    if ns == 1:  # (the weight of a single station changes nothing)
        params = params | {"n_bootstrap": 0}
    return _isola.moment_tensors(
        rec.data - rec.offset[..., None],
        elementary,
        rec.weights,
        rec.frequency_min,
        rec.frequency_max,
        rate,
        n_points=len(points),
        chunk_points=chunk,
        noise=noise,
        motion=motion,
        legacy_isola=legacy,
        **params,
    )


def _event_rows(origin, rec, points, out, opts, mode, model) -> tuple:
    """The new origin, magnitude and focal mechanism rows of one event's
    solution, and its notes for a `RiskySettingWarning` and a
    `SearchEdgeWarning` (None if not)."""
    from seis import source

    p, s = out["best_point"], out["best_shift"]
    best = out["tensor"][p, s]
    row = source.decompose_moment_tensor(best[None]).iloc[0]
    vr = float(out["variance_reduction"][p, s])
    cn = float(out["condition_number"][p, s])

    stats = _posterior(out["samples"], out["probability"], points, out["shifts"])
    solved = np.isfinite(out["correlation"])
    depth, shift = float(points["depth"][p]), float(out["shifts"][s])
    depths = points["depth"][solved.any(axis=1)]
    stats["depth"] = _at_least_a_cell(stats["depth"], depths, depth)
    shifts = out["shifts"][solved.any(axis=0)]
    stats["time"] = _at_least_a_cell(stats["time"], shifts, shift)
    oid = T.new_ids(C.PROGRAM, "origin", 1)[0]
    mid = T.new_ids(C.PROGRAM, "magnitude", 1)[0]
    stf = opts["source_time_function"]
    origin_row = {
        "event_id": origin.event_id,
        "resource_id": oid,
        "preferred": False,
        "time": _centroid_time(origin, shift, opts),
        "latitude": float(points["latitude"][p]),
        "longitude": float(points["longitude"][p]),
        "depth": depth,
        "time_uncertainty": stats["time"],
        "time_confidence_level": ONE_SIGMA if np.isfinite(stats["time"]) else np.nan,
        "depth_uncertainty": stats["depth"],
        "depth_confidence_level": ONE_SIGMA if np.isfinite(stats["depth"]) else np.nan,
        "origin_type": "centroid",
        "evaluation_mode": "automatic",
    }
    magnitude_row = {
        "event_id": origin.event_id,
        "resource_id": mid,
        "origin_id": oid,
        "magnitude": float(row["moment_magnitude"]),
        "magnitude_uncertainty": stats["mw"],
        "magnitude_confidence_level": ONE_SIGMA if np.isfinite(stats["mw"]) else np.nan,
        "station_count": float(len(rec.stations)),
    }
    used = rec.weights > 0
    data_used = {
        "wave_type": "combined",
        "station_count": int(used.any(axis=1).sum()),
        "component_count": int(used.sum()),
        "shortest_period": _period(rec.frequency_max.max()),
        "longest_period": _period(rec.frequency_min.min()),
    }
    # ISOLA (`legacy`) leaves the deviatoric solution where it finds no double
    # couple
    if mode == "double_couple" and not out["constrained"][p, s]:
        mode = "deviatoric"
    mt = C.moment_tensor(
        best,
        stats["errors"],
        row,
        vr,
        _INVERSION_TYPES[mode],
        oid,
        mid,
        data_used,
        None if stf == "step" else (_STF_TYPES[stf], opts["source_duration"]),
    )
    text = (
        f"ISOLA variance reduction {100 * vr:.2f} %; condition number {cn:.2f}; "
        f"trial source {p + 1} of {len(points)}; time shift "
        f"{shift:g} s; stations {data_used['station_count']}; worst fits "
        f"{_worst_stations(rec, out)}"
    )
    if (kagan := _bootstrap_kagan(out["bootstrap"], row)) is not None:
        text += f"; bootstrap median Kagan angle {kagan:.1f} deg"
    skip = ("scalar_moment", "moment_magnitude", "iso", "clvd", "double_couple")
    mechanism_row = {
        "event_id": origin.event_id,
        "triggering_origin_id": origin.resource_id,
        **{k: float(v) for k, v in row.items() if k not in skip},
        "moment_tensor": (mt,),
        "waveform_ids": C.waveform_ids(
            [c for c, u in zip(rec.channels, used.ravel(), strict=True) if u]
        ),
        "comments": (text,),
    }
    early = bound = None
    first = shift + _first_p(rec, points.iloc[p], model)
    if first < 0:
        early = f"{origin.event_id} (time shift {shift:g} s, P wave at {first:.3g} s)"
    if ends := _search_ends(points, p, out["shifts"], s, solved[p]):
        bound = f"{origin.event_id} ({', '.join(ends)})"
    return origin_row, magnitude_row, mechanism_row, early, bound


def _centroid_time(origin, shift: float, opts) -> pd.Timestamp:
    # a triangle or boxcar starts at the time shift: its centroid is half
    # its duration later
    step = opts["source_time_function"] == "step"
    half = 0.0 if step else 0.5 * opts["source_duration"]
    return origin.time + pd.Timedelta(seconds=shift + half)


def _trials(origin, points: pd.DataFrame, out: dict, opts) -> pd.DataFrame:
    """The rows of ``trials`` of one event: each of its trial sources at the time
    shift of the highest correlation, by which the search takes its best."""
    from seis import source

    found = np.nan_to_num(out["correlation"], nan=-1.0)
    each = np.arange(len(points)), found.argmax(axis=1)
    tensor = out["tensor"][each]
    # without a solution it is NaN, or 0 where a fixed mechanism's moment is negative
    solved = pd.Series(np.abs(tensor).sum(axis=1) > 0)
    parts = source.decompose_moment_tensor(tensor)
    fit = pd.DataFrame(
        {
            "time": [_centroid_time(origin, s, opts) for s in out["shifts"][each[1]]],
            "correlation": found[each],
            "variance_reduction": 100.0 * out["variance_reduction"][each],
            "double_couple": parts["double_couple"],
        }
    ).where(solved)
    table = points.reset_index(drop=True).assign(event_id=origin.event_id, **fit)
    return table[[*_TRIALS]].astype(_TRIALS)


def _worst_stations(rec, out) -> str:
    """The three used stations of the lowest variance reduction, with it (%)."""
    used = (rec.weights > 0)[..., None]
    data = (used * out["data"] ** 2).sum((1, 2))
    misfit = (used * (out["data"] - out["synthetic"]) ** 2).sum((1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        fit = 1.0 - misfit / data  # (-inf of a dead station)
    names = (rec.stations["network"] + "." + rec.stations["station"]).tolist()
    order = [i for i in np.argsort(fit, kind="stable")[:3] if not np.isnan(fit[i])]
    return ", ".join(f"{names[i]} {100 * fit[i]:.0f} %" for i in order)


def _search_ends(points: pd.DataFrame, p: int, shifts, s: int, solved) -> list[str]:
    """The ends of the search that trial source ``p`` and time shift ``s``
    are at. A time is at an end if the one before or after it is outside of the
    search or has no solution there (``solved``); a search of one value has none."""
    depth = points["depth"].to_numpy()
    ends = []
    around = np.r_[False, solved, False]
    if len(shifts) > 1 and not (around[s] and around[s + 2]):
        ends.append(f"time shift {shifts[s]:g} s")
    if depth.min() < depth.max() and depth[p] in (depth.min(), depth.max()):
        ends.append(f"depth {depth[p]:g} m")
    if points["edge"][p]:
        ends.append("edge of the grid")
    return ends


def _rows(events: list[tuple]) -> dict[str, pd.DataFrame]:
    """The new origins, magnitudes and focal mechanisms of the events'
    `_event_rows()`."""
    origin_rows, magnitude_rows, mechanism_rows, early, bound = zip(
        *events, strict=True
    )
    _warn.warn_events(
        RiskySettingWarning,
        "whose window begins after the first P wave at the nearest station: give an "
        "earlier origin time",
        [x for x in early if x is not None],
    )
    _warn.warn_events(
        SearchEdgeWarning,
        "with the best solution at an end of the search, which bounds it: widen "
        "the search (time_shift_min and time_shift_max, trial_depths or search_radius)",
        [x for x in bound if x is not None],
    )
    return {
        "origins": _new("origins", list(origin_rows)),
        "magnitudes": _new(
            "magnitudes",
            list(magnitude_rows),
            magnitude_type="Mw",
            method_id=f"smi:local/seis/method/{C.PROGRAM}/Mw",
            evaluation_mode="automatic",
            preferred=True,
        ),
        "focal_mechanisms": _new(
            "focal_mechanisms", list(mechanism_rows), evaluation_mode="automatic"
        ),
    }


def _new(table: str, rows: list[dict], **scalars) -> pd.DataFrame:
    """`seis.core.tables.new_rows()` of a list of row dicts."""
    columns: dict[str, Any] = {k: [r[k] for r in rows] for k in rows[0]}
    for k, v in list(columns.items()):
        if k not in ("comments", "moment_tensor", "waveform_ids"):
            columns[k] = np.asarray(v, dtype=object if isinstance(v[0], str) else None)
    return T.new_rows(table, C.PROGRAM, **columns, **scalars)


def _period(frequency: float) -> float | None:
    """The period (s) of a band edge, None for 0 or infinity."""
    return 1.0 / float(frequency) if 0 < frequency < np.inf else None


def _posterior(samples: dict, probability, points: pd.DataFrame, shifts) -> dict:
    """Standard deviations of the posterior: of the tensor's elements and
    Mw from its samples (NaN with fewer than two), of the centroid's depth
    (m) and time (s) from the ``probability`` grid (point, shift; NaN
    without one)."""
    from seis import source

    p = np.asarray(probability, dtype=np.float64)
    total = p.sum()
    depth = time = np.nan
    if total > 0:  # NaN without a posterior
        p = p / total
        depth = _spread(points["depth"].to_numpy(dtype=np.float64), p.sum(axis=1))
        time = _spread(np.asarray(shifts, dtype=np.float64), p.sum(axis=0))
    errors, mw = np.full(6, np.nan), np.nan
    if len(samples["point"]) >= 2:
        errors = samples["tensor"].std(axis=0, ddof=1)
        mws = source.decompose_moment_tensor(samples["tensor"])["moment_magnitude"]
        mw = float(np.nanstd(mws.to_numpy(), ddof=1))
    # (samples that do not differ measure nothing)
    errors, mw = np.where(errors > 0, errors, np.nan), mw if mw > 0 else np.nan
    return {"errors": errors, "depth": depth, "time": time, "mw": mw}


def _spread(values: np.ndarray, weights: np.ndarray) -> float:
    """The standard deviation of ``values`` of probabilities ``weights``."""
    mean = (weights * values).sum()
    return float(np.sqrt((weights * (values - mean) ** 2).sum()))


def _at_least_a_cell(spread: float, values, best: float) -> float:
    """``spread``, or if larger the standard deviation of a value anywhere in
    the cell of ``best``: the spacing there of the ``values`` that have a
    solution, over √12. NaN where one has."""
    nodes = np.unique(values)
    if len(nodes) < 2:
        return np.nan
    spacing = np.gradient(nodes)[np.searchsorted(nodes, best)]
    return float(np.maximum(spread, spacing / math.sqrt(12.0)))


def _bootstrap_kagan(bootstrap: dict, best) -> float | None:
    """The median Kagan angle (degrees) of the bootstrap solutions from
    the best one; None without them."""
    from seis import source

    if not len(bootstrap["point"]):
        return None
    planes = source.decompose_moment_tensor(bootstrap["tensor"])
    angles = source.kagan_angle(
        planes["strike_1"].to_numpy(),
        planes["dip_1"].to_numpy(),
        planes["rake_1"].to_numpy(),
        best["strike_1"],
        best["dip_1"],
        best["rake_1"],
    )
    return float(np.nanmedian(angles))


__all__ = ["SETTINGS", "moment_tensors"]
