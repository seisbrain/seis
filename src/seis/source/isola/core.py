"""
ISOLA centroid moment tensors (Sokos & Zahradník; ISOLA-BaBoo 2024):
`moment_tensors()` for catalogs and `moment_tensors_arrays()` for arrays.
Every quantity is in SI base units (m, s, N·m, Hz; angles in degrees).
"""

from __future__ import annotations

import itertools
import math
import re
import warnings
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from seis._patch._convert import warn_skipped
from seis._patch._spool import _spool
from seis._seis import isola as _isola
from seis.citations import cite
from seis.core import _lanes, _warn
from seis.core import tables as T
from seis.core._params import Defaults
from seis.core._uncertainty import ONE_SIGMA
from seis.core.select import _located_origins
from seis.core.stations import StationLookup, warn_sea_level
from seis.exceptions import GreensStoreError
from seis.source.isola import _catalog as C
from seis.warnings import (
    CoarseStoreWarning,
    EventSkippedWarning,
    IllConditionedWarning,
    MissingStationWarning,
    MissingWaveformWarning,
    PoorFitWarning,
    SearchEdgeWarning,
    ShortSourceWarning,
    StationPositionWarning,
)

_CITE = (
    "sokos2008",
    "sokos2013",
    "zahradnik2018isola",
    "zahradnik2025isola2024",
    "zahradnik2026baboo",
    "zahradnik2025isolababoo",
    "vackar2017",
    "kikuchi1991",
)

WINDOW_SAMPLES = 1024
"""ISOLA's record length (samples): the default window."""

MAX_CONDITION_NUMBER = 10.0
"""ISOLA's rule of thumb: a condition number above 10 is an ill-posed
inversion (Zahradník & Sokos, 2018)."""

MIN_VARIANCE_REDUCTION = 0.5
"""Fits below this variance reduction are poor (Vackář et al., 2017;
Zahradník & Sokos, 2018)."""

#: Trial-source data per call of the elementary seismograms (bytes).
CHUNK_BYTES = 256 * 2**20

_ENGINE = tuple(_isola.DEFAULTS)

DEFAULTS = Defaults(
    {
        **_isola.DEFAULTS,
        "window_length": None,
        "noise_duration": None,
        "depths": None,
        "horizontal_spacing": 1000.0,
        "search_radius": 0.0,
        "source_time_function": "step",
        "source_duration": None,
        "datum": None,
        "receiver_depth": None,
        "max_condition_number": MAX_CONDITION_NUMBER,
        "min_variance_reduction": MIN_VARIANCE_REDUCTION,
    }
)
"""
Defaults of the parameters left ``None``. From the Rust binding: the
inversion (``mode``, ``mechanism``, ``motion``), the time shifts
(``time_shift_min``, ``time_shift_max``, s; ``time_shift_step`` None for
one sample), the data covariance (``covariance``, ``data_variance`` m²
or None for ISOLA's guess, ``correlation_time`` and ``moving_window`` s
or None for ISOLA's 100 and 301 samples, ``regularization``,
``covariance_iterations``) and the uncertainty (``n_samples``,
``n_bootstrap``, ``n_best``, ``jackknife``, ``seed``), and
``legacy_isola``. Of `moment_tensors()`: ``window_length`` (s; None for
ISOLA's `WINDOW_SAMPLES` samples), ``noise_duration`` (s; None for one
to `seis.source.isola._catalog.NOISE_WINDOWS` windows), the trial
sources (``depths`` None for the origin's depth plus
`seis.source.isola._catalog.DEPTH_OFFSETS`, ``horizontal_spacing`` and
``search_radius`` in m), the source time function
(``source_time_function``, ``source_duration`` s), the model's top
(``datum``, ``receiver_depth``, m) and the warning thresholds
``max_condition_number`` and ``min_variance_reduction``.
"""

LIMITS = MappingProxyType(dict(_isola.LIMITS))
"""
Largest inputs of a call (more are a ValueError): ``max_cells`` trial
sources times time shifts, ``max_shifts`` time shifts, ``max_samples``
posterior samples, ``max_bootstrap`` replicates, ``max_kept`` bootstrap
solutions in all and ``max_record`` samples per record.
"""

_INVERSION_TYPES = {
    "full": "general",
    "deviatoric": "zero trace",
    "double_couple": "double couple",
    "fixed": "double couple",
}
_STF_TYPES = {"triangle": "triangle", "boxcar": "box car"}


def _per_station(value, name: str, n: int) -> np.ndarray:
    """A float per station: one for all, or one each."""
    v = np.asarray(value, dtype=np.float64)
    if v.ndim == 0:
        return np.full(n, float(v))
    if v.shape != (n,):
        raise ValueError(
            f"{name} must be one value or one per station ({n}), not {v.shape}"
        )
    return v


@cite(*_CITE)
def moment_tensors_arrays(
    data,
    elementary,
    *,
    sampling_rate: float,
    freqmin,
    freqmax,
    weights=None,
    distance=None,
    noise=None,
    n_points: int | None = None,
    chunk_points: int | None = None,
    mode: str | None = None,
    mechanism=None,
    motion: str | None = None,
    time_shift_min: float | None = None,
    time_shift_max: float | None = None,
    time_shift_step: float | None = None,
    covariance: str | None = None,
    data_variance: float | None = None,
    correlation_time: float | None = None,
    moving_window: float | None = None,
    regularization: float | None = None,
    covariance_iterations: int | None = None,
    n_samples: int | None = None,
    n_bootstrap: int | None = None,
    n_best: int | None = None,
    jackknife: bool | None = None,
    seed: int | None = None,
    legacy_isola: bool | None = None,
    _debug_input_addresses: bool = False,
) -> dict[str, Any]:
    r"""
    The centroid moment tensor of one event from records and elementary
    seismograms: ISOLA's grid search over trial sources and time shifts.

    Parameters
    ----------
    data : array_like of float
        Shape (station, 3, time): the records (``motion``, m/s or m) of
        three components of each station, sample 0 at time 0 of the
        elementary seismograms (the trial origin time); the components in
        any order that ``elementary`` shares.
    elementary : array_like of float or callable
        Shape (trial source, station, 3, 6, time): the seismograms of the
        unit elements ``Mrr, Mtt, Mpp, Mrt, Mrp, Mtp`` (1 N·m each,
        QuakeML's order with r up, t south, p east) of each trial source,
        in the motion, components and samples of ``data``; or a callable
        ``elementary(start, stop)`` returning that array for trial sources
        ``start`` to ``stop - 1``, called for ``chunk_points`` at a time
        so that the search never holds them all.
    sampling_rate : float
        Hz, of ``data``, ``elementary`` and ``noise``.
    freqmin, freqmax : float or array_like of float
        The band (Hz), one for all stations or one each: ISOLA's causal
        4th-order Butterworth band-pass, applied to records and elementary
        seismograms alike. ``freqmin`` 0 is ``1 / (n dt)``, the record's
        length; ``freqmax`` at or above the Nyquist frequency leaves a
        high-pass; 0 and ``inf`` together leave the records unfiltered.
    weights : array_like of float, optional
        Shape (station, 3): ISOLA's weights, multiplying records and
        elementary seismograms alike; 0 leaves a component out. All 1 if
        None.
    distance : array_like of float, optional
        Per station (m): the epicentral distance, for the default
        ``data_variance``.
    noise : array_like of float, optional
        Shape (station, 3, samples): noise before the event, in the
        motion, components and sampling rate of ``data``, for
        ``covariance="noise"``.
    n_points : int, optional
        The number of trial sources, needed when ``elementary`` is a
        callable.
    chunk_points : int, optional
        Trial sources per call of a callable ``elementary``; all if None.
    mode : str, default "deviatoric"
        ``"full"`` (6 elements), ``"deviatoric"`` (5, no isotropic part),
        ``"double_couple"`` (the deviatoric tensor constrained to a double
        couple, ISOLA's LAGRA) or ``"fixed"`` (the double couple of
        ``mechanism``, only its moment free).
    mechanism : sequence of float, optional
        Strike, dip and rake (degrees) of the ``"fixed"`` mode.
    motion : str, default "velocity"
        The ground motion of the inputs, ``"velocity"`` or
        ``"displacement"``. Velocities are integrated to displacement
        after filtering (ISOLA's running sum), so the fits compare
        displacements.
    time_shift_min, time_shift_max : float, default -10, 10
        The range of the centroid time after time 0 of the records (s),
        rounded to whole samples.
    time_shift_step : float, optional
        Step of the time shifts (s, rounded to whole samples); one sample
        if None.
    covariance : str, default "none"
        The data covariance $C_D$: ``"none"`` (white noise of
        ``data_variance``), or ISOLA 2024's ``"exponential"`` (a station's
        residual variance with correlation ``exp(-|Δt| / correlation_time)``),
        ``"toeplitz"`` (the residual's autocovariance),
        ``"nonstationary"`` (the autocovariance scaled by the residual's
        moving standard deviation over ``moving_window``), or
        Bayesian ISOLA's ``"noise"`` (the autocovariance of ``noise``).
        One block per station and component; the residual ones come from
        the previous search's best fit, ``covariance_iterations`` times.
        The autocovariances' lags are tapered to a tenth of their record
        (untapered, ISOLA's residual ones understate the errors about
        twice; ``legacy_isola`` keeps them), so they resolve correlations
        up to a tenth of it. Band-passed noise is correlated over about
        ``sampling_rate / (freqmax - freqmin)`` samples, so in narrow
        bands the tapered ones still understate the errors. In the
        calibration (`tests/isola/test_isola_calibration.py`: full mode,
        a 160-sample window band-passed to 0.02-0.08 Hz), ``"toeplitz"``
        and ``"nonstationary"`` understated them by up to 1.6 times at
        1 Hz and 2 at 2 Hz (2 at 1 Hz on velocity records), ``"noise"``
        with a record of four windows by up to 1.3 at 1 Hz and 1.4 at
        2 Hz. ``"exponential"`` weighs the fit but understates the errors
        several-fold at its default correlation: about 2 to 3.4 times for
        white noise, 5.5 to 12 times in that band, and the centroid's 19
        times on velocity records. For uncertainties, use ``"noise"``
        with a record of four or more windows, the least biased.
    data_variance : float, optional
        $\sigma^2$ (m², the variance of one sample of the filtered
        displacement) of ``"none"``: scales the posterior and the model
        covariance only. If None, the square of the largest filtered
        displacement of the farthest used station (ISOLA's guide; the
        weakest without ``distance``).
    correlation_time : float, optional
        Of ``"exponential"`` (s); ISOLA's 100 samples if None.
    moving_window : float, optional
        Of ``"nonstationary"`` (s); ISOLA's 301 samples if None.
    regularization : float, default 0.01
        Added to the diagonal of the ``"toeplitz"``, ``"nonstationary"``
        and ``"noise"`` covariances, as a fraction of the largest variance
        of the station's components (ISOLA's 1/100). The
        ``"exponential"`` covariance is positive definite without it and,
        as in ISOLA, takes none.
    covariance_iterations : int, default 1
        Searches with a residual covariance after the first (white) one.
    n_samples : int, default 3000
        Posterior samples of the tensor (``"full"`` and ``"deviatoric"``;
        0 for none).
    n_bootstrap : int, default 100
        Bayesian-bootstrap replicates (ISOLA-BaBoo; 0 for none).
    n_best : int, default 1
        Solutions kept per replicate, by correlation (as the best one).
    jackknife : bool, default False
        Repeat the search without each used station.
    seed : int, default 0
        Seed of the posterior samples and the bootstrap weights.
    legacy_isola : bool, default False
        ISOLA's unshifted Gram matrix for every time shift, with a
        covariance its fit of the plain (not whitened) data (the
        correlation, and the double-couple and fixed-mechanism
        solutions), its sample interval $\Delta t$ in the posterior's
        misfit and model covariance (ISOLA's integral norm), and the
        untapered residual autocovariance of ``"toeplitz"`` and
        ``"nonstationary"``. seis's default is the Gram matrix of each
        shift, with a covariance the whitened fit throughout, per-sample
        variances without $\Delta t$ and tapered autocovariances. The
        Gram matrices of the shifts cost little more than ISOLA's one
        with the ``"toeplitz"`` and ``"noise"`` covariances (by a
        recursion from shift to shift), but the ``"nonstationary"`` one
        has no such structure: $O(n^2)$ per shift and component, about
        10 times ISOLA's at 1024 samples and 67 shifts.

    Returns
    -------
    dict
        The space-time grid: ``shifts`` (s); per trial source and shift
        ``tensor`` (N·m, 6 elements in QuakeML's order),
        ``coefficients`` (ISOLA's $a_1 \dots a_6$, N·m),
        ``correlation``, ``variance_reduction``, ``condition_number``,
        ``constrained`` (the double-couple constraint was met) and
        ``probability`` (posterior, NaN unless ``"full"`` or
        ``"deviatoric"``); per trial source ``point_shift`` (its best
        shift). The best solution: ``best_point``, ``best_shift`` (the
        highest correlation), ``variance_reduction_cd`` (weighted by
        $C_D^{-1}$), ``model_covariance`` (6 × 6, N²·m², of the tensor),
        ``data`` and ``synthetic`` (station, 3, time; filtered
        displacement, m), ``station_variance_reduction`` (station, 3),
        ``data_variance`` (m², NaN with a residual covariance) and
        ``passes`` (searches run). ``samples``, ``bootstrap`` and
        ``jackknife`` are dicts of solutions: ``replicate`` (``station``
        for the jackknife), ``point``, ``shift``, ``tensor`` (n, 6),
        ``correlation`` and ``variance_reduction``.

    Raises
    ------
    ValueError
        For inputs of the wrong shape or with values that are not finite,
        bad parameters, a covariance that is not positive definite or
        inputs beyond `LIMITS`.

    Notes
    -----
    Parameters left ``None`` take the value of `DEFAULTS`. float64 arrays
    are read without a copy. Results do not depend on the number of
    threads (`seis.set_num_threads()`).

    Records and elementary seismograms are band-passed per station and
    integrated to displacement, then weighted by $w$. For trial source
    $x$ and shift $\tau$ (a whole number of samples) the elementary
    seismograms $G_\tau(t) = G(t - \tau)$ give ISOLA's coefficients
    $a = (G_\tau^T C_D^{-1} G_\tau)^{-1} G_\tau^T C_D^{-1} d$ in the basis
    of Kikuchi & Kanamori (1991; $a_6$ isotropic, 0 for
    ``"deviatoric"``), the tensor
    $M_{rr} = a_4 + a_5 + a_6$, $M_{tt} = -a_4 + a_6$,
    $M_{pp} = -a_5 + a_6$, $M_{rt} = a_2$, $M_{rp} = a_3$,
    $M_{tp} = -a_1$, the variance reduction
    $\mathrm{VR} = 1 - \lVert w(d - s)\rVert^2 / \lVert w d\rVert^2$ and
    the correlation $\sqrt{a^T G_\tau^T C_D^{-1} d / d^T C_D^{-1} d}$
    (ISOLA's psi; $\sqrt{\mathrm{VR}}$ without a covariance). The best
    solution has the highest correlation. The condition number is
    $\sqrt{e_\mathrm{max} / e_\mathrm{min}}$ of the eigenvalues of the
    Gram matrix (1 for a ``"fixed"`` mechanism: one unknown, its
    moment).

    The posterior over the grid (Vackář et al., 2017) weighs each cell by
    $\sqrt{\det C_M}\,\exp(-\mathrm{misfit}/2)$, with
    $C_M = \sigma^2 (G_\tau^T G_\tau)^{-1}$ (or
    $(G_\tau^T C_D^{-1} G_\tau)^{-1}$) and
    $\mathrm{misfit} = r^T C_D^{-1} r / \sigma^2$, with $\sigma^2$ and
    $C_D$ per-sample variances (ISOLA multiplies $G^T G$ and the misfit
    by $\Delta t$: ``legacy_isola``); samples are
    shared among the cells by their probability and drawn from each
    cell's Gaussian. The bootstrap (Zahradník et al., 2026) draws
    Dirichlet(1, ..., 1) station weights per replicate and repeats the
    search with them; each replicate has its own random stream, so the
    results do not depend on the threads. See
    [About ISOLA](../about/isola.qmd) for the differences from ISOLA.

    Examples
    --------
    ```python
    import numpy as np
    import seis.source.isola as isola

    rng = np.random.default_rng(0)
    g = rng.standard_normal((2, 3, 3, 6, 200)).cumsum(-1)  # 2 trial sources
    m = np.array([1.0, -0.5, -0.5, 0.2, 0.0, 0.3]) * 1e15
    data = np.einsum("scet,e->sct", g[1], m)  # the truth at source 1, shift 0
    out = isola.moment_tensors_arrays(
        data, g, sampling_rate=1.0, freqmin=0.0, freqmax=np.inf,
        mode="full", motion="displacement", time_shift_min=-2, time_shift_max=2,
        n_samples=0, n_bootstrap=0,
    )
    print(out["best_point"], out["shifts"][out["best_shift"]])
    print(out["tensor"][out["best_point"], out["best_shift"]] / 1e15)
    ```
    """
    params = DEFAULTS.collect(locals(), _ENGINE)
    if "mechanism" in params:
        params["mechanism"] = [float(v) for v in np.atleast_1d(params["mechanism"])]
    data = np.asarray(data, dtype=np.float64)
    ns = data.shape[0] if data.ndim == 3 else 0
    if data.ndim != 3:
        raise ValueError(f"data must be 3-D (station, 3, time), not {data.ndim}-D")
    if weights is None:
        weights = np.ones((ns, 3))
    rate = float(sampling_rate)
    kwargs: dict[str, Any] = {}
    if distance is not None:
        kwargs["distance"] = np.asarray(distance, dtype=np.float64)
    if noise is not None:
        kwargs["noise"] = np.asarray(noise, dtype=np.float64)
    if callable(elementary):
        if n_points is None:
            raise ValueError("n_points is needed when elementary is a callable")
        kwargs["n_points"] = int(n_points)
        if chunk_points is not None:
            kwargs["chunk_points"] = int(chunk_points)

        def chunk(start, stop, f=elementary):
            return np.asarray(f(start, stop), dtype=np.float64)

        source: Any = chunk
    else:
        source = np.asarray(elementary, dtype=np.float64)
    return _isola.moment_tensors(
        data,
        source,
        np.asarray(weights, dtype=np.float64),
        _per_station(freqmin, "freqmin", ns),
        _per_station(freqmax, "freqmax", ns),
        rate,
        _debug_input_addresses=_debug_input_addresses,
        **kwargs,
        **params,
    )


@cite(*_CITE)
def moment_tensors(
    catalog,
    stations,
    velocity_model,
    waveforms,
    *,
    freqmin: float,
    freqmax: float,
    store=None,
    station_settings: pd.DataFrame | None = None,
    trial_sources: pd.DataFrame | None = None,
    depths=None,
    horizontal_spacing: float | None = None,
    search_radius: float | None = None,
    window_length: float | None = None,
    noise_duration: float | None = None,
    source_time_function: str | None = None,
    source_duration: float | None = None,
    datum: float | None = None,
    receiver_depth: float | None = None,
    max_condition_number: float | None = None,
    min_variance_reduction: float | None = None,
    mode: str | None = None,
    mechanism=None,
    motion: str | None = None,
    time_shift_min: float | None = None,
    time_shift_max: float | None = None,
    time_shift_step: float | None = None,
    covariance: str | None = None,
    data_variance: float | None = None,
    correlation_time: float | None = None,
    moving_window: float | None = None,
    regularization: float | None = None,
    covariance_iterations: int | None = None,
    n_samples: int | None = None,
    n_bootstrap: int | None = None,
    n_best: int | None = None,
    jackknife: bool | None = None,
    seed: int | None = None,
    legacy_isola: bool | None = None,
):
    r"""
    Compute centroid moment tensors of a catalog with ISOLA (Sokos &
    Zahradník): a grid search over trial sources and time shifts fitting
    three-component records with the seismograms of a 1D model.

    For each event's reference origin (preferred, else last), the window
    of every station with three components (Z, N, E) starts at the
    origin time and lasts ``window_length``. The elementary seismograms
    of each trial source (a vertical line of ``depths`` below the
    epicentre by default, or a grid, or ``trial_sources``) come from a
    Green's-function store: ``store``, or one computed for the event
    from ``velocity_model`` with `seis.greens.hspec96.compute()` at the
    records' sampling rate. `moment_tensors_arrays()` then finds the best
    trial source and time shift; the result adds to the event a focal
    mechanism with the moment tensor, its centroid origin and its Mw.

    Parameters
    ----------
    catalog : Catalog or EventTables
        Located events: an ObsPy or pydantic ``Catalog`` or
        ``Event``, or event tables (`seis.core.tables.EventTables` or a
        mapping of table names to DataFrames).
    stations : Inventory or DataFrame
        Station coordinates (see `seis.core.stations.channel_table()`).
    velocity_model : pandas.DataFrame, path or None
        A 1D model with density and Q (as for `seis.greens.hspec96.compute()`;
        ISOLA's ``crustal.dat`` by `seis.source.isola.io.read_crustal()`);
        None with ``store``. The store computed from it holds every
        source-station distance or, where fewer, distances at most
        `DISTANCE_SPACING` of the shortest S wavelength of the band (less
        for trial sources shallower than `SHALLOW_DEPTH`) and
        `GEOMETRY_SPACING` of the distance from the shallowest trial
        source apart, interpolated; if hspec96 refuses that store as too
        large, `DISTANCE_SPACING` apart whatever the depth, with a
        `seis.warnings.CoarseStoreWarning`.
    waveforms : obspy.Stream, Patch, Spool or mapping
        The records, corrected for the instrument response to ground
        ``motion`` (m/s or m) and sampled at one rate, a few times
        ``freqmax``: a stream, or a `seis.Patch` or `seis.Spool` (anything
        `seis.spool()` reads), for all events, or a mapping of event ids
        to them. A gap (masked samples) ends a record.
    freqmin, freqmax : float
        The band (Hz) of every station, unless ``station_settings`` gives
        its own. Required: the band a 1D model can fit depends on the
        event's size and distances (ISOLA's guide chooses it per event),
        so no default would suit. Without ``store``, ``freqmax`` must lie
        in the store's flat band, a quarter of the sampling rate.
    store : seis.greens.Store, optional
        A layered store covering the trial sources and stations, used
        instead of one computed from ``velocity_model``.
    station_settings : DataFrame, optional
        The stations to use: columns network and station, and optionally
        ``use_z``, ``use_n``, ``use_e`` (bool, default True), ``weight``
        (default 1) and ``freqmin``, ``freqmax`` (Hz, NaN for the
        function's). Every station of the waveforms if None.
    trial_sources : DataFrame, optional
        Columns latitude, longitude (degrees) and depth (m below sea
        level), the same for every event; else the grid of ``depths``,
        ``horizontal_spacing`` and ``search_radius``.
    depths : array_like of float, optional
        Trial depths (m below sea level) under each node; the origin's
        depth and 1 to 5 km above and below it if None. Depths at or above
        the model's top are left out.
    horizontal_spacing : float, default 1000
        Spacing (m) of the square grid of nodes centred on the epicentre.
    search_radius : float, default 0
        Half-width (m) of that grid; 0 for the epicentre alone.
    window_length : float, optional
        Length of the records' window (s); ISOLA's 1024 samples if None.
    noise_duration : float, optional
        The noise record of ``covariance="noise"``: the ``noise_duration``
        (s, rounded to whole samples) before the window, stations without
        it left out; if None,
        as much as every station has up to
        `seis.source.isola._catalog.NOISE_WINDOWS` windows, and at
        least one.
    source_time_function : str, default "step"
        Of the elementary seismograms: ``"step"`` (a step of moment at
        the centroid time), ``"triangle"`` or ``"boxcar"`` of
        ``source_duration`` (s).
    source_duration : float, optional
        s, for a triangle or boxcar.
    datum, receiver_depth : float, optional
        The model top's elevation (m above sea level; each station's
        ground if None) and the receivers' depth below it (m; each
        sensor's own if None), as `seis.greens.basis_seismograms()`.
        One ``datum`` and ``receiver_depth=0`` (ISOLA's flat model)
        make a computed store cheaper.
    max_condition_number : float, default 10
        Above it a solution gets an `IllConditionedWarning`.
    min_variance_reduction : float, default 0.5
        Below it a solution gets a `PoorFitWarning`.
    mode, mechanism, motion, time_shift_min, time_shift_max, time_shift_step : optional
        As in `moment_tensors_arrays()`; the time shifts are after the origin
        time.
    covariance, data_variance, correlation_time, moving_window : optional
        As in `moment_tensors_arrays()`; ``"noise"`` takes the noise
        before the window (``noise_duration``).
    regularization, covariance_iterations : optional
        As `moment_tensors_arrays()`.
    n_samples, n_bootstrap, n_best, jackknife, seed, legacy_isola : optional
        As `moment_tensors_arrays()`.

    Returns
    -------
    Catalog or EventTables
        The catalog, of the kind of ``catalog``, with for each event a new
        preferred focal mechanism holding the moment tensor (N·m, with
        one-sigma errors from the posterior samples, the scalar moment,
        the fractions ``double_couple``, ``clvd`` and ``iso``, the
        variance reduction in percent), its nodal planes and principal
        axes, and the channels used (inversion type ``"zero trace"``
        where ``"double_couple"`` refused the constraint); a centroid
        origin (``origin_type`` ``"centroid"``, not preferred) at the best
        trial source and time shift (plus half the ``source_duration`` of
        a triangle or boxcar, which start at the shift), and an Mw
        magnitude (not preferred) of the scalar moment.

    Raises
    ------
    ValueError
        If a parameter is invalid, neither ``velocity_model`` nor
        ``store`` is given, a receiver lies above the model's top, a
        ``noise_duration`` is under two samples, or the store of an
        event cannot be computed from ``velocity_model`` (for example,
        regional distances at a high sampling rate exceed hspec96's
        work limit; the message names the event and its stations): give
        a ``store`` then.

    Warns
    -----
    EventSkippedWarning
        For events without a reference origin with a time and position,
        without usable stations or trial sources, whose inversion failed
        (with the reason), or whose ``"fixed"`` mechanism fits only with
        a negative moment (the reversed mechanism, rake + 180°).
    MissingStationWarning
        For stations without coordinates, which are not used.
    MissingElevationWarning
        For stations without an elevation, taken at sea level.
    MissingWaveformWarning
        For stations without three components at the event's sampling
        rate covering the window, or (``covariance="noise"``) without the
        noise before it, which are not used; and for the station whose
        shorter noise cuts the others' when ``noise_duration`` is None.
    CoarseStoreWarning
        For events whose store computed from ``velocity_model`` had to be
        coarser than the depth of their trial sources asks.
    IllConditionedWarning, PoorFitWarning
        For solutions above ``max_condition_number`` or below
        ``min_variance_reduction``; the solutions are kept.
    SearchEdgeWarning
        For solutions whose best trial source or time shift is at an end
        of the search: the shallowest or deepest trial depth, the edge of
        the grid (the farthest north, south, east or west of
        ``trial_sources``), or the first or last time shift. The
        solutions are kept.

    Notes
    -----
    Parameters left ``None`` take the value of `DEFAULTS`. ``catalog``
    is not changed. The trial sources and stations are found with
    `seis.core.geo.gps2dist_azimuth()`. The time of a station's first
    sample after the origin time is the start of its elementary
    seismograms, so records need not be sampled at the origin time.

    The moment tensor's errors and the uncertainty of Mw are the
    standard deviations of the posterior samples (``n_samples``), those
    of the centroid's depth and time the standard deviations of the
    posterior's probability over the trial sources and time shifts (none
    for the double-couple and fixed modes).
    A comment records the variance reduction, the condition number, the
    trial source and time shift and, with ``n_bootstrap``, the median
    Kagan angle of the bootstrap solutions from the best one.
    `moment_tensors_arrays()` gives every array of the search.

    Examples
    --------
    Records of a known source made with `seis.greens`, inverted with
    the same store:

    ```python
    import numpy as np
    import pandas as pd

    import seis.source.isola as isola
    from seis import core, greens, source

    model = pd.DataFrame({"top": [0.0, 3000.0], "vp": [5000.0, 6200.0],
                          "vs": [2900.0, 3600.0], "density": [2500.0, 2800.0],
                          "qp": [300.0, 600.0], "qs": [150.0, 300.0]})
    stations = pd.DataFrame({"network": "XX", "station": ["A", "B", "C"],
                             "latitude": [0.3, -0.2, 0.05],
                             "longitude": [0.1, 0.3, -0.4], "elevation": 0.0})
    events = core.EventTables(
        events=pd.DataFrame({"event_id": ["example"], "time": ["2024-01-01"],
                             "latitude": 0.0, "longitude": 0.0, "depth": 8000.0}))
    store = greens.hspec96.compute(model, source_depths=[7000.0, 8000.0, 9000.0],
                                   distances=np.arange(30e3, 50e3, 1e3),
                                   sampling_rate=2.0, duration=120.0,
                                   lead=10.0)  # start before the origin time
    truth = source.double_couple_tensor(30.0, 60.0, 90.0, 1e15)
    src = greens.source(0.0, 0.0, 8000.0, "2024-01-01", moment_tensor=truth)
    spool = greens.seismograms(store, src, stations, quantity="velocity")
    out = isola.moment_tensors(
        events, stations, None, spool, store=store, freqmin=0.02,
        freqmax=0.1, depths=[7000.0, 8000.0, 9000.0], window_length=100.0,
        mode="deviatoric", n_bootstrap=0,
    )
    (mt,) = out.focal_mechanisms["moment_tensor"].iloc[0]
    print(mt.scalar_moment, mt.double_couple, mt.variance_reduction)
    ```

    More in the [ISOLA guide](../user-guide/isola.qmd).
    """
    T.check_input(catalog)
    engine = DEFAULTS.collect(locals(), _ENGINE)
    _isola.check_params(**engine)
    opts = _catalog_options(
        freqmin=freqmin,
        freqmax=freqmax,
        depths=depths,
        horizontal_spacing=horizontal_spacing,
        search_radius=search_radius,
        window_length=window_length,
        noise_duration=noise_duration,
        source_time_function=source_time_function,
        source_duration=source_duration,
        max_condition_number=max_condition_number,
        min_variance_reduction=min_variance_reduction,
    )
    settings = C.check_station_settings(station_settings)
    trial = C.check_trial_sources(trial_sources)
    if store is None and velocity_model is None:
        raise ValueError("give a velocity_model or a store")
    model = None if store is not None else _model(velocity_model)
    lookup = StationLookup(stations)
    tables = T.to_tables(catalog, read_picks=False)
    refs = _located_origins(tables)
    noise = DEFAULTS.value("covariance", covariance) == "noise"
    motion_name = DEFAULTS.value("motion", motion)
    missing_waveforms: list[str] = []
    missing_stations: list[str] = []
    split_stations: list[str] = []
    missing_noise: list[str] = []
    short_noise: list[str] = []
    no_elevation: list[str] = []
    coarse: list[str] = []
    skipped: list[str] = []
    logs: list[str] = []
    mode = DEFAULTS.value("mode", engine.get("mode"))
    events = []
    shared = None if isinstance(waveforms, Mapping) else _lanes.lanes(waveforms)
    for origin in C.rows_of(refs):
        lanes = shared
        if lanes is None:
            lanes = _lanes.lanes(_spool(waveforms.get(origin.event_id, []), logs))
        rec = C.records(
            origin.event_id,
            lanes,
            lookup,
            settings,
            int(origin.time.value),
            window_length=opts["window_length"],
            window_samples=WINDOW_SAMPLES,
            freqmin=opts["freqmin"],
            freqmax=opts["freqmax"],
            noise=noise,
            noise_duration=opts["noise_duration"],
            datum=datum,
            receiver_depth=receiver_depth,
            motion=motion_name,
            missing_waveforms=missing_waveforms,
            missing_stations=missing_stations,
            split_stations=split_stations,
            missing_noise=missing_noise,
            short_noise=short_noise,
            no_elevation=no_elevation,
        )
        if rec is None:
            skipped.append(f"{origin.event_id} (no usable station)")
            continue
        points = C.trial_sources(
            origin,
            trial,
            opts["depths"],
            opts["horizontal_spacing"],
            opts["search_radius"],
        )
        points = points[points["depth"].to_numpy() + rec.stations["top"].min() > 0]
        if not len(points):
            skipped.append(f"{origin.event_id} (no trial source below the model's top)")
            continue
        points = points.reset_index(drop=True)
        if trial is not None:  # (of those that are searched)
            points = C.with_edges(points)
        try:
            out = _invert(
                rec, points, origin, model, store, opts, motion_name, engine, coarse
            )
        except GreensStoreError:
            raise
        except ValueError as e:
            skipped.append(f"{origin.event_id} ({e})")
            continue
        if not out["tensor"][out["best_point"], out["best_shift"]].any():
            # the fixed mechanism's moment is negative wherever it fits
            skipped.append(
                f"{origin.event_id} (the fixed mechanism fits only with a "
                "negative moment: try its rake + 180)"
            )
            continue
        # rows now: the records and grids of each event are not kept
        events.append(_event_rows(origin, rec, points, out, opts, mode))
    warn_skipped(list(dict.fromkeys(logs)))
    _warn.warn_events(
        MissingStationWarning,
        "without coordinates",
        missing_stations,
        noun="station(s)",
    )
    warn_sea_level(no_elevation)
    _warn.warn_events(
        StationPositionWarning,
        "with components at different positions, not used",
        split_stations,
        noun="station(s)",
    )
    _warn.warn_events(
        MissingWaveformWarning,
        "without three components at one sampling rate covering the window",
        missing_waveforms,
        noun="station(s)",
    )
    _warn.warn_events(
        MissingWaveformWarning,
        "without the noise before the window (noise_duration, else one window)",
        missing_noise,
        noun="station(s)",
    )
    _warn.warn_events(
        MissingWaveformWarning,
        "with the least noise of their event, to which every station's noise "
        "is cut (noise_duration sets it; stations without it are left out)",
        short_noise,
        noun="station(s)",
    )
    _warn.warn_events(
        CoarseStoreWarning,
        "whose store computed from the model hspec96 refused on the finer "
        f"distances and is spaced 1/{1 / DISTANCE_SPACING:g} of the S "
        "wavelength: trial sources "
        f"shallower than {SHALLOW_DEPTH / 1000:g} km are interpolated less "
        "accurately; give them a store=",
        coarse,
    )
    _warn.warn_events(EventSkippedWarning, "without a moment tensor", skipped)
    results = _rows(events, opts) if events else {}
    return T.output_results(catalog, tables, results)


def _catalog_options(**values) -> dict[str, Any]:
    """The checked Python-side options of `moment_tensors()`."""
    out = {k: DEFAULTS.value(k, v) if k in DEFAULTS else v for k, v in values.items()}
    for name in ("freqmin", "freqmax"):
        v = float(out[name])
        if math.isnan(v) or v < 0:
            raise ValueError(f"{name} must be non-negative, not {out[name]!r}")
        out[name] = v
    if out["freqmin"] >= out["freqmax"]:
        raise ValueError("freqmin must be below freqmax")
    spacing = float(out["horizontal_spacing"])
    extent = float(out["search_radius"])
    if not (math.isfinite(spacing) and spacing > 0):
        raise ValueError(f"horizontal_spacing must be positive, not {spacing!r}")
    if not (math.isfinite(extent) and extent >= 0):
        raise ValueError(f"search_radius must be non-negative, not {extent!r}")
    out["horizontal_spacing"], out["search_radius"] = spacing, extent
    if out["depths"] is not None:
        d = np.atleast_1d(np.asarray(out["depths"], dtype=np.float64))
        if d.ndim != 1 or not len(d) or not np.isfinite(d).all():
            raise ValueError("depths must be finite values")
        out["depths"] = d
    for name in ("window_length", "noise_duration", "source_duration"):
        v = out[name]
        if v is not None and not (math.isfinite(float(v)) and float(v) > 0):
            raise ValueError(f"{name} must be positive, not {v!r}")
    stf = out["source_time_function"]
    if stf not in ("step", "triangle", "boxcar"):
        raise ValueError(
            f"source_time_function must be 'step', 'triangle' or 'boxcar', not {stf!r}"
        )
    if (stf == "step") != (out["source_duration"] is None):
        raise ValueError("a triangle or boxcar needs a source_duration, a step none")
    for name in ("max_condition_number", "min_variance_reduction"):
        out[name] = float(out[name])
        if math.isnan(out[name]):
            raise ValueError(f"{name} must be a number")
    return out


def _model(velocity_model) -> pd.DataFrame:
    """The layers of a 1D model, as `seis.greens.hspec96` takes them."""
    from seis.core.velocity import _layer_table
    from seis.greens._store import MODEL_COLUMNS

    model = _layer_table(velocity_model, MODEL_COLUMNS, program="seis.source.isola")
    if not len(model) or not np.isfinite(model["top"]).all():
        raise ValueError("velocity_model: must have layers, each with a finite top")
    return model


#: The largest spacing of the distances of a store computed from a model,
#: as a fraction of the shortest S wavelength in the band, for trial
#: sources `SHALLOW_DEPTH` or more below the receivers; shallower ones,
#: whose Green's functions change faster with distance (their surface
#: waves are rich in content above ``freqmax`` that the band-pass's
#: roll-off keeps), take a fraction smaller in proportion to their depth,
#: down to a third of it. Near the epicentre the spacing is also at most
#: `GEOMETRY_SPACING` of the distance from the shallowest trial source:
#: there the Green's functions change with the takeoff angle over a
#: length set by the source depth, not the wavelength. `seis.greens`
#: interpolates linearly between the distances. Measured against exact
#: distances (relative L2 of the elementary seismograms band-passed to
#: 0.02-0.08 Hz, 1 to 60 km): within 1 % out to two source depths, and
#: beyond within 0.7 % for a source at 15 km, 1.1 % at 9 km, 2.0 % at
#: 6 km, 2.4 % at 4 km and 3.2 % at 2.5 km (1.3 % at 0.05-0.2 Hz).
DISTANCE_SPACING = 1 / 8

#: See `DISTANCE_SPACING` (m).
SHALLOW_DEPTH = 8000.0

#: See `DISTANCE_SPACING`.
GEOMETRY_SPACING = 0.1


#: The largest spacing of the source and receiver depths of a store computed
#: from a model, as a fraction of the S wavelength at ``freqmax`` in their
#: layer. The tensor of noise-free records of 8 and 30 stations at 22 to 100
#: km, elevations of 0 to 1.2 km and burial depths of 0, 1 and 28 m (0.02-0.1
#: Hz) is within 1 % of the truth.
DEPTH_SPACING = 1 / 24

#: How far (m) above an interface the last source depth of the layer over it
#: is: the Green's functions of a moment tensor jump there (the strains do),
#: those of a receiver do not.
JUMP = 1e-3

#: The least band over ``freqmax`` of a store that hspec96 refuses to compute
#: to a quarter of the sampling rate: the band-pass rolls off above
#: ``freqmax``.
BAND_FACTOR = 4.0

#: The least periods of that band before the first arrival, from the origin
#: time and from the start of the store's traces. Its onset is smooth over
#: about one, and what falls before either is lost. Measured on rings of 8
#: stations, 2.5 to 30 km from sources at 2, 8 and 15 km, against records of
#: the full band (0.02-0.1 and 0.06-0.3 Hz): the error of the tensor is at most
#: 0.6 % with 2 periods or more from the origin time, 1.7 % with 1.5, 9 % with
#: 0.8 and up to 82 % with fewer. With 0.6 in the store of a window of 30 s,
#: at 60 km, it is 0.33 %, and with 2 it is 0.06 %.
BAND_PERIODS = 2.0


def _nodes(lo: float, hi: float, step, most: int) -> list[float] | None:
    """Nodes from ``lo`` to ``hi``, each at most ``step(x)`` after the one
    at ``x``, or None for ``most`` of them or more."""
    nodes = [lo]
    while nodes[-1] < hi:
        if len(nodes) >= most - 1:
            return None
        nodes.append(nodes[-1] + step(nodes[-1]))
    nodes[-1] = hi
    return nodes


def _store_distances(dist, vs, freqmax: float, height: float, shallow=True):
    """The distances of a store computed from a model of S velocities
    ``vs`` for the source-station distances ``dist``: ``dist`` themselves,
    or, when those are fewer, distances at most `DISTANCE_SPACING` of the
    shortest S wavelength (less for a ``height`` under `SHALLOW_DEPTH`)
    and `GEOMETRY_SPACING` of ``sqrt(r^2 + height^2)`` apart, ``height``
    the shallowest source's depth below the receivers; without
    ``shallow``, at most `DISTANCE_SPACING` whatever the ``height``."""
    exact, vs = np.unique(dist), vs[vs > 0]  # (water has none)
    if len(exact) < 3 or not len(vs):
        return exact
    scale = min(max(height / SHALLOW_DEPTH, 1 / 3), 1.0) if shallow else 1.0
    wave = DISTANCE_SPACING * scale * vs.min() / freqmax

    def step(r):
        return min(wave, GEOMETRY_SPACING * math.hypot(r, height))

    nodes = _nodes(float(exact[0]), float(exact[-1]), step, len(exact))
    return exact if nodes is None else np.array(nodes)


def _store_depths(depths, others, near, top, vs, freqmax: float, jump: float):
    """The source depths of a store computed from a model (layers of S
    velocities ``vs`` below ``top``) for the sources at ``depths`` and
    receivers at the depths ``others``, the nearest ``near`` away: ``depths``
    themselves, or, when those are fewer, in each layer depths from its top
    to its bottom (``jump`` above it) at most `DEPTH_SPACING` of its S
    wavelength and `GEOMETRY_SPACING` of the distance to the nearest
    receiver apart. The receiver depths alike, without a ``jump``."""
    exact = np.unique(depths)
    if len(exact) < 3:
        return exact
    lo, hi = float(exact[0]), float(exact[-1])
    cuts = [lo, *top[(top > lo) & (top <= hi)].tolist()]
    if cuts[-1] < hi:
        cuts.append(hi)
    nodes = [hi] if hi in top else []
    for a, b in itertools.pairwise(cuts):
        wave = DEPTH_SPACING * vs[top <= a][-1] / freqmax

        def step(z, wave=wave):
            return min(wave, GEOMETRY_SPACING * math.hypot(near, abs(others - z).min()))

        end = b - jump if b in top else b
        layer = _nodes(a, max(a, end), step, len(exact) - len(nodes))
        if layer is None:
            return exact
        nodes += layer
    return np.unique(nodes)


def _computed_store(
    model: pd.DataFrame,
    dist,
    *,
    source_depths,
    receiver_depths,
    sampling_rate: float,
    duration: float,
    freqmax: float,
    where: str,
    names: list[str],
    coarse: list[str],
):
    """The store hspec96 computes from ``model`` for the source-station
    distances ``dist`` and ``source_depths`` (trial source, station) and
    the ``receiver_depths`` (station), on the grid of `_store_distances()`
    and `_store_depths()`. A request hspec96 refuses is tried again on the
    fewer distances `DISTANCE_SPACING` of the wavelength apart whatever the
    depth (the event, ``where``, is then added to ``coarse``), and then with
    the band of `BAND_FACTOR` and `BAND_PERIODS`, where that is narrower; a
    `GreensStoreError` naming ``where``, the stations ``names`` and each
    refusal if none is computed."""
    from seis.greens import hspec96
    from seis.greens._store import MOMENT_COMPONENTS

    vs = model["vs"].to_numpy()
    top = model["top"].to_numpy() - model["top"].iloc[0]
    layers = (float(dist.min()), top, vs, freqmax)
    sources = _store_depths(source_depths, receiver_depths, *layers, jump=JUMP)
    receivers = _store_depths(receiver_depths, source_depths, *layers, jump=0.0)
    height = float(abs(source_depths - receiver_depths).min())

    fine, wide = (
        _store_distances(dist, vs, freqmax, height, shallow=shallow)
        for shallow in (True, False)
    )
    # (no later than the first arrival, which no ray is ahead of)
    first = math.hypot(dist.min(), height) / model["vp"].max()
    bands = [sampling_rate / 4]
    if first * bands[0] > BAND_PERIODS:
        bands.append(max(BAND_FACTOR * freqmax, BAND_PERIODS / first))
    bands = bands[: 1 + (bands[-1] < bands[0])]
    refusals: list[tuple[str, ValueError]] = []
    for band in bands:
        # (by default hspec96 starts a twentieth of the duration before P)
        lead = None if band == bands[0] else max(BAND_PERIODS / band, duration / 20)
        for distances in (fine, wide) if len(wide) < len(fine) else (fine,):
            try:
                store = hspec96.compute(
                    model,
                    source_depths=sources,
                    distances=distances,
                    receiver_depths=receivers,
                    sampling_rate=sampling_rate,
                    duration=duration,
                    components=MOMENT_COMPONENTS,
                    max_frequency=band,
                    lead=lead,
                )
            except ValueError as e:
                asked = f"to {band:g} Hz at {len(distances)} distances"
                refusals.append((f"{asked}, {_refusal(e)}", e))
                continue
            if distances is not fine:
                coarse.append(where)
            return store
    reason = "; ".join(why for why, _ in refusals)
    raise GreensStoreError(
        f"{where}: the Green's functions of its trial sources at stations "
        f"{', '.join(names)} cannot be computed: {reason}; take a lower freqmax or "
        "leave out the farthest stations (station_settings), or compute a store "
        "covering them, in parts if need be (seis.greens.hspec96.compute, "
        "seis.greens.concat), and give it as store="
    ) from refusals[0][1]


def _refusal(error: ValueError) -> str:
    """Why hspec96 refuses a request, without its advice, which names
    parameters that `moment_tensors()` does not have."""
    return re.split(r": lower |: split |, split ", str(error))[0]


def _invert(
    rec, points, origin, model, store, opts, motion: str, engine, coarse: list[str]
) -> dict:
    """`moment_tensors_arrays()` for one event; the event is added to
    ``coarse`` if its computed store had to be coarser."""
    from seis import greens

    dist, az, baz = C.geometry(points, rec.stations)
    depth = points["depth"].to_numpy(dtype=np.float64)
    top = rec.stations["top"].to_numpy()
    rdepth = rec.stations["receiver_depth"].to_numpy()
    rate, ns = rec.sampling_rate, len(rec.stations)
    n = rec.data.shape[-1]
    computed = store is None
    if computed:
        if opts["freqmax"] > rate / 4 or np.any(rec.freqmax > rate / 4):
            raise ValueError(
                f"freqmax must be at most a quarter of the sampling rate ({rate} Hz), "
                "the flat band of the computed store"
            )
        names = [f"{a}.{b}" for a, b in rec.stations[["network", "station"]].values]
        store = _computed_store(
            model,
            dist,
            source_depths=depth[:, None] + top[None, :],
            receiver_depths=rdepth,
            sampling_rate=rate,
            duration=(n - 1) / rate + float(np.max(rec.start)),
            freqmax=float(rec.freqmax.max()),
            where=f"event {origin.event_id}",
            names=names,
            coarse=coarse,
        )
    narrowed = computed and store.index["max_frequency"].min() < rate / 4
    stf = opts["source_time_function"]
    per_point = ns * 3 * 6 * n * 8
    chunk = max(1, CHUNK_BYTES // per_point)

    def elementary(start, stop):
        k = stop - start
        with warnings.catch_warnings():
            if computed:
                # its nodes are spaced for the band, to which the elementary
                # seismograms are filtered
                warnings.simplefilter("ignore", CoarseStoreWarning)
            if narrowed:  # (what it lacks is filtered out)
                warnings.simplefilter("ignore", ShortSourceWarning)
            out = greens.basis_seismograms_arrays(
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
                start=np.tile(rec.start, k),
                npts=n,
            )
        return out["data"].reshape(k, ns, 3, 6, n)

    epicentral = C.geometry(
        pd.DataFrame({"latitude": [origin.latitude], "longitude": [origin.longitude]}),
        rec.stations,
    )[0][0]
    return moment_tensors_arrays(
        rec.data,
        elementary,
        sampling_rate=rate,
        freqmin=rec.freqmin,
        freqmax=rec.freqmax,
        weights=rec.weights,
        distance=epicentral,
        noise=rec.noise,
        n_points=len(points),
        chunk_points=chunk,
        **engine,
    )


def _event_rows(origin, rec, points, out, opts, mode) -> tuple:
    """The new origin, magnitude and focal mechanism rows of one event's
    solution, and its notes for an `IllConditionedWarning`, a
    `PoorFitWarning` and a `SearchEdgeWarning` (None if not)."""
    from seis import source

    p, s = out["best_point"], out["best_shift"]
    best = out["tensor"][p, s]
    row = source.decompose_moment_tensor(best[None]).iloc[0]
    vr = float(out["variance_reduction"][p, s])
    cn = float(out["condition_number"][p, s])
    ill = (
        f"{origin.event_id} (CN {cn:.1f})"
        if cn > opts["max_condition_number"]
        else None
    )
    poor = (
        f"{origin.event_id} (VR {vr:.2f})"
        if vr < opts["min_variance_reduction"]
        else None
    )
    stats = _posterior(out["samples"], out["probability"], points, out["shifts"])
    oid = T.new_ids(C.PROGRAM, "origin", 1)[0]
    mid = T.new_ids(C.PROGRAM, "magnitude", 1)[0]
    stf = opts["source_time_function"]
    # a triangle or boxcar starts at the time shift: its centroid is half
    # its duration later
    half = 0.0 if stf == "step" else 0.5 * opts["source_duration"]
    shift = float(out["shifts"][s])
    origin_row = {
        "event_id": origin.event_id,
        "resource_id": oid,
        "preferred": False,
        "time": origin.time + pd.Timedelta(seconds=shift + half),
        "latitude": float(points["latitude"][p]),
        "longitude": float(points["longitude"][p]),
        "depth": float(points["depth"][p]),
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
        "mag": float(row["moment_magnitude"]),
        "mag_uncertainty": stats["mw"],
        "mag_confidence_level": ONE_SIGMA if np.isfinite(stats["mw"]) else np.nan,
        "station_count": float(len(rec.stations)),
    }
    used = rec.weights > 0
    data_used = {
        "wave_type": "combined",
        "station_count": int(used.any(axis=1).sum()),
        "component_count": int(used.sum()),
        "shortest_period": _period(rec.freqmax.max()),
        "longest_period": _period(rec.freqmin.min()),
    }
    # a refused double-couple constraint leaves the deviatoric solution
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
        f"ISOLA variance reduction {vr:.4f}; condition number {cn:.2f}; "
        f"trial source {p + 1} of {len(points)}; time shift "
        f"{shift:g} s; stations {data_used['station_count']}"
    )
    kagan = _bootstrap_kagan(out["bootstrap"], row)
    if kagan is not None:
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
    ends = _search_ends(points, p, out["shifts"], s)
    bound = f"{origin.event_id} ({', '.join(ends)})" if ends else None
    return origin_row, magnitude_row, mechanism_row, ill, poor, bound


def _search_ends(points: pd.DataFrame, p: int, shifts, s: int) -> list[str]:
    """The ends of the search that trial source ``p`` and time shift ``s``
    are at; a search of one value has none."""
    depth = points["depth"].to_numpy()
    ends = []
    if len(shifts) > 1 and s in (0, len(shifts) - 1):
        ends.append(f"time shift {shifts[s]:g} s")
    if depth.min() < depth.max() and depth[p] in (depth.min(), depth.max()):
        ends.append(f"depth {depth[p]:g} m")
    if points["edge"][p]:
        ends.append("edge of the trial sources")
    return ends


def _rows(events: list[tuple], opts) -> dict[str, pd.DataFrame]:
    """The new origins, magnitudes and focal mechanisms of the events'
    `_event_rows()`."""
    origin_rows, magnitude_rows, mechanism_rows, ill, poor, bound = zip(
        *events, strict=True
    )
    _warn.warn_events(
        IllConditionedWarning,
        f"with a condition number above {opts['max_condition_number']:g}",
        [x for x in ill if x is not None],
    )
    _warn.warn_events(
        PoorFitWarning,
        f"with a variance reduction below {opts['min_variance_reduction']:g}",
        [x for x in poor if x is not None],
    )
    _warn.warn_events(
        SearchEdgeWarning,
        "with the best solution at an end of the search, which bounds it: widen "
        "the search (time_shift_min, time_shift_max, depths, search_radius "
        "or trial_sources)",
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
            preferred=False,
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
    return 1.0 / frequency if 0 < frequency < np.inf else None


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
    return {"errors": errors, "depth": depth, "time": time, "mw": mw}


def _spread(values: np.ndarray, weights: np.ndarray) -> float:
    """The standard deviation of ``values`` of probabilities ``weights``."""
    mean = (weights * values).sum()
    return float(np.sqrt((weights * (values - mean) ** 2).sum()))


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


__all__ = [
    "CHUNK_BYTES",
    "DEFAULTS",
    "DISTANCE_SPACING",
    "GEOMETRY_SPACING",
    "LIMITS",
    "MAX_CONDITION_NUMBER",
    "MIN_VARIANCE_REDUCTION",
    "SHALLOW_DEPTH",
    "WINDOW_SAMPLES",
    "moment_tensors",
    "moment_tensors_arrays",
]
