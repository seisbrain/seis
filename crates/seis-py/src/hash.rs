//! Bindings of the HASH rewrite (``seis._seis.hash``).
//!
//! Inputs are borrowed numpy arrays (any strides, but aligned and with
//! strides that are whole items); outputs are Rust vectors moved into numpy.
//! Parameters default to ``None``, which means the Rust default
//! (``HashParams::default()``, ``TableGrid::default()``; see ``DEFAULTS``).
//! Takeoff angles are degrees from the downward vertical (QuakeML) on the
//! Python side; HASH's angle from the upward vertical stays inside Rust.
//! Lengths are metres (and velocities m/s) on the Python side and HASH's
//! km inside Rust: [`crate::common::units`] converts each one here.
//! Invalid input raises ``ValueError``.

use std::sync::Arc;

use numpy::ndarray::{Array1, Array2, ArrayView1};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use seis_hash::files::{self, PhaseFile, Stations};
use seis_hash::{
    Events, FocalMechanisms, HashError, HashParams, Lookup, MAX_EVENTS, Observations, RaySource,
    TableGrid, TakeoffTable,
};

use crate::common::settings::{Settings, apply, dump};
use crate::common::units::{Metres, km, km_array, km_bounded, m, to_m};
use crate::common::{
    Addresses, Columns, MAX_ROWS, columns, count, detach, detach_serial, functions, rows_checked,
    settings, value_error, view,
};

/// A per-event column (m) in km, its length checked first.
fn per_event(v: Option<ArrayView1<'_, f64>>, name: &str) -> PyResult<Option<Array1<f64>>> {
    v.map(|v| km_bounded(&format!("the length of {name}"), v, MAX_EVENTS))
        .transpose()
}

/// HASH's takeoff angle (from the upward vertical) as QuakeML's (from the
/// downward vertical), and back: the conversion is its own inverse.
fn flip(angle: f64) -> f64 {
    180.0 - angle
}

/// Takeoff angle table of a 1D P velocity model (HASH MK_TABLE).
///
/// ``depth`` (m below sea level, non-decreasing; the first is the surface
/// where the rays arrive; equal depths mark interfaces) and ``velocity``
/// (m/s) are points of a profile whose velocity varies exponentially
/// between them. The table covers source depths ``min_depth`` to
/// ``max_depth`` (m below sea level; ``min_depth`` must not be above the
/// model's first depth) in ``depth_spacing`` steps and epicentral distances
/// ``min_distance`` to ``max_distance`` (m) in ``distance_spacing`` steps;
/// ``n_rays`` rays are traced. ``None`` uses the defaults of ``DEFAULTS``.
#[pyclass(frozen, name = "TakeoffTable", module = "seis._seis.hash")]
struct PyTakeoffTable {
    table: Arc<TakeoffTable>,
    /// The table's source depths and distances in m, lent to numpy.
    depths: Vec<f64>,
    distances: Vec<f64>,
    /// The arguments of the constructor (m, m/s), for pickling.
    args: TableArgs,
}

/// The arguments a [`PyTakeoffTable`] was made from, as given (m, m/s;
/// ``None`` for a default): pickling makes the table again from them.
struct TableArgs {
    depth: Vec<f64>,
    velocity: Vec<f64>,
    grid: [(&'static str, Option<f64>); 6],
    n_rays: Option<i64>,
}

/// What `__reduce__` returns: the maker and its arguments (depth, velocity).
type Reduced<'py> = (Bound<'py, PyAny>, (Bound<'py, PyAny>, Bound<'py, PyAny>));

/// Lend ``array`` (owned by ``owner``'s table) to numpy, read-only.
fn lend<'py>(array: &[f64], owner: &Bound<'py, PyTakeoffTable>) -> Bound<'py, PyArray1<f64>> {
    let array = numpy::ndarray::aview1(array);
    // SAFETY: the table lives in an Arc held by ``owner``, which becomes
    // the array's base, and is never modified or reallocated.
    let out = unsafe { PyArray1::borrow_from_array(&array, owner.clone().into_any()) };
    out.readwrite().make_nonwriteable();
    out
}

#[pymethods]
impl PyTakeoffTable {
    #[new]
    #[pyo3(signature = (
        depth, velocity, *, min_depth=None, max_depth=None, depth_spacing=None,
        min_distance=None, max_distance=None, distance_spacing=None, n_rays=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        depth: PyReadonlyArray1<'_, f64>,
        velocity: PyReadonlyArray1<'_, f64>,
        min_depth: Option<f64>,
        max_depth: Option<f64>,
        depth_spacing: Option<f64>,
        min_distance: Option<f64>,
        max_distance: Option<f64>,
        distance_spacing: Option<f64>,
        n_rays: Option<i64>,
    ) -> PyResult<Self> {
        let mut args = TableArgs {
            depth: Vec::new(),
            velocity: Vec::new(),
            grid: [
                ("min_depth", min_depth),
                ("max_depth", max_depth),
                ("depth_spacing", depth_spacing),
                ("min_distance", min_distance),
                ("max_distance", max_distance),
                ("distance_spacing", distance_spacing),
            ],
            n_rays,
        };
        let d = TableGrid::default();
        let grid = TableGrid {
            depth_min: min_depth.map_or(d.depth_min, km),
            depth_max: max_depth.map_or(d.depth_max, km),
            depth_step: depth_spacing.map_or(d.depth_step, km),
            distance_min: min_distance.map_or(d.distance_min, km),
            distance_max: max_distance.map_or(d.distance_max, km),
            distance_step: distance_spacing.map_or(d.distance_step, km),
            n_rays: n_rays.map_or(Ok(d.n_rays), |n| count("n_rays", n))?,
        };
        // checked before the km copies: broadcast inputs claim any length
        // without memory of their own
        let (depth, velocity) = (view(&depth, "depth")?, view(&velocity, "velocity")?);
        rows_checked(&[("depth", &depth), ("velocity", &velocity)], MAX_ROWS)?;
        (args.depth, args.velocity) = (depth.to_vec(), velocity.to_vec());
        let (depth, velocity) = (km_array(depth), km_array(velocity));
        let table = detach(py, || {
            TakeoffTable::new(depth.view(), velocity.view(), &grid)
        })?
        .map_err(value_error)?;
        let in_m = |v: &[f64]| v.iter().copied().map(m).collect();
        Ok(Self {
            depths: in_m(table.depths()),
            distances: in_m(table.distances()),
            table: Arc::new(table),
            args,
        })
    }

    /// Pickling: the table is made again from its constructor's arguments
    /// (``functools.partial(TakeoffTable, **grid)(depth, velocity)``), which
    /// give the same table.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let py = slf.py();
        let a = &slf.get().args;
        let kwargs = PyDict::new(py);
        for (name, value) in a.grid {
            kwargs.set_item(name, value)?;
        }
        kwargs.set_item("n_rays", a.n_rays)?;
        let make = py
            .import("functools")?
            .getattr("partial")?
            .call((slf.get_type(),), Some(&kwargs))?;
        let depth = a.depth.clone().into_pyarray(py).into_any();
        let velocity = a.velocity.clone().into_pyarray(py).into_any();
        Ok((make, (depth, velocity)))
    }

    /// Source depths (m below sea level) of the table columns. Read-only
    /// and not copied.
    #[getter]
    fn depths<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        lend(&slf.get().depths, slf)
    }

    /// Epicentral distances (m) of the table rows. Read-only and not
    /// copied.
    #[getter]
    fn distances<'py>(slf: &Bound<'py, Self>) -> Bound<'py, PyArray1<f64>> {
        lend(&slf.get().distances, slf)
    }

    /// Takeoff angles (degrees from the downward vertical), shape
    /// ``(n_distances, n_depths)``; NaN where no ray arrives. A new array
    /// on each access (the table holds HASH's angles from the upward
    /// vertical).
    #[getter]
    fn angles<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let angles: Array2<f64> = self.table.angles().mapv(flip);
        angles.into_pyarray(py)
    }

    /// Takeoff angles (degrees from the downward vertical) at epicentral
    /// ``distance`` (m) for sources at ``depth`` (m below sea level), as
    /// HASH's GET_TTS: returns the angles (NaN where there is none) and how
    /// each was obtained (0 none, 1 interpolated, 2 extrapolated). When
    /// both inputs are broadcast (``np.broadcast_to``), at most
    /// ``common.MAX_ROWS`` lookups; otherwise any number.
    #[allow(clippy::type_complexity)]
    fn takeoff<'py>(
        &self,
        py: Python<'py>,
        distance: PyReadonlyArray1<'py, f64>,
        depth: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>)> {
        let (x, z) = (view(&distance, "distance")?, view(&depth, "depth")?);
        let n = rows_checked(&[("distance", &x), ("depth", &z)], MAX_ROWS)?;
        let table = &self.table;
        let (angle, kind): (Vec<f64>, Vec<i64>) = detach(py, || {
            (0..n)
                .into_par_iter()
                .map(|i| match table.takeoff(km(x[i]), km(z[i])) {
                    None => (f64::NAN, 0),
                    Some((a, Lookup::Interpolated)) => (flip(a), 1),
                    Some((a, Lookup::Extrapolated)) => (flip(a), 2),
                })
                .unzip()
        })?;
        Ok((angle.into_pyarray(py), kind.into_pyarray(py)))
    }
}

/// The result columns, moved into numpy without a copy.
fn columns(py: Python<'_>, r: FocalMechanisms) -> PyResult<Bound<'_, PyDict>> {
    let out = columns!(py, r;
        "status" => failure, quality, n_polarities, n_sp_ratios, azimuthal_gap, takeoff_gap,
        n_acceptable, n_depth_above_table, n_depth_below_table, invalid_observation,
        solution_event, strike, dip, rake, fault_plane_uncertainty, aux_plane_uncertainty,
        probability, misfit_fraction, sp_misfit, station_distribution_ratio,
        solution_quality, acceptable_event, acceptable_strike, acceptable_dip,
        acceptable_rake, used_event, used_observation, used_azimuth, used_takeoff,
    );
    Ok(out.into_dict())
}

// The keyword parameters (``**params``), by their Python names.
settings! { HashParams {
    min_observations, max_azimuthal_gap, max_takeoff_gap, grid_spacing, n_trials,
    max_mechanisms, max_output, bad_fraction,
    "max_station_distance" => max_distance as Metres, cutoff_angle,
    min_multiple_probability, use_sp_ratios, sp_noise, seed, legacy_hash_v12,
} }

/// ``HashParams`` from the keyword parameters of `function` (``None``: the
/// default).
fn params(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<HashParams> {
    let mut p = HashParams::default();
    apply(&mut p, params, function)?;
    Ok(p)
}

/// Check the keyword parameters of :func:`focal_mechanisms` without any
/// data: ``TypeError`` for an unknown name, ``ValueError`` for a bad value
/// (the checks the call makes before reading the observations).
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    self::params(params, "check_params")?
        .validate()
        .map_err(value_error)?;
    // The search kernel (SEIS_HASH_KERNEL) is chosen with the grid.
    seis_hash::fit_kernel().map(drop).map_err(value_error)
}

/// Focal mechanisms of many events (HASH's drivers 1 to 3).
///
/// Observations of event ``i`` are ``offsets[i]:offsets[i + 1]``. Rays come
/// either from ``takeoff`` (degrees from the downward vertical) with
/// ``azimuth_sigma`` and ``takeoff_sigma``, or from ``tables`` (a sequence
/// of ``TakeoffTable``) with each event's ``depth`` (m below sea level)
/// and ``depth_sigma`` (m); ``distance`` is epicentral (m). The keyword
/// parameters (``**params``, see ``DEFAULTS``) left ``None`` take their
/// defaults. Returns a dict of column arrays (see ``FocalMechanisms`` in
/// the Rust crate): per event, per solution (``solution_event``), per
/// acceptable mechanism (``acceptable_event``) and per used observation
/// (``used_event``). With ``_debug_input_addresses`` it also holds
/// ``_input_addresses``, the data address of each input array as Rust
/// read it, for tests that check inputs are not copied.
#[pyfunction]
#[pyo3(signature = (
    azimuth, distance, polarity, impulsive, offsets, *, log_sp_ratio=None, random_stream=None,
    takeoff=None, azimuth_sigma=None, takeoff_sigma=None,
    tables=None, depth=None, depth_sigma=None, _debug_input_addresses=false, **params
))]
#[allow(clippy::too_many_arguments)]
fn focal_mechanisms<'py>(
    py: Python<'py>,
    azimuth: PyReadonlyArray1<'py, f64>,
    distance: PyReadonlyArray1<'py, f64>,
    polarity: PyReadonlyArray1<'py, i64>,
    impulsive: PyReadonlyArray1<'py, bool>,
    offsets: PyReadonlyArray1<'py, i64>,
    log_sp_ratio: Option<PyReadonlyArray1<'py, f64>>,
    random_stream: Option<PyReadonlyArray1<'py, i64>>,
    takeoff: Option<PyReadonlyArray1<'py, f64>>,
    azimuth_sigma: Option<PyReadonlyArray1<'py, f64>>,
    takeoff_sigma: Option<PyReadonlyArray1<'py, f64>>,
    tables: Option<Vec<Bound<'py, PyTakeoffTable>>>,
    depth: Option<PyReadonlyArray1<'py, f64>>,
    depth_sigma: Option<PyReadonlyArray1<'py, f64>>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let params = self::params(params, "focal_mechanisms")?;
    let mut a = Addresses::new(_debug_input_addresses);
    // checked before the km copy: broadcast inputs claim any length
    // without memory of their own
    let azimuth = a.view(&azimuth, "azimuth")?;
    let distance = a.view(&distance, "distance")?;
    rows_checked(&[("azimuth", &azimuth), ("distance", &distance)], MAX_ROWS)?;
    let distance = km_array(distance);
    let obs = Observations {
        azimuth,
        distance: distance.view(),
        polarity: a.view(&polarity, "polarity")?,
        impulsive: a.view(&impulsive, "impulsive")?,
        log_sp_ratio: a.view_opt(&log_sp_ratio, "log_sp_ratio")?,
    };
    let events = Events {
        offsets: a.view(&offsets, "offsets")?,
        stream: a.view_opt(&random_stream, "random_stream")?,
    };
    let given = (
        a.view_opt(&takeoff, "takeoff")?,
        a.view_opt(&azimuth_sigma, "azimuth_sigma")?,
        a.view_opt(&takeoff_sigma, "takeoff_sigma")?,
    );
    let at_depth = (
        per_event(a.view_opt(&depth, "depth")?, "depth")?,
        per_event(a.view_opt(&depth_sigma, "depth_sigma")?, "depth_sigma")?,
    );
    let result = match (given, &tables, at_depth) {
        ((Some(takeoff), Some(azimuth_sigma), Some(takeoff_sigma)), None, (None, None)) => {
            let rays = RaySource::Given {
                takeoff,
                azimuth_sigma,
                takeoff_sigma,
            };
            detach(py, || {
                seis_hash::focal_mechanisms(&obs, &events, &rays, &params)
            })?
        }
        ((None, None, None), Some(tables), (Some(depth), Some(depth_sigma))) => {
            let owned: Vec<Arc<TakeoffTable>> =
                tables.iter().map(|t| Arc::clone(&t.get().table)).collect();
            detach(py, || {
                let refs: Vec<&TakeoffTable> = owned.iter().map(|t| t.as_ref()).collect();
                let rays = RaySource::Tables {
                    tables: &refs,
                    depth: depth.view(),
                    depth_sigma: depth_sigma.view(),
                };
                seis_hash::focal_mechanisms(&obs, &events, &rays, &params)
            })?
        }
        _ => {
            return Err(value_error(
                "give either takeoff, azimuth_sigma and takeoff_sigma, or tables, depth and \
                 depth_sigma",
            ));
        }
    };
    let out = columns(py, result.map_err(value_error)?)?;
    a.attach(&out)?;
    Ok(out)
}

// ---------------------------------------------------------------- files
//
// Readers of HASH's own input files (``seis_hash::files``): text in, a
// dict of columns out (text columns as pyarrow strings, times as int64
// nanoseconds since 1970). ``ValueError`` names the line of bad input.

/// A phase file as a dict of ``events`` and ``cards`` columns, parsed by
/// `parse` without the GIL (and its text columns built there); the cards
/// have the ray columns of FPFIT files, or the network and channel of
/// SCEDC ones. Depths, uncertainties and distances in m.
fn phase_dict<'py>(
    py: Python<'py>,
    parse: fn(&str) -> Result<PhaseFile, HashError>,
    text: &str,
    fpfit: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (p, [event_id, station], codes) = detach_serial(py, |u| {
        let mut p = parse(text)?;
        let (e, c) = (&mut p.events, &mut p.cards);
        let t = u.take([&mut e.event_id, &mut c.station]);
        // (FPFIT cards have no network or channel: their empty values go)
        let mut codes = [&mut c.network, &mut c.channel];
        let codes = if fpfit {
            codes.iter_mut().for_each(|v| drop(std::mem::take(*v)));
            None
        } else {
            Some(u.take(codes))
        };
        Ok::<_, HashError>((p, t, codes))
    })
    .map_err(value_error)?;
    let (mut e, mut c) = (p.events, p.cards);
    to_m(&mut e.depth);
    to_m(&mut e.horizontal_uncertainty);
    to_m(&mut e.vertical_uncertainty);
    to_m(&mut c.distance);
    let events = columns!(py, e;
        text "event_id" = event_id, time, latitude, longitude, depth, magnitude,
        horizontal_uncertainty, vertical_uncertainty,
    );
    let cards = columns!(py, c; event, text "station" = station, onset, polarity);
    match codes {
        None => columns!(into cards, c;
            weight, distance, takeoff, azimuth, takeoff_uncertainty, azimuth_uncertainty,
        ),
        Some([network, channel]) => {
            columns!(into cards, c; text "network" = network, text "channel" = channel)
        }
    }
    let out = Columns::new(py);
    out.put_value("events", events.into_dict())?
        .put_value("cards", cards.into_dict())?;
    Ok(out.into_dict())
}

/// hash_driver1's FPFIT-like phase file (``north1.phase``).
#[pyfunction]
fn parse_fpfit_phase<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    phase_dict(py, files::parse_fpfit_phase, text, true)
}

/// hash_driver2's SCEDC phase file (``north2.phase``).
#[pyfunction]
fn parse_scedc_phase<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    phase_dict(py, files::parse_scedc_phase, text, false)
}

/// hash_driver3's amplitude file (``north3.amp``).
#[pyfunction]
fn parse_amplitudes<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let (a, [event_id, station, channel, network]) = detach_serial(py, |u| {
        let mut a = files::parse_amplitudes(text)?;
        let t = u.take([
            &mut a.event_id,
            &mut a.station,
            &mut a.channel,
            &mut a.network,
        ]);
        Ok::<_, HashError>((a, t))
    })
    .map_err(value_error)?;
    let out = columns!(py, a;
        text "event_id" = event_id, text "station" = station, text "channel" = channel,
        text "network" = network, p_noise, s_noise, p_amplitude, s_amplitude,
    );
    Ok(out.into_dict())
}

/// GET_COR's S/P ratio correction file (``north3.statcor``).
#[pyfunction]
fn parse_corrections<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let (c, [station, channel, network]) = detach_serial(py, |u| {
        let mut c = files::parse_corrections(text)?;
        let t = u.take([&mut c.station, &mut c.channel, &mut c.network]);
        Ok::<_, HashError>((c, t))
    })
    .map_err(value_error)?;
    let out = columns!(py, c;
        text "station" = station, text "channel" = channel, text "network" = network, correction,
    );
    Ok(out.into_dict())
}

/// CHECK_POL's polarity reversal file (``scsn.reverse``).
#[pyfunction]
fn parse_reversals<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let (r, [station]) = detach_serial(py, |u| {
        let mut r = files::parse_reversals(text)?;
        let t = u.take([&mut r.station]);
        Ok::<_, HashError>((r, t))
    })
    .map_err(value_error)?;
    Ok(columns!(py, r; text "station" = station, start, end).into_dict())
}

/// A station list as columns, parsed by `parse` without the GIL (and its
/// text columns built there).
fn stations_dict<'py>(
    py: Python<'py>,
    parse: fn(&str) -> Result<Stations, HashError>,
    text: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let (s, [network, station, channel]) = detach_serial(py, |u| {
        let mut s = parse(text)?;
        let t = u.take([&mut s.network, &mut s.station, &mut s.channel]);
        Ok::<_, HashError>((s, t))
    })
    .map_err(value_error)?;
    let out = columns!(py, s;
        text "network" = network, text "station" = station, text "channel" = channel, latitude,
        longitude, elevation,
    );
    Ok(out.into_dict())
}

/// GETSTAT_TRI's station list (``scsn.stations``).
#[pyfunction]
fn parse_stations<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    stations_dict(py, files::parse_stations, text)
}

/// GETSTAT_SCSN's station list (``scsn.stations_5char``).
#[pyfunction]
fn parse_stations_5char<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    stations_dict(py, files::parse_stations_5char, text)
}

/// MK_TABLE's velocity file (``vz.socal``): ``depth`` (m), ``vp`` (m/s).
#[pyfunction]
fn parse_velocity<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyDict>> {
    let mut v = py
        .detach(|| files::parse_velocity(text))
        .map_err(value_error)?;
    to_m(&mut v.depth);
    to_m(&mut v.vp);
    Ok(columns!(py, v; depth, vp).into_dict())
}

/// Name of the fit kernel build in use, ``"avx2"`` or ``"baseline"``
/// (``seis_hash::fit_kernel``). Raises ``ValueError`` if
/// ``SEIS_HASH_KERNEL`` is invalid.
#[pyfunction]
fn kernel() -> PyResult<&'static str> {
    seis_hash::fit_kernel().map_err(value_error)
}

/// The Rust defaults of the parameters, by their Python names, with the
/// catalog API's and the takeoff tables' defaults.
fn defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let g = TableGrid::default();
    let d = dump(py, &HashParams::default())?;
    debug_assert_eq!(d.len(), HashParams::NAMES.len());
    // Ray uncertainties (degrees) of the catalog API without velocity
    // models, which fills the per-observation arrays from them, and its
    // source depth uncertainty (m) with velocity models, which fills
    // depth_sigma.
    d.set_item("azimuth_uncertainty", 5.0)?;
    d.set_item("takeoff_uncertainty", 10.0)?;
    d.set_item("depth_uncertainty", m(seis_hash::DEFAULT_DEPTH_SIGMA))?;
    d.set_item("table_min_depth", m(g.depth_min))?;
    d.set_item("table_max_depth", m(g.depth_max))?;
    d.set_item("table_depth_spacing", m(g.depth_step))?;
    d.set_item("table_min_distance", m(g.distance_min))?;
    d.set_item("table_max_distance", m(g.distance_max))?;
    d.set_item("table_distance_spacing", m(g.distance_step))?;
    d.set_item("table_n_rays", g.n_rays)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTakeoffTable>()?;
    functions!(m; focal_mechanisms, check_params, kernel);
    functions!(m;
        parse_fpfit_phase, parse_scedc_phase, parse_amplitudes, parse_corrections,
        parse_reversals, parse_stations, parse_stations_5char, parse_velocity,
    );
    m.add("DEFAULTS", defaults(m.py())?)?;
    // The largest inputs of a call (``seis.source.hash.LIMITS``).
    let limits = PyDict::new(m.py());
    limits.set_item("max_events", seis_hash::MAX_EVENTS)?;
    limits.set_item("max_output_rows", seis_hash::MAX_OUTPUT_ROWS)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
