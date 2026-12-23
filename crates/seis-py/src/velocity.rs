//! Bindings of the velocity model from arrival times
//! (``seis._seis.velocity``, crate ``seis-velocity``).
//!
//! ``invert`` takes dicts of columns, all float64 or int64 and read without
//! a copy: the ``layers``, the ``stations``, the ``events`` with the
//! ``offsets`` of their picks, and the ``picks``, in SI units. The
//! parameters are keywords, checked without data by ``check_params``. The
//! trials and events run in parallel on seis's pool; results do not depend
//! on the number of threads.

use std::borrow::Cow;

use numpy::ndarray::Array3;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use seis_velocity::{Events, Layers, Output, Params, Picks, Stations};

use crate::common::settings::{apply, dump};
use crate::common::{Addresses, Table, columns, detach, functions, settings, slice, value_error};

settings! { Params { delay_uncertainty, low_velocity_layers, n_trials, seed } }

fn params(params: Option<&Bound<'_, PyDict>>, function: &str) -> PyResult<Params> {
    let mut p = Params::default();
    apply(&mut p, params, function)?;
    p.validate().map_err(value_error)?;
    Ok(p)
}

/// Check the keyword parameters without data: ``TypeError`` for an
/// unknown name, ``ValueError`` for a bad value.
#[pyfunction]
#[pyo3(signature = (**params))]
fn check_params(params: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
    self::params(params, "check_params").map(drop)
}

type Column<'a, T> = PyResult<Cow<'a, [T]>>;

fn f64<'a>(table: &'a Table<'_>, name: &'a str) -> Column<'a, f64> {
    slice(table.f64(name)?, name)
}

fn i64<'a>(table: &'a Table<'_>, name: &'a str) -> Column<'a, i64> {
    slice(table.i64(name)?, name)
}

/// The velocities, delays and hypocentres of [`seis_velocity::invert`], as
/// a dict of the columns of the layers, stations, events (their
/// ``covariance`` of time, east, north and depth in s and m) and picks, and
/// of numbers.
#[pyfunction]
#[pyo3(signature = (layers, stations, events, picks, *, _debug_input_addresses=false, **params))]
fn invert<'py>(
    py: Python<'py>,
    layers: &Bound<'py, PyDict>,
    stations: &Bound<'py, PyDict>,
    events: &Bound<'py, PyDict>,
    picks: &Bound<'py, PyDict>,
    _debug_input_addresses: bool,
    params: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = self::params(params, "invert")?;
    let layers = Table::new("layers", layers);
    let stations = Table::new("stations", stations);
    let events = Table::new("events", events);
    let picks = Table::new("picks", picks);
    let layer = [
        f64(&layers, "depth")?,
        f64(&layers, "vp")?,
        f64(&layers, "vs")?,
        f64(&layers, "vp_uncertainty")?,
        f64(&layers, "vs_uncertainty")?,
        f64(&layers, "top_uncertainty")?,
    ];
    let station = [
        f64(&stations, "latitude")?,
        f64(&stations, "longitude")?,
        f64(&stations, "elevation")?,
    ];
    let event = [
        f64(&events, "latitude")?,
        f64(&events, "longitude")?,
        f64(&events, "depth")?,
    ];
    let offsets = i64(&events, "offsets")?;
    let index = [i64(&picks, "station")?, i64(&picks, "phase")?];
    let pick = [f64(&picks, "time")?, f64(&picks, "uncertainty")?];
    let mut a = Addresses::new(_debug_input_addresses);
    for t in [&layers, &stations, &events, &picks] {
        t.record(&mut a);
    }
    let out = detach(py, || {
        let [
            depth,
            vp,
            vs,
            vp_uncertainty,
            vs_uncertainty,
            top_uncertainty,
        ] = &layer;
        let layers = Layers {
            depth,
            vp,
            vs,
            vp_uncertainty,
            vs_uncertainty,
            top_uncertainty,
        };
        let [latitude, longitude, elevation] = &station;
        let stations = Stations {
            latitude,
            longitude,
            elevation,
        };
        let [latitude, longitude, depth] = &event;
        let events = Events {
            latitude,
            longitude,
            depth,
            offsets: &offsets,
        };
        let picks = Picks {
            station: &index[0],
            phase: &index[1],
            time: &pick[0],
            uncertainty: &pick[1],
        };
        seis_velocity::invert(&layers, &stations, &events, &picks, &p)
    })?
    .map_err(value_error)?;
    let out = output(py, out)?;
    a.attach(&out)?;
    Ok(out)
}

fn output(py: Python<'_>, out: Output) -> PyResult<Bound<'_, PyDict>> {
    let cols = columns!(py, out;
        time, latitude, longitude, depth, predicted, uncertainty, takeoff,
        scalar extra_uncertainty, scalar converged,
    );
    for (names, values) in [
        (["vp", "vs"], out.velocity),
        (
            ["vp_uncertainty", "vs_uncertainty"],
            out.velocity_uncertainty,
        ),
        (["vp_spread", "vs_spread"], out.velocity_spread),
        (["vp_resolution", "vs_resolution"], out.resolution),
        (["p_delay", "s_delay"], out.delay),
        (
            ["p_delay_uncertainty", "s_delay_uncertainty"],
            out.delay_uncertainty,
        ),
    ] {
        for (name, values) in names.into_iter().zip(values) {
            cols.put(name, values)?;
        }
    }
    let shape = (out.covariance.len(), 4, 4);
    let values = out.covariance.into_flattened().into_flattened();
    cols.put_array(
        "covariance",
        Array3::from_shape_vec(shape, values).map_err(value_error)?,
    )?;
    Ok(cols.into_dict())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; check_params, invert);
    m.add("DEFAULTS", dump(m.py(), &Params::default())?)?;
    m.add("MIN_PICKS", seis_velocity::MIN_PICKS)?;
    // The largest inputs of a call (``seis.locate.VELOCITY_LIMITS``).
    let limits = PyDict::new(m.py());
    limits.set_item("max_layers", seis_velocity::MAX_LAYERS)?;
    limits.set_item("max_stations", seis_velocity::MAX_STATIONS)?;
    limits.set_item("max_picks", seis_velocity::MAX_PICKS)?;
    limits.set_item("max_trials", seis_velocity::MAX_TRIALS)?;
    m.add("LIMITS", limits)?;
    Ok(())
}
