//! The processing steps of `seis.Patch`, each one of dasrust's methods with
//! its arguments read from Python. A step holds nothing of Python, so that
//! one can run on many patches, on the engine's threads.

use dasrust::{
    Amount, Band, Detrend, Differentiate, Dims, Edges, Integrate, Norm, Normalize, PassFilter,
    Patch, Result, Taper, Trend, Window,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyEllipsis, PyString};

use super::engine;
use super::values::{Scalar, scalar_in};
use crate::common::value_error;

type Run = dyn Fn(&Patch) -> Result<Patch> + Send + Sync;

/// One step: what `Patch.run` makes of a patch.
#[pyclass(frozen, name = "Step", module = "seis._seis.patch")]
pub(super) struct PyStep(Box<Run>);

impl PyStep {
    fn new(run: impl Fn(&Patch) -> Result<Patch> + Send + Sync + 'static) -> PyStep {
        PyStep(Box::new(run))
    }

    pub(super) fn run(&self, patch: &Patch) -> Result<Patch> {
        (self.0)(patch)
    }
}

/// The two items of a tuple or a list of two.
fn pair<'py>(value: &Bound<'py, PyAny>) -> Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    value.extract().ok().or_else(|| {
        let [a, b]: [Bound<'py, PyAny>; 2] = value.extract().ok()?;
        (!value.is_instance_of::<PyString>()).then_some((a, b))
    })
}

/// A number, a number of units as `(2.0, "s")`, or a duration.
fn amount(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Amount> {
    let refuse = || {
        value_error(format!(
            "{name}: {value} is neither a number nor a number and its units, as (2.0, \"s\")"
        ))
    };
    let (number, units) = match pair(value) {
        Some((number, units)) => (
            number,
            Some(units.extract::<String>().map_err(|_| refuse())?),
        ),
        None => (value.clone(), None),
    };
    if let Some(units) = units.as_deref().filter(|units| !engine::reads(units)) {
        return Err(value_error(format!(
            "{name}: the units {units:?} are not known"
        )));
    }
    Ok(match (scalar_in(&number)?.ok_or_else(refuse)?, &units) {
        (Scalar::Float(x), _) if !x.is_finite() => {
            return Err(value_error(format!("{name}: {x} is not finite")));
        }
        (Scalar::Int(n), None) => n.into(),
        (Scalar::Float(x), None) => x.into(),
        (Scalar::Int(n), Some(units)) => (n, &units[..]).into(),
        (Scalar::Float(x), Some(units)) => (x, &units[..]).into(),
        (Scalar::Duration(ns), None) => (ns as f64 / 1e9, "s").into(),
        _ => return Err(refuse()),
    })
}

/// The two ends of `(low, high)`, None or `...` an open one; None where the
/// value is one amount.
fn ends(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Option<[Option<Amount>; 2]>> {
    let Some((low, high)) = pair(value) else {
        return Ok(None);
    };
    if high.is_instance_of::<PyString>() {
        return Ok(None);
    }
    let end = |value: &Bound<'_, PyAny>| {
        let open = value.is_none() || value.is_instance_of::<PyEllipsis>();
        (!open).then(|| amount(name, value)).transpose()
    };
    Ok(Some([end(&low)?, end(&high)?]))
}

/// The one dimension a step is asked to work along, and the value given.
fn only<'py>(
    step: &str,
    example: &str,
    dims: &Bound<'py, PyDict>,
) -> PyResult<(String, Bound<'py, PyAny>)> {
    match &dims.iter().collect::<Vec<_>>()[..] {
        [(dim, value)] => Ok((dim.extract()?, value.clone())),
        _ => Err(value_error(format!(
            "{step}: name one dimension, as {example}"
        ))),
    }
}

/// A count of one or more.
fn count(name: &str, value: i64) -> PyResult<usize> {
    let count = usize::try_from(value).ok().filter(|&n| n > 0);
    count.ok_or_else(|| value_error(format!("{name}: {value} is less than 1")))
}

/// What `name` names among `choices`.
fn choice<T: Copy>(what: &str, name: &str, choices: &[(&str, T)]) -> PyResult<T> {
    let found = choices.iter().find(|(known, _)| *known == name);
    found.map(|(_, value)| *value).ok_or_else(|| {
        let known: Vec<String> = choices.iter().map(|(k, _)| format!("{k:?}")).collect();
        value_error(format!(
            "{what}: {name:?} is not one of {}",
            known.join(", ")
        ))
    })
}

/// One dimension, several, or None for all of them.
fn along(dims: &Bound<'_, PyAny>) -> PyResult<Dims> {
    if dims.is_none() {
        return Ok(Dims::All);
    }
    let one = dims.extract().map(Dims::One);
    one.or_else(|_| dims.extract().map(Dims::Each))
        .map_err(|_| PyTypeError::new_err(format!("dim: {dims} is no name, names or None")))
}

#[pymethods]
impl PyStep {
    #[staticmethod]
    fn pass_filter(dims: &Bound<'_, PyDict>, corners: i64, zerophase: bool) -> PyResult<PyStep> {
        let example = "time=(1.0, 10.0)";
        let (dim, value) = only("pass_filter", example, dims)?;
        let band = match ends(&dim, &value)? {
            Some([Some(low), Some(high)]) => Band::from((low, high)),
            Some([Some(low), None]) => Band::above(low),
            Some([None, Some(high)]) => Band::below(high),
            _ => {
                return Err(value_error(format!(
                    "{dim}: {value} is not a band, as {example} or {dim}=(1.0, None)"
                )));
            }
        };
        let options = PassFilter::default()
            .corners(count("corners", corners)?)
            .zerophase(zerophase);
        Ok(PyStep::new(move |p| {
            p.pass_filter(&dim, band.clone(), &options)
        }))
    }

    #[staticmethod]
    fn notch_filter(dims: &Bound<'_, PyDict>, q: f64) -> PyResult<PyStep> {
        if !(q.is_finite() && q > 0.0) {
            return Err(value_error(format!("q: {q} is not above zero")));
        }
        let notches: Vec<(String, Amount)> = dims
            .iter()
            .map(|(dim, value)| {
                let dim: String = dim.extract()?;
                let at = amount(&dim, &value)?;
                Ok((dim, at))
            })
            .collect::<PyResult<_>>()?;
        Ok(PyStep::new(move |p| {
            let notches: Vec<_> = notches.iter().map(|(d, at)| (&d[..], at.clone())).collect();
            p.notch_filter(&notches, q)
        }))
    }

    #[staticmethod]
    fn detrend(dim: String, trend: &str) -> PyResult<PyStep> {
        let trends = [("linear", Trend::Linear), ("constant", Trend::Constant)];
        let options = Detrend::default().trend(choice("type", trend, &trends)?);
        Ok(PyStep::new(move |p| p.detrend(&dim, &options)))
    }

    #[staticmethod]
    fn demean(dim: String) -> PyStep {
        PyStep::new(move |p| p.demean(&dim))
    }

    #[staticmethod]
    fn standardize(dim: String) -> PyStep {
        PyStep::new(move |p| p.standardize(&dim))
    }

    #[staticmethod]
    fn normalize(
        dim: String,
        norm: &str,
        window: Option<&Bound<'_, PyAny>>,
        samples: bool,
    ) -> PyResult<PyStep> {
        let norms = [
            ("l1", Norm::L1),
            ("l2", Norm::L2),
            ("max", Norm::Max),
            ("bit", Norm::Bit),
        ];
        let mut options = Normalize::default()
            .norm(choice("norm", norm, &norms)?)
            .samples(samples);
        if let Some(window) = window {
            if samples && !window.extract::<f64>().is_ok_and(|n| n.fract() == 0.0) {
                return Err(value_error(format!(
                    "window: {window} is not a number of samples"
                )));
            }
            options = options.window(amount("window", window)?);
        }
        Ok(PyStep::new(move |p| p.normalize(&dim, &options)))
    }

    #[staticmethod]
    fn taper(dims: &Bound<'_, PyDict>, window: &str) -> PyResult<PyStep> {
        let example = "time=0.05";
        let (dim, value) = only("taper", example, dims)?;
        let edges = match ends(&dim, &value)? {
            None => Edges::both(amount(&dim, &value)?),
            Some([Some(start), Some(stop)]) => Edges::each(start, stop),
            Some([Some(start), None]) => Edges::start(start),
            Some([None, Some(stop)]) => Edges::stop(stop),
            Some([None, None]) => {
                return Err(value_error(format!("{dim}: taper at least one end")));
            }
        };
        let options = Taper::default().window(choice("window_type", window, &Window::NAMED)?);
        Ok(PyStep::new(move |p| p.taper(&dim, edges.clone(), &options)))
    }

    #[staticmethod]
    fn differentiate(dims: &Bound<'_, PyAny>, step: i64) -> PyResult<PyStep> {
        let dims = along(dims)?;
        let options = Differentiate::default().step(count("step", step)?);
        Ok(PyStep::new(move |p| {
            p.differentiate(dims.clone(), &options)
        }))
    }

    #[staticmethod]
    fn integrate(dims: &Bound<'_, PyAny>, definite: bool) -> PyResult<PyStep> {
        let dims = along(dims)?;
        let options = Integrate::default().definite(definite);
        Ok(PyStep::new(move |p| p.integrate(dims.clone(), &options)))
    }
}
