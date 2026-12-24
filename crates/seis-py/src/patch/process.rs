//! The processing steps of `seis.Patch`, each one of dasrust's methods with
//! its arguments read from Python. A step holds nothing of Python, so that
//! one can run on many patches, on the engine's threads.

use std::sync::Arc;

use dasrust::{
    Amount, Antialias, Band, Coordinate, Correlate, Decimate, Detrend, Dft, Differentiate, Dims,
    Direction, Edges, Error, Integrate, Kind, LabelKind, Labels, Norm, Normalize, PassFilter,
    Patch, PhaseShift, Resample, Result, Sources, Stalta, Stft, Taper, Trend, Whiten, Window,
    labels, range,
};
use numpy::PyReadonlyArray1;
use numpy::datetime::{Datetime, Timedelta, units::Nanoseconds};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyEllipsis, PyString};

use super::values::{Scalar, scalar_in};
use super::{channels, engine};
use crate::common::value_error;

type Run = dyn Fn(&Patch) -> Result<Patch> + Send + Sync;

/// One step: what `Patch.run` makes of a patch.
#[pyclass(frozen, name = "Step", module = "seis._seis.patch")]
#[derive(Clone)]
pub(super) struct PyStep(Arc<Run>);

impl PyStep {
    fn new(run: impl Fn(&Patch) -> Result<Patch> + Send + Sync + 'static) -> PyStep {
        PyStep(Arc::new(run))
    }

    pub(super) fn run(&self, patch: &Patch) -> Result<Patch> {
        engine::restated((self.0)(patch)?, patch)
    }
}

/// The filter of dasrust. A band along dates that ends at the Nyquist
/// frequency, of which scipy speaks in its own terms, is refused with that.
fn filtered(patch: &Patch, dim: &str, band: &Band, options: &PassFilter) -> Result<Patch> {
    let made = patch.pass_filter(dim, band.clone(), options);
    made.map_err(|error| {
        let ends = error.to_string().contains("0 < Wn < 1");
        let along = patch.coordinate(dim).ok();
        let dates = along.filter(|c| ends && c.kind() == LabelKind::Time);
        let Some(grid) = dates.and_then(|c| engine::exact_grid(c.coord())) else {
            return error;
        };
        let of = channels(patch).map_or(String::new(), |id| format!(" of {id}"));
        engine::carrying(value_error(format!(
            "the band reaches the Nyquist frequency{of}, {} Hz: use a lower corner, or a \
             high-pass, as {dim}=(1.0, None)",
            engine::rate(&grid) / 2.0
        )))
    })
}

/// The resampling of dasrust to what is `given`. An interval that leaves no
/// sample, as a rate taken for one does, is refused.
fn resampled(
    patch: &Patch,
    dim: &str,
    (to, given): (&Amount, &str),
    options: &Resample,
) -> Result<Patch> {
    let made = patch.resample(dim, to.clone(), options);
    let none = match &made {
        Ok(made) => made.coordinate(dim)?.coord().size() == 0,
        Err(error) => error.kind() == Some(Kind::ZeroDivision),
    };
    if !none {
        return made;
    }
    let rate = match dim {
        "time" => "; a rate is written as time=(50.0, \"Hz\")",
        _ => "",
    };
    Err(engine::refused(format!(
        "{dim}: an interval of {given} leaves no sample of the record{rate}"
    )))
}

/// The two items of a tuple or a list of two.
fn pair<'py>(value: &Bound<'py, PyAny>) -> Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    value.extract().ok().or_else(|| {
        let [a, b]: [Bound<'py, PyAny>; 2] = value.extract().ok()?;
        (!value.is_instance_of::<PyString>()).then_some((a, b))
    })
}

/// A number, a number of units as `(2.0, "s")`, or a duration.
pub(super) fn amount(name: &str, value: &Bound<'_, PyAny>) -> PyResult<Amount> {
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

/// The band between two ends, None where neither is given.
fn band_of(ends: [Option<Amount>; 2]) -> Option<Band> {
    Some(match ends {
        [Some(low), Some(high)] => Band::from((low, high)),
        [Some(low), None] => Band::above(low),
        [None, Some(high)] => Band::below(high),
        [None, None] => return None,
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

/// What dasrust calls a coordinate in what it refuses of one.
const UNNAMED: &str = "<coordinate>";

/// A count of one or more.
pub(super) fn count(name: &str, value: i64) -> PyResult<usize> {
    let count = usize::try_from(value).ok().filter(|&n| n > 0);
    count.ok_or_else(|| value_error(format!("{name}: {value} is less than 1")))
}

/// What `name` names among `choices`.
pub(super) fn choice<T: Copy>(what: &str, name: &str, choices: &[(&str, T)]) -> PyResult<T> {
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

/// Places along a dimension, as `_places` of `_coords.py` gives them.
struct Places {
    labels: Labels,
    /// The times that labels of text are, None where they are none.
    times: Option<Labels>,
    units: Option<String>,
    /// Whether one was given, not a list.
    alone: bool,
}

impl Places {
    /// Those of a numpy array of int64, float64 or times of nanoseconds, or
    /// a list of text, with their units, whether there is one and the times
    /// that text is; None for None.
    fn of(given: &Bound<'_, PyAny>) -> PyResult<Option<Places>> {
        type Times<'py> = PyReadonlyArray1<'py, Datetime<Nanoseconds>>;
        type Durations<'py> = PyReadonlyArray1<'py, Timedelta<Nanoseconds>>;
        if given.is_none() {
            return Ok(None);
        }
        let read =
            |held: Times<'_>| Labels::Time(held.as_array().iter().map(|&t| t.into()).collect());
        let (values, units, alone, times): (Bound<'_, PyAny>, _, _, Option<Times<'_>>) =
            given.extract()?;
        let labels = if let Ok(held) = values.extract::<PyReadonlyArray1<'_, f64>>() {
            Labels::Float(held.as_array().to_vec())
        } else if let Ok(held) = values.extract::<PyReadonlyArray1<'_, i64>>() {
            Labels::Int(held.as_array().to_vec())
        } else if let Ok(held) = values.extract::<Times<'_>>() {
            read(held)
        } else if let Ok(held) = values.extract::<Durations<'_>>() {
            Labels::Duration(held.as_array().iter().map(|&t| t.into()).collect())
        } else {
            Labels::Text(values.extract()?)
        };
        Ok(Some(Places {
            labels,
            times: times.map(read),
            units,
            alone,
        }))
    }

    /// These as labels of a coordinate: in its units, and of its kind,
    /// where numbers along times are seconds.
    fn along(&self, coord: &Coordinate<'_>) -> Result<Labels> {
        let name = coord.name();
        let refuse = |why: String| Err(engine::refused(format!("{name}: {why}")));
        let kind = coord.kind();
        let timed = matches!(kind, LabelKind::Time | LabelKind::Duration);
        if let (Some(times), LabelKind::Time) = (&self.times, kind) {
            return Ok(times.clone());
        }
        let numbers: Vec<f64> = match (&self.labels, kind) {
            (_, LabelKind::Text) => return refuse("its labels are text, not numbers".into()),
            (Labels::Text(text), _) => {
                return refuse(format!(
                    "{text:?} are neither numbers nor times, as its labels are"
                ));
            }
            (Labels::Int(numbers), _) => numbers.iter().map(|&n| n as f64).collect(),
            (Labels::Float(numbers), _) => numbers.clone(),
            (Labels::Time(_), LabelKind::Time) | (Labels::Duration(_), LabelKind::Duration) => {
                return Ok(self.labels.clone());
            }
            _ => return refuse("times are given, and its labels are of another kind".into()),
        };
        let to = if timed { Some("s") } else { coord.units() };
        let from = self.units.as_deref();
        let scale = match from.map_or(Some(1.0), |from| engine::scale(Some(from), to)) {
            Some(1.0) if !timed => return Ok(self.labels.clone()),
            Some(scale) => scale,
            None => {
                let (from, to) = (from.unwrap_or_default(), to.unwrap_or("no units"));
                return refuse(format!("{from} cannot be converted to its {to}"));
            }
        };
        let numbers = numbers.into_iter().map(|x| x * scale);
        if !timed {
            return Ok(Labels::Float(numbers.collect()));
        }
        let past = |x| engine::refused(format!("{name}: {x:?} s is past what nanoseconds hold"));
        let ns = numbers.map(|x| engine::nanoseconds(x).ok_or_else(|| past(x)));
        let ns = ns.collect::<Result<_>>()?;
        Ok(match kind {
            LabelKind::Time => Labels::Time(ns),
            _ => Labels::Duration(ns),
        })
    }
}

/// The error of a dimension whose name dasrust does not know there.
fn on_its_labels(dim: &str, error: Error) -> Error {
    let why = error.to_string();
    if !why.contains(UNNAMED) {
        return error;
    }
    let why = why
        .trim_start_matches("Coord: ")
        .trim_start_matches("Value: ")
        .replace(" to use get_next_index, <coordinate> is not.", ".")
        .replace(UNNAMED, "its labels");
    engine::refused(format!("{dim}: {why}"))
}

/// `Patch::correlate` along a dimension of text, such as the SEED ids, whose
/// labels stay in the result: dasrust looks up no text, and counts only along
/// labels in order, so the channels have numbers while it correlates them.
fn correlate_text(
    patch: &Patch,
    dim: &str,
    text: &[String],
    given: Option<&Places>,
    options: &Correlate,
    samples: bool,
) -> Result<Patch> {
    let place = |name: &String| {
        let mut found = (0..).zip(text).filter(|(_, label)| *label == name);
        let why = match (found.next(), found.next()) {
            (Some((k, _)), None) => return Ok(k),
            (None, _) => "is not one of its labels",
            _ => "labels several channels: give the position of one, with samples=True",
        };
        Err(engine::refused(format!("{dim}: {name:?} {why}")))
    };
    let sources = match given {
        None => Sources::All,
        Some(given) => Sources::Each(match &given.labels {
            labels if samples => labels.clone(),
            Labels::Text(names) => Labels::Int(names.iter().map(place).collect::<Result<_>>()?),
            Labels::Float(none) if none.is_empty() => Labels::Int(vec![]), // (of any kind)
            _ => given.along(&patch.coordinate(dim)?)?,
        }),
    };
    let numbers = range(0, 1, text.len(), None)?;
    let numbered = engine::relabelled(patch, |c| match c.name() == dim {
        true => Ok(numbers.clone()),
        false => Ok(c.coord().clone()),
    })?;
    let made = numbered
        .correlate(dim, sources, &options.clone().samples(true))
        .map_err(|error| on_its_labels(dim, error))?;
    let held = patch.coordinate(dim)?;
    let source = format!("source_{dim}");
    engine::relabelled(&made, |c| {
        if c.name() == dim {
            return Ok(held.coord().clone());
        }
        // (the labels of the others are not made: there are many lags)
        let places = (c.name() == source).then(|| c.labels()).transpose()?;
        match places.flatten() {
            Some(Labels::Int(places)) => {
                // (a place below zero counts from the end)
                let named = |k: &i64| &text[k.rem_euclid(text.len() as i64) as usize];
                labels(&places.iter().map(named).collect::<Vec<_>>())
            }
            _ => Ok(c.coord().clone()),
        }
    })
}

/// Correlations of `from` along its dates, with those of its first and last
/// sample, which lags do not tell, as `time_min` and `time_max`.
fn dated(made: Patch, from: &Patch) -> Result<Patch> {
    let mut lags = made
        .dims()
        .iter()
        .filter_map(|dim| dim.strip_prefix("lag_"));
    let along = lags.find_map(|dim| from.coordinate(dim).ok());
    let Some(dates) = along.filter(|c| c.kind() == LabelKind::Time) else {
        return Ok(made);
    };
    match engine::extremes(dates.coord())? {
        Some((first, last)) => engine::dated(&made, [("time_min", first), ("time_max", last)]),
        None => Ok(made),
    }
}

#[pymethods]
impl PyStep {
    #[staticmethod]
    fn pass_filter(dims: &Bound<'_, PyDict>, corners: i64, zerophase: bool) -> PyResult<PyStep> {
        let example = "time=(1.0, 10.0)";
        let (dim, value) = only("pass_filter", example, dims)?;
        let band = ends(&dim, &value)?.and_then(band_of).ok_or_else(|| {
            value_error(format!(
                "{dim}: {value} is not a band, as {example} or {dim}=(1.0, None)"
            ))
        })?;
        let options = PassFilter::default()
            .corners(count("corners", corners)?)
            .zerophase(zerophase);
        Ok(PyStep::new(move |p| filtered(p, &dim, &band, &options)))
    }

    /// A Butterworth filter along time that runs forward only, with limits
    /// in Hz whatever the units of time (none where it has none).
    #[staticmethod]
    fn filter(
        py: Python<'_>,
        low: Option<Bound<'_, PyAny>>,
        high: Option<Bound<'_, PyAny>>,
        corners: i64,
    ) -> PyResult<PyStep> {
        let end = |limit: &Option<Bound<'_, PyAny>>, hertz: bool| {
            let given = |limit: &Bound<'_, PyAny>| match hertz {
                true => amount("filter", (limit, "Hz").into_pyobject(py)?.as_any()),
                false => amount("filter", limit),
            };
            limit.as_ref().map(given).transpose()
        };
        let band = |hertz| {
            let band = band_of([end(&low, hertz)?, end(&high, hertz)?]);
            band.ok_or_else(|| value_error("filter: neither limit is given"))
        };
        let (hertz, plain) = (band(true)?, band(false)?);
        let options = PassFilter::default()
            .corners(count("corners", corners)?)
            .zerophase(false);
        Ok(PyStep::new(move |p| {
            let units = p.coordinate("time")?.units().unwrap_or_default();
            let band = if units.is_empty() { &plain } else { &hertz };
            filtered(p, "time", band, &options)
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

    /// The corners of the band are frequencies in Hz along time, in one over
    /// the units of the coordinate along others.
    #[staticmethod]
    fn whiten(
        dims: &Bound<'_, PyDict>,
        smooth_size: Option<f64>,
        water_level: Option<f64>,
    ) -> PyResult<PyStep> {
        let example = "time=(0.08, 0.1, 1.5, 1.7)";
        let (dim, band) = only("whiten", example, dims)?;
        let mut options = Whiten::default();
        if let Some(size) = smooth_size {
            options = options.smooth_size(size);
        }
        if let Some(level) = water_level {
            options = options.water_level(level);
        }
        if let Ok(corners) = band.extract::<[f64; 4]>() {
            options = options.band(corners);
        } else if let Ok(corners) = band.extract::<[f64; 2]>() {
            options = options.band(corners);
        } else if !(band.is_none() || band.is_instance_of::<PyEllipsis>()) {
            return Err(value_error(format!(
                "{dim}: {band} is not two or four frequencies, as {example}"
            )));
        }
        Ok(PyStep::new(move |p| p.whiten(&dim, &options)))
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

    #[staticmethod]
    fn decimate(dims: &Bound<'_, PyDict>, filter: Option<&str>) -> PyResult<PyStep> {
        let (dim, factor) = only("decimate", "time=4", dims)?;
        let filters = [("iir", Antialias::Iir), ("fir", Antialias::Fir)];
        let filter = filter.map(|name| choice("filter_type", name, &filters));
        let options = Decimate::default().filter(filter.transpose()?);
        let Some(Scalar::Int(whole)) = scalar_in(&factor)? else {
            return Err(value_error(format!(
                "{dim}: {factor} is not a whole number"
            )));
        };
        let factor = count(&dim, whole)?;
        Ok(PyStep::new(move |p| p.decimate(&dim, factor, &options)))
    }

    #[staticmethod]
    fn interpolate(dims: &Bound<'_, PyDict>) -> PyResult<PyStep> {
        let (dim, at) = only("interpolate", "time=times", dims)?;
        let at = Places::of(&at)?;
        Ok(PyStep::new(move |p| {
            let along = |at: &Places| at.along(&p.coordinate(&dim)?);
            p.interpolate(&dim, at.as_ref().map(along).transpose()?.as_ref())
        }))
    }

    #[staticmethod]
    fn resample(dims: &Bound<'_, PyDict>, samples: bool) -> PyResult<PyStep> {
        let (dim, to) = only("resample", "time=0.02", dims)?;
        let number = pair(&to).map_or_else(|| to.clone(), |(number, _)| number);
        let above = match scalar_in(&number)? {
            Some(Scalar::Int(n)) => n > 0,
            Some(Scalar::Float(x)) => x > 0.0 || x.is_nan(),
            Some(Scalar::Duration(ns)) => ns > 0,
            _ => true, // (refused below)
        };
        if !above {
            return Err(value_error(format!("{dim}: {number} is not above 0")));
        }
        let (given, to) = (to.to_string(), amount(&dim, &to)?);
        let options = Resample::default().samples(samples);
        Ok(PyStep::new(move |p| {
            resampled(p, &dim, (&to, &given), &options)
        }))
    }

    #[staticmethod]
    fn hilbert(dim: String) -> PyStep {
        PyStep::new(move |p| p.hilbert(&dim))
    }

    #[staticmethod]
    fn envelope(dim: String) -> PyStep {
        PyStep::new(move |p| p.envelope(&dim))
    }

    #[staticmethod]
    fn stalta(dims: &Bound<'_, PyDict>, samples: bool) -> PyResult<PyStep> {
        let example = "time=(0.5, 10.0)";
        let (dim, value) = only("stalta", example, dims)?;
        let Some([Some(short), Some(long)]) = ends(&dim, &value)? else {
            return Err(value_error(format!(
                "{dim}: {value} is not a short and a long window, as {example}"
            )));
        };
        let options = Stalta::default().samples(samples);
        Ok(PyStep::new(move |p| {
            p.stalta(&dim, (short.clone(), long.clone()), &options)
        }))
    }

    #[staticmethod]
    fn dft(dims: &Bound<'_, PyAny>, real: &Bound<'_, PyAny>, pad: bool) -> PyResult<PyStep> {
        let dims = along(dims)?;
        let options = Dft::default().pad(pad);
        let (options, real) = match real.extract::<Option<bool>>() {
            Ok(Some(true)) => (options.real(), None),
            Ok(_) => (options, None),
            Err(_) => {
                let real: String = real.extract().map_err(|_| {
                    PyTypeError::new_err(format!("real: {real} is no dimension, True or False"))
                })?;
                (options.real_along(&real), Some(real))
            }
        };
        Ok(PyStep::new(move |p| {
            let among = |real: &String| match &dims {
                Dims::All => p.dims().contains(real),
                Dims::One(dim) => dim == real,
                Dims::Each(dims) => dims.contains(real),
            };
            if let Some(real) = real.as_ref().filter(|real| !among(real)) {
                return Err(engine::refused(format!(
                    "real: {real:?} is not one of the dimensions to transform"
                )));
            }
            p.dft(dims.clone(), &options)
        }))
    }

    #[staticmethod]
    fn idft(dims: &Bound<'_, PyAny>) -> PyResult<PyStep> {
        let dims = along(dims)?;
        Ok(PyStep::new(move |p| p.idft(dims.clone())))
    }

    #[staticmethod]
    fn stft(
        dims: &Bound<'_, PyDict>,
        taper: &str,
        overlap: Option<&Bound<'_, PyAny>>,
        samples: bool,
        nfft: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyStep> {
        let (dim, window) = only("stft", "time=10.0", dims)?;
        let window = amount(&dim, &window)?;
        let mut options = Stft::default()
            .taper_window(choice("taper_window", taper, &Window::NAMED)?)
            .samples(samples);
        options = match overlap {
            Some(overlap) => options.overlap(amount("overlap", overlap)?),
            None => options.no_overlap(),
        };
        if let Some(nfft) = nfft {
            options = options.nfft(amount("nfft", nfft)?);
        }
        Ok(PyStep::new(move |p| p.stft(&dim, window.clone(), &options)))
    }

    #[staticmethod]
    fn istft() -> PyStep {
        PyStep::new(|p| p.istft())
    }

    #[staticmethod]
    fn correlate(
        dims: &Bound<'_, PyDict>,
        samples: bool,
        lag_dim: Option<&str>,
        normalize: bool,
        max_lag: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyStep> {
        let (dim, sources) = only("correlate", "distance=0.0", dims)?;
        let given = Places::of(&sources)?;
        let whole = |at: &Places| matches!(at.labels, Labels::Int(_)) && at.units.is_none();
        if samples && !given.as_ref().is_none_or(whole) {
            return Err(value_error(format!(
                "{dim}: with samples=True a source is a whole number, its position"
            )));
        }
        let mut options = Correlate::default().samples(samples).normalize(normalize);
        if let Some(lag_dim) = lag_dim {
            options = options.lag_dim(lag_dim);
        }
        if let Some(max_lag) = max_lag {
            options = options.max_lag(amount("max_lag", max_lag)?);
        }
        Ok(PyStep::new(move |p| {
            let text = p.dims().contains(&dim) && p.coordinate(&dim)?.kind() == LabelKind::Text;
            if text && let Some(Labels::Text(text)) = p.coordinate(&dim)?.labels()? {
                let made = correlate_text(p, &dim, &text, given.as_ref(), &options, samples)?;
                return dated(made, p);
            }
            let Some(given) = &given else {
                return dated(p.correlate(&dim, Sources::All, &options)?, p);
            };
            // (a position is looked up among the labels too)
            if p.coordinate(&dim).is_ok_and(|coord| coord.is_blank()) {
                return Err(engine::refused(format!(
                    "{dim} has no labels, which correlate needs: make the patch with some"
                )));
            }
            let labels = match samples {
                true => given.labels.clone(),
                false => given.along(&p.coordinate(&dim)?)?,
            };
            let sources = match &labels {
                Labels::Int(held) if given.alone => Sources::One(held[0].into()),
                Labels::Float(held) if given.alone => Sources::One(held[0].into()),
                _ => Sources::Each(labels),
            };
            let made = p.correlate(&dim, sources, &options);
            dated(made.map_err(|error| on_its_labels(&dim, error))?, p)
        }))
    }

    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn dispersion_phase_shift(
        velocities: Vec<f64>,
        resolution: Option<&Bound<'_, PyAny>>,
        band: Option<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
        time_dim: Option<&str>,
        distance_dim: &str,
        source: Option<&Bound<'_, PyAny>>,
        normalize: bool,
        direction: &str,
    ) -> PyResult<PyStep> {
        const DIRECTIONS: [(&str, Direction); 3] = [
            ("increasing", Direction::Increasing),
            ("decreasing", Direction::Decreasing),
            ("both", Direction::Both),
        ];
        let mut options = PhaseShift::default()
            .distance_dim(distance_dim)
            .normalize(normalize)
            .direction(choice("direction", direction, &DIRECTIONS)?);
        if let Some(resolution) = resolution {
            options = options.approx_resolution(amount("approx_resolution", resolution)?);
        }
        if let Some((low, high)) = band {
            let limit = |value| amount("approx_freq", value);
            options = options.approx_freq(limit(&low)?, limit(&high)?);
        }
        if let Some(dim) = time_dim {
            options = options.time_dim(dim);
        }
        if let Some(source) = source {
            options = options.source_distance(amount("source_distance", source)?);
        }
        let velocities = Labels::Float(velocities);
        Ok(PyStep::new(move |p| {
            p.dispersion_phase_shift(&velocities, &options)
        }))
    }
}
