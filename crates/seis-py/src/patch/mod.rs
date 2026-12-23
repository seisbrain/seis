//! Bindings of dasrust's patches and spools (``seis._seis.patch``): the
//! classes under `seis.Patch`, `seis.Spool` and their coordinates, which
//! `seis._patch` wraps with the documented interface.
//!
//! A patch reads the caller's array where it lies, without a copy, and its
//! data and labels come back as read-only numpy arrays over the Rust
//! memory, which each array keeps alive. Work that scales with the input
//! runs without the GIL. What is split across threads runs on the
//! engine's own pool, not seis's (DASDAE/dasrust#35), started with the
//! number of threads seis's would have.

mod engine;
mod join;
mod process;
mod spool;
mod values;
mod write;

// What functions take waveforms as (`seis.core._lanes`).
mod lanes;

use std::path::PathBuf;
use std::sync::Once;

use dasrust::{Backend, Coord, Data, Error, Patch, Value, coordinate};
use numpy::PyUntypedArray;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyString, PyTuple};

use crate::common::{Strings, detach_serial, functions, value_error, wanted_threads};
use lanes::{equal_rates, read_codes, read_lanes};
use process::PyStep;
use spool::of_patch;
use values::{Scalar, epoch_ns, raised, scalar_in};
use write::{PyWriter, unwritten};

/// Coordinates of a patch: each name, the dimensions it lies along (None:
/// it is a dimension) and its labels.
type Named<'py> = Vec<(String, Option<Vec<String>>, PyRef<'py, PyCoord>)>;

/// One coordinate: the labels of a dimension, or of samples along some.
#[pyclass(frozen, name = "Coord", module = "seis._seis.patch")]
struct PyCoord {
    coord: Coord,
    labels: PyOnceLock<Py<PyAny>>,
}

impl From<Coord> for PyCoord {
    fn from(coord: Coord) -> PyCoord {
        let labels = PyOnceLock::new();
        PyCoord { coord, labels }
    }
}

/// A step: an exact fraction (a `numerator` and a `denominator`), or a
/// number; along times, both are seconds.
fn step_in(step: &Bound<'_, PyAny>, times: bool) -> PyResult<engine::Step> {
    let refuse = || value_error(format!("step: {step} is not a step"));
    let whole = step.is_instance_of::<pyo3::types::PyInt>();
    if !whole && step.hasattr("numerator")? && !step.hasattr("dtype")? {
        let term = |name: &str| step.getattr(name)?.extract::<i128>().map_err(|_| refuse());
        let (num, den) = (term("numerator")?, term("denominator")?);
        if den < 1 {
            return Err(refuse());
        }
        return Ok(engine::fraction(num, den));
    }
    Ok(match scalar_in(step)?.ok_or_else(refuse)? {
        Scalar::Float(x) if !x.is_finite() => return Err(refuse()),
        Scalar::Int(s) if times => engine::fraction(s.into(), 1),
        // (a step is often one over a rate, and so rounded twice)
        Scalar::Float(s) if times => engine::Step::Frac(engine::simplest(s, 4).ok_or_else(refuse)?),
        Scalar::Time(_) => return Err(refuse()),
        step => engine::Step::Num(step.num()),
    })
}

#[pymethods]
impl PyCoord {
    /// The coordinate of these labels, or of evenly spaced ones given by
    /// two or three of `start`, `stop`, `step` and `shape`.
    #[staticmethod]
    #[pyo3(signature = (array=None, *, start=None, stop=None, step=None, shape=None, units=None))]
    fn make(
        py: Python<'_>,
        array: Option<&Bound<'_, PyUntypedArray>>,
        start: Option<&Bound<'_, PyAny>>,
        stop: Option<&Bound<'_, PyAny>>,
        step: Option<&Bound<'_, PyAny>>,
        shape: Option<Vec<usize>>,
        units: Option<String>,
    ) -> PyResult<PyCoord> {
        size_engine();
        let end = |name: &str, value: Option<&Bound<'_, PyAny>>| {
            let Some(value) = value else { return Ok(None) };
            let found = if value.is_instance_of::<PyString>() {
                Some(Scalar::Time(epoch_ns(value)?))
            } else {
                scalar_in(value)?
            };
            found.map(Some).ok_or_else(|| {
                value_error(format!("{name}: {value} is neither a number nor a time"))
            })
        };
        let (start, stop) = (end("start", start)?, end("stop", stop)?);
        let times = [&start, &stop]
            .iter()
            .any(|e| matches!(e, Some(Scalar::Time(_) | Scalar::Duration(_))));
        let spec = engine::Spec {
            labels: array.map(values::labels_in).transpose()?,
            start: start.map(Scalar::num),
            stop: stop.map(Scalar::num),
            step: step.map(|s| step_in(s, times)).transpose()?,
            shape,
            units,
        };
        let coord = detach_serial(py, |_| engine::coord(spec)).map_err(raised)?;
        Ok(coord.into())
    }

    /// The coordinate of these labels as they are: `make` holds evenly spaced
    /// ones as a grid, whose labels can differ from them by rounding.
    #[staticmethod]
    fn as_given(labels: &Bound<'_, PyUntypedArray>) -> PyResult<PyCoord> {
        let labels = values::labels_in(labels)?;
        Ok(engine::as_given(labels).map_err(raised)?.into())
    }

    /// The coordinate of these text labels.
    #[staticmethod]
    fn text(labels: &Bound<'_, PyAny>) -> PyResult<PyCoord> {
        let labels = Strings::extract_owned(labels, "labels")?;
        Ok(dasrust::labels(&labels).map_err(raised)?.into())
    }

    /// The coordinate of an exact grid (`grid`), its labels of this dtype.
    #[staticmethod]
    fn of_grid(grid: engine::Grid, dtype: &str, units: Option<String>) -> PyResult<PyCoord> {
        size_engine();
        let coord = engine::of_grid(grid, dtype, units).map_err(raised)?;
        Ok(coord.into())
    }

    /// The terms of the exact grid of evenly spaced times or integers, None
    /// for other labels: label k is `origin + (phase + k * num) // den`, in
    /// nanoseconds for times.
    #[getter]
    fn grid(&self) -> Option<engine::Grid> {
        engine::grid(&self.coord)
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.coord.shape())
    }

    #[getter]
    fn size(&self) -> usize {
        self.coord.size()
    }

    #[getter]
    fn is_text(&self) -> bool {
        matches!(self.coord, Coord::Text(_))
    }

    /// Whether it states a shape only, not labels.
    #[getter]
    fn is_blank(&self) -> bool {
        self.coord.partial()
    }

    #[getter]
    fn units(&self) -> Option<&str> {
        self.coord.units().map(|u| &**u)
    }

    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let make = || Ok::<_, PyErr>(values::labels_out(py, &self.coord)?.unbind());
        let labels = self.labels.get_or_try_init(py, make)?.bind(py);
        if self.is_text() {
            Ok(labels.clone())
        } else {
            values::viewed(labels)
        }
    }

    /// The dtype of the labels, which are not made for it; None for text.
    #[getter]
    fn dtype(&self) -> Option<String> {
        engine::descr(&self.coord)
    }

    #[getter]
    fn evenly_sampled(&self) -> bool {
        engine::evenly_sampled(&self.coord)
    }

    #[getter]
    fn sorted(&self, py: Python<'_>) -> PyResult<bool> {
        detach_serial(py, |_| self.coord.sorted()).map_err(|e| raised(e.into()))
    }

    #[getter]
    fn reverse_sorted(&self, py: Python<'_>) -> PyResult<bool> {
        detach_serial(py, |_| self.coord.reverse_sorted()).map_err(|e| raised(e.into()))
    }

    /// The distance from one label to the next, None where it varies.
    #[getter]
    fn step<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let step = self.coord.numeric().and_then(|c| c.step);
        let step = step.filter(|s| !s.is_null());
        step.map(|s| values::num_out(py, s)).transpose()
    }

    /// The exact step as a numerator and a denominator (seconds, for
    /// times).
    #[getter]
    fn step_exact(&self) -> Option<(i128, i128)> {
        engine::step_exact(&self.coord).map(|f| (*f.numer(), *f.denom()))
    }

    /// The least and the greatest label; None for text and blanks.
    fn extremes<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
        let found = detach_serial(py, |_| engine::extremes(&self.coord)).map_err(raised)?;
        let Some((min, max)) = found else {
            return Ok(None);
        };
        Ok(Some((values::num_out(py, min)?, values::num_out(py, max)?)))
    }

    /// Whether the two are equal as dascore compares coordinates: the
    /// same grid, or labels that agree to rounding.
    fn equals(&self, py: Python<'_>, other: &PyCoord) -> PyResult<bool> {
        detach_serial(py, |_| engine::same_coord(&self.coord, &other.coord)).map_err(raised)
    }
}

/// A patch: data, the coordinates labelling it, and attrs.
#[pyclass(frozen, name = "Patch", module = "seis._seis.patch")]
pub(super) struct PyPatch {
    patch: Patch,
    /// The numpy array over the data. Its base is a holder of the Rust
    /// patch, not this object, so it makes no cycle.
    data: PyOnceLock<Py<PyAny>>,
    attrs: PyOnceLock<Py<PyAny>>,
}

/// The id of the first channel of a patch and how many more it has; None
/// where it has no codes.
fn channels(patch: &Patch) -> Option<String> {
    let codes = lanes::codes(patch).ok()?;
    let first = codes.iter().filter_map(|code| code.first());
    let id = first.map(String::as_str).collect::<Vec<_>>().join(".");
    let others = codes[0].len().saturating_sub(1);
    let more = (others > 0).then(|| format!(" and {others} more"));
    let coded = id.chars().any(|c| c != '.');
    coded.then(|| id + more.as_deref().unwrap_or_default())
}

/// What Python raises where a step refuses a patch. Units that the engine
/// does not read, which dasrust leaves to dascore, are named, and a patch
/// without samples is called empty: its labels have no step.
fn refusal(patch: &Patch, error: Error) -> PyErr {
    let unknown = || {
        let data = match patch.attrs().get("data_units") {
            Some(Value::Str(units)) => Some(("data_units", &units[..])),
            _ => None,
        };
        let along = patch.coordinates();
        let along = along.filter_map(|c| Some((c.name(), c.units()?)));
        let mut stated = data.into_iter().chain(along);
        let (name, units) = stated.find(|(_, units)| !engine::reads(units))?;
        let remedy = match name {
            "data_units" => "; change them with update_attrs(data_units=...)",
            _ => "",
        };
        Some(value_error(format!(
            "{name}: the units {units:?} are not known{remedy}"
        )))
    };
    match &error {
        Error::NeedsDascore { .. } => unknown().unwrap_or_else(|| raised(error)),
        _ if patch.shape().contains(&0) => values::retold(raised(error), |why| {
            match why.split_once(" is not evenly sampled") {
                Some((coord, _)) => format!("{coord} has no samples: the patch is empty"),
                None => why,
            }
        }),
        _ => raised(error),
    }
}

/// Why none of the labels of one of these names is found: it has none.
fn blank(patch: &Patch, names: &[String]) -> Option<String> {
    let blank = |name: &&String| patch.coordinate(name).is_ok_and(|c| c.is_blank());
    let name = names.iter().find(blank)?;
    Some(format!(
        "{name} has no labels: give positions with samples=True"
    ))
}

impl From<Patch> for PyPatch {
    fn from(patch: Patch) -> PyPatch {
        PyPatch {
            patch,
            data: PyOnceLock::new(),
            attrs: PyOnceLock::new(),
        }
    }
}

/// Give the engine's pool the size of seis's, before what makes the first
/// coordinate, patch or spool can start it. `DASRUST_NUM_THREADS` still
/// comes first.
fn size_engine() {
    static SIZED: Once = Once::new();
    SIZED.call_once(|| {
        dasrust::set_threads(Some(wanted_threads()));
    });
}

/// When the methods of a patch compute, by dascore's names of the backends.
const BACKENDS: [(&str, Backend); 2] = [("lazy", Backend::Lazy), ("numpy", Backend::Memory)];

fn backend_in(name: &str) -> PyResult<Backend> {
    process::choice("backend", name, &BACKENDS)
}

fn backend_name(backend: Backend) -> &'static str {
    let held = BACKENDS.into_iter().find(|(_, of)| *of == backend);
    held.expect("a backend with a name").0
}

impl PyPatch {
    /// An error of a step that waited, with the patch it is about: the call
    /// that asks for the samples is far from the one that made the step.
    fn named(&self, py: Python<'_>, why: PyErr) -> PyErr {
        let id = channels(&self.patch);
        let time = self.patch.coordinate("time").ok();
        let start = time.and_then(|time| {
            let (start, _) = engine::extremes(time.coord()).ok()??;
            Some(format!("from {}", values::num_out(py, start).ok()?))
        });
        let of: Vec<String> = [id, start].into_iter().flatten().collect();
        match of.is_empty() {
            true => why,
            false => values::retold(why, |why| format!("{why} (patch {})", of.join(" "))),
        }
    }
}

/// The names of a query, or of samples, beside what each asks.
fn named<Q: Clone>(queries: &[(String, Q)]) -> Vec<(&str, Q)> {
    queries.iter().map(|(n, q)| (&n[..], q.clone())).collect()
}

#[pymethods]
impl PyPatch {
    /// The patch of `data`, read where it lies and never copied.
    #[staticmethod]
    fn make(
        py: Python<'_>,
        data: &Bound<'_, PyUntypedArray>,
        dims: Vec<String>,
        coords: Named<'_>,
        attrs: &Bound<'_, PyDict>,
    ) -> PyResult<PyPatch> {
        size_engine();
        let data = values::data_in(data)?;
        let coords = (coords.into_iter())
            .map(|(name, on, coord)| (name, on, coord.coord.clone()))
            .collect();
        let attrs = values::attrs_in(attrs)?;
        let make = || Patch::new(data, engine::manager(dims, coords)?, attrs);
        Ok(detach_serial(py, |_| make()).map_err(raised)?.into())
    }

    #[getter]
    fn dims<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.patch.dims())
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, self.patch.shape())
    }

    /// The name of the data's dtype, known without reading them.
    #[getter]
    fn dtype(&self) -> String {
        self.patch.dtype().name()
    }

    #[getter]
    fn is_loaded(&self) -> bool {
        self.patch.is_loaded()
    }

    /// The bytes of what the largest step still to be computed takes and
    /// gives; of the samples where none is.
    #[getter]
    fn working_bytes(&self) -> usize {
        self.patch.working_bytes()
    }

    /// The sampling rate along time (Hz, `engine::clock`), None where the
    /// times are not evenly spaced.
    #[getter]
    fn rate(&self) -> Option<f64> {
        let time = self.patch.coordinate("time").ok()?;
        let grid = engine::exact_grid(time.coord())?;
        Some(engine::clock(&self.patch, &grid).0)
    }

    /// Whether a step is still to be computed.
    #[getter]
    fn is_pending(&self) -> bool {
        self.patch.is_pending()
    }

    #[getter]
    fn backend(&self) -> &'static str {
        backend_name(self.patch.backend())
    }

    fn set_backend(&self, backend: &str) -> PyResult<PyPatch> {
        Ok(self.patch.set_backend(backend_in(backend)?).into())
    }

    #[getter]
    fn data<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let waits = self.patch.is_pending();
        let make = || Ok::<_, PyErr>(values::data_out(py, self.patch.data())?.unbind());
        let data = self
            .data
            .get_or_try_init(py, make)
            .map_err(|why| match waits {
                true => self.named(py, why),
                false => why,
            });
        values::viewed(data?.bind(py))
    }

    #[getter]
    fn attrs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let make = || Ok::<_, PyErr>(values::attrs_out(py, &self.patch)?.unbind());
        Ok(self.attrs.get_or_try_init(py, make)?.clone_ref(py))
    }

    /// The coordinates: each name, its dimensions and its labels.
    fn coords<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Vec<(String, Bound<'py, PyTuple>, PyCoord)>> {
        (self.patch.coordinates())
            .map(|c| {
                let dims = PyTuple::new(py, c.dims())?;
                Ok((c.name().to_string(), dims, c.coord().clone().into()))
            })
            .collect()
    }

    /// One coordinate by name.
    fn coord(&self, name: &str) -> PyResult<PyCoord> {
        let coord = self.patch.coordinate(name).map_err(raised)?;
        Ok(coord.coord().clone().into())
    }

    #[pyo3(signature = (queries, samples))]
    fn select(
        &self,
        py: Python<'_>,
        queries: &Bound<'_, PyDict>,
        samples: bool,
    ) -> PyResult<PyPatch> {
        let kind_of = |name: &str| {
            let coord = coordinate(self.patch.coords(), name).map_err(raised)?;
            Ok(coord.kind())
        };
        let out = if samples {
            let queries = values::sample_queries(queries)?;
            detach_serial(py, |_| self.patch.iselect(&named(&queries)))
        } else {
            let names: Vec<String> = queries.keys().extract()?;
            let refuse = |error| blank(&self.patch, &names).map_or(error, value_error);
            let queries = values::patch_queries(queries, kind_of).map_err(refuse)?;
            let out = detach_serial(py, |_| self.patch.select(&named(&queries)));
            return Ok(out.map_err(|error| refuse(raised(error)))?.into());
        };
        Ok(out.map_err(raised)?.into())
    }

    /// The patch with its dimensions in this order, `"..."` for those not
    /// named.
    fn transpose(&self, dims: Vec<String>) -> PyResult<PyPatch> {
        let dims: Vec<&str> = dims.iter().map(String::as_str).collect();
        Ok(self.patch.transpose(&dims).map_err(raised)?.into())
    }

    /// What a processing step makes of the patch.
    fn run(&self, py: Python<'_>, step: &PyStep) -> PyResult<PyPatch> {
        let out = detach_serial(py, |_| step.run(&self.patch));
        let out = out.map_err(|error| refusal(&self.patch, error));
        Ok(out?.into())
    }

    fn update_attrs(&self, attrs: &Bound<'_, PyDict>) -> PyResult<PyPatch> {
        let mut changes = vec![];
        for (name, value) in attrs {
            let name: String = name.extract()?;
            let value = values::value_in(&name, &value)?;
            changes.push((name, value));
        }
        Ok(self.patch.update_attrs(changes).map_err(raised)?.into())
    }

    /// What `run` makes of the samples, as an array of `dtype` with these
    /// attrs, and the coordinates of `like`, whose shape it has (without, of
    /// this patch). On the lazy backend it is called when they are first used,
    /// on any thread; `step` is what an error calls it then.
    #[pyo3(signature = (step, attrs, dtype, run, like=None))]
    fn computed(
        &self,
        py: Python<'_>,
        step: &str,
        attrs: &Bound<'_, PyDict>,
        dtype: &str,
        run: Py<PyAny>,
        like: Option<PyRef<'_, PyPatch>>,
    ) -> PyResult<PyPatch> {
        let attrs = values::attrs_in(attrs)?;
        let dtype = engine::native(dtype)
            .ok_or_else(|| value_error(format!("{dtype:?} is no dtype of samples")))?;
        let run = move |data: &Data| {
            let made = |py: Python<'_>| {
                let made = run.bind(py).call1((values::data_out(py, data)?,))?;
                values::data_in(made.cast::<PyUntypedArray>()?)
            };
            Python::attach(made).map_err(engine::carrying)
        };
        let coords = like.as_ref().map_or(&self.patch, |like| &like.patch);
        let coords = coords.coords().clone();
        let make = || (self.patch).computed(step, coords, attrs, dtype, run);
        Ok(detach_serial(py, |_| make()).map_err(raised)?.into())
    }

    /// The patch, its samples read or computed.
    fn load(&self, py: Python<'_>) -> PyResult<PyPatch> {
        let patch = detach_serial(py, |_| self.patch.load());
        let patch = patch.map_err(|why| match self.patch.is_pending() {
            true => self.named(py, raised(why)),
            false => raised(why),
        });
        Ok(patch?.into())
    }

    fn write(&self, py: Python<'_>, path: PathBuf, writer: &PyWriter) -> PyResult<()> {
        writer.check(&self.patch, &path)?;
        detach_serial(py, |_| writer.patch(&self.patch, &path)).map_err(unwritten)
    }

    /// Whether the coordinates of the two are equal, as dascore compares
    /// them.
    fn same_coords(&self, py: Python<'_>, other: &PyPatch) -> PyResult<bool> {
        let (a, b) = (self.patch.coords(), other.patch.coords());
        detach_serial(py, |_| dasrust::same_coords(a, b)).map_err(raised)
    }
}

/// The FDSN source id of each channel by its codes; None where one of them
/// has none (`engine::source_id`).
#[pyfunction]
fn source_ids(codes: Vec<[String; 4]>) -> Option<Vec<String>> {
    codes.into_iter().map(engine::source_id).collect()
}

/// The label of each channel along ``seed_id`` by its codes
/// (`engine::seed_id`).
#[pyfunction]
fn seed_ids(codes: Vec<[String; 4]>) -> Vec<String> {
    codes.iter().map(engine::seed_id).collect()
}

/// Whether two texts name the same units (`"m/s"` and `"m / s"`).
#[pyfunction]
fn same_units(a: Option<&str>, b: Option<&str>) -> bool {
    engine::same_units(a, b)
}

/// The simplest fraction that `x` is the nearest float to, as its
/// numerator and denominator.
#[pyfunction]
fn simplest_fraction(x: f64) -> PyResult<(i128, i128)> {
    let found = engine::simplest(x, 1).map(|f| (f.num, f.den));
    found.ok_or_else(|| value_error(format!("{x} is no fraction")))
}

/// What turns a number of some units into one of others, None where they
/// measure different things; a number without units is one of the others.
#[pyfunction]
fn scale(units: Option<&str>, to: &str) -> Option<f64> {
    engine::scale(units, Some(to))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(
        m; source_ids, seed_ids, same_units, simplest_fraction, scale, read_codes, read_lanes, equal_rates,
        of_patch
    );
    m.add("SAME_RATE", engine::SAME_RATE)?;
    m.add("SAME_TIME", engine::SAME_TIME)?;
    m.add_class::<PyCoord>()?;
    m.add_class::<PyPatch>()?;
    m.add_class::<PyStep>()?;
    m.add_class::<PyWriter>()?;
    m.add_class::<spool::PySpool>()?;
    Ok(())
}
