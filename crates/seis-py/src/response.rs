//! Bindings of instrument response evaluation and removal
//! (``seis._seis.response``).
//!
//! Responses arrive as columns (see [`parse_responses`]), made by
//! ``Document.response_columns`` of ``seis._seis.stationxml``; trace data
//! arrive as a list of arrays. Every call checks all its inputs before it
//! computes anything. Results do not depend on the number of threads.

use numpy::ndarray::{Array2, ArrayView1, Ix1, s};
use numpy::{
    IntoPyArray, PyArray1, PyArrayDescrMethods, PyReadonlyArray1, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use seis_response::ResponseError;
use seis_response::deconvolve::{KEPT_BYTES, Removal, RemoveOptions, TraceSpec};
use seis_response::grid::Grid;
use seis_response::model::codes::*;
use seis_response::model::{
    C, CfTransfer, Filter, PzTransfer, Response, Sensitivity, Stage, Symmetry,
};
use seis_response::plan::{Options, Output};
use seis_response::spectrum::{Diagnostics, check_size, spectra};
use seis_response::units::{Motion, Unit};

use crate::common::{
    MAX_ROWS, Strings, array_arg, detach_if, limit, parallel, slice, value_error, view,
};

fn column<'py, T: numpy::Element>(
    d: &Bound<'py, PyDict>,
    name: &str,
) -> PyResult<PyReadonlyArray1<'py, T>> {
    let obj = d
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("responses lacks the column {name:?}")))?;
    array_arg::<T, Ix1>(&obj, name)
}

fn check_len(name: &str, len: usize, want: usize) -> PyResult<()> {
    if len == want {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "{name} has {len} values, expected {want}"
        )))
    }
}

/// The number of groups `offsets` (column `name`) makes of `rows` rows.
fn offsets(name: &str, offsets: ArrayView1<'_, i64>, rows: usize) -> PyResult<usize> {
    crate::common::offsets(name, offsets, rows, MAX_ROWS)
}

/// Values of stage `s` from a column split by (checked) offsets.
fn part<T: Copy>(values: ArrayView1<'_, T>, offs: ArrayView1<'_, i64>, s: usize) -> Vec<T> {
    values
        .slice(s![offs[s] as usize..offs[s + 1] as usize])
        .to_vec()
}

/// The responses described by the columns of `d` (all numpy arrays):
///
/// * per response: ``response_offsets`` (int64, stages of response ``i``
///   are ``response_offsets[i]:response_offsets[i + 1]``),
///   ``sensitivity`` and ``sensitivity_frequency`` (float64, NaN
///   sensitivity: none), ``polynomial`` (the coefficients of the instrument
///   polynomials) split by ``polynomial_offsets``;
/// * per stage: ``kind`` (int64, see the constants), ``sequence`` (int64),
///   ``gain`` and ``gain_frequency`` (NaN gain: none), ``a0`` and
///   ``normalization_frequency`` (poles and zeros), ``input_rate`` (NaN:
///   no decimation) and ``correction``, ``input_units`` and
///   ``output_units`` (sequences of ``str`` or ``None``);
/// * values: ``coefficients`` (FIR, numerators, polynomial) split by
///   ``coefficient_offsets``, ``denominators`` by ``denominator_offsets``,
///   ``zeros`` and ``poles`` (complex128) by ``zero_offsets`` and
///   ``pole_offsets``, ``list_frequency``, ``list_amplitude`` and
///   ``list_phase`` (degrees) by ``list_offsets``.
fn parse_responses(d: &Bound<'_, PyDict>) -> PyResult<Vec<Response>> {
    // The columns are borrowed: each guard stays alive under the name its
    // view shadows. Columns are checked in this order.
    macro_rules! borrow {
        ($name:ident: $t:ty) => {
            let $name = column::<$t>(d, stringify!($name))?;
            let $name = view(&$name, stringify!($name))?;
        };
    }
    // A float64 column of `$len` values.
    macro_rules! floats {
        ($($name:ident),+; $len:expr) => {$(
            borrow!($name: f64);
            check_len(stringify!($name), $name.len(), $len)?;
        )+};
    }
    let response_offsets = column::<i64>(d, "response_offsets")?;
    borrow!(kind: i64);
    let n_stages = kind.len();
    let response_offsets = view(&response_offsets, "response_offsets")?;
    let n = offsets("response_offsets", response_offsets, n_stages)?;
    floats!(sensitivity, sensitivity_frequency; n);
    borrow!(polynomial: f64);
    borrow!(polynomial_offsets: i64);
    let len = limit("the length of polynomial", polynomial.len(), MAX_ROWS)?;
    offsets("polynomial_offsets", polynomial_offsets, len)?;
    check_len("polynomial_offsets", polynomial_offsets.len(), n + 1)?;
    borrow!(sequence: i64);
    check_len("sequence", sequence.len(), n_stages)?;
    floats!(gain, gain_frequency, a0, normalization_frequency, input_rate, correction; n_stages);
    let units = |name: &str| -> PyResult<Vec<Unit>> {
        let given = d.get_item(name)?.ok_or_else(|| {
            PyValueError::new_err(format!("responses lacks the column \"{name}\""))
        })?;
        let given = Strings::extract(&given, name)?;
        check_len(name, given.len(), n_stages)?;
        Ok(given.iter().map(Unit::parse).collect())
    };
    let (input_units, output_units) = (units("input_units")?, units("output_units")?);
    // Values split per stage by an offsets column.
    macro_rules! split {
        ($values:ident: $t:ty, $offs:ident) => {
            let $values = column::<$t>(d, stringify!($values))?;
            let $offs = column::<i64>(d, stringify!($offs))?;
            let ($values, $offs) = (
                view(&$values, stringify!($values))?,
                view(&$offs, stringify!($offs))?,
            );
            // (each stage's values are copied)
            let len = limit(
                concat!("the length of ", stringify!($values)),
                $values.len(),
                MAX_ROWS,
            )?;
            offsets(stringify!($offs), $offs, len)?;
            check_len(stringify!($offs), $offs.len(), n_stages + 1)?;
        };
    }
    split!(coefficients: f64, coefficient_offsets);
    split!(denominators: f64, denominator_offsets);
    split!(list_frequency: f64, list_offsets);
    floats!(list_amplitude, list_phase; list_frequency.len());
    split!(zeros: C, zero_offsets);
    split!(poles: C, pole_offsets);
    let mut stages = Vec::with_capacity(n_stages);
    for s in 0..n_stages {
        let coef = || part(coefficients, coefficient_offsets, s);
        let den = || part(denominators, denominator_offsets, s);
        let zp = || (part(zeros, zero_offsets, s), part(poles, pole_offsets, s));
        let pz = |transfer| {
            let (zeros, poles) = zp();
            Filter::PolesZeros {
                transfer,
                normalization_factor: a0[s],
                normalization_frequency: normalization_frequency[s],
                zeros,
                poles,
            }
        };
        let cf = |transfer| Filter::Coefficients {
            transfer,
            numerator: coef(),
            denominator: den(),
        };
        let fir = |symmetry| Filter::Fir {
            symmetry,
            coefficients: coef(),
        };
        let filter = match kind[s] {
            GAIN => Filter::Gain,
            PZ_LAPLACE_RADIANS => pz(PzTransfer::LaplaceRadians),
            PZ_LAPLACE_HERTZ => pz(PzTransfer::LaplaceHertz),
            PZ_DIGITAL => pz(PzTransfer::Digital),
            CF_ANALOG_RADIANS => cf(CfTransfer::AnalogRadians),
            CF_ANALOG_HERTZ => cf(CfTransfer::AnalogHertz),
            CF_DIGITAL => cf(CfTransfer::Digital),
            FIR_NONE => fir(Symmetry::None),
            FIR_ODD => fir(Symmetry::Odd),
            FIR_EVEN => fir(Symmetry::Even),
            LIST => Filter::List {
                frequency: part(list_frequency, list_offsets, s),
                amplitude: part(list_amplitude, list_offsets, s),
                phase: part(list_phase, list_offsets, s),
            },
            POLYNOMIAL => Filter::Polynomial {
                coefficients: coef(),
            },
            k => {
                return Err(PyValueError::new_err(format!(
                    "kind[{s}] = {k} is not a stage kind (0 to 11)"
                )));
            }
        };
        let mut stage = Stage::new(sequence[s], filter)
            .with_input_units(input_units[s])
            .with_output_units(output_units[s]);
        if !gain[s].is_nan() {
            stage = stage.with_gain(gain[s], gain_frequency[s]);
        }
        if !input_rate[s].is_nan() {
            stage = stage.with_decimation(input_rate[s], correction[s]);
        }
        stages.push(stage);
    }
    let mut out = Vec::with_capacity(n);
    let mut rest = stages.into_iter();
    for i in 0..n {
        let count = (response_offsets[i + 1] - response_offsets[i]) as usize;
        out.push(Response {
            stages: rest.by_ref().take(count).collect(),
            sensitivity: (!sensitivity[i].is_nan()).then_some(Sensitivity {
                value: sensitivity[i],
                frequency: sensitivity_frequency[i],
            }),
            polynomial: part(polynomial, polynomial_offsets, i),
        });
    }
    Ok(out)
}

fn options(output: &str, start_stage: Option<i64>, end_stage: Option<i64>) -> PyResult<Options> {
    Ok(Options {
        output: Output::parse(output).map_err(value_error)?,
        start_stage,
        end_stage,
    })
}

/// The error with the batch position replaced by its name, when given.
fn named(e: ResponseError, names: Option<&Vec<String>>) -> PyErr {
    let name = |i: usize| names.and_then(|n| n.get(i));
    match &e {
        ResponseError::Response { index, message } | ResponseError::Trace { index, message }
            if name(*index).is_some() =>
        {
            PyValueError::new_err(format!("{}: {message}", name(*index).expect("checked")))
        }
        _ => value_error(e),
    }
}

fn put_diagnostics(out: &Bound<'_, PyDict>, d: &[Diagnostics]) -> PyResult<()> {
    let py = out.py();
    let col = |f: fn(&Diagnostics) -> bool| d.iter().map(f).collect::<Vec<bool>>().into_pyarray(py);
    out.set_item("sensitivity_mismatch", col(|d| d.sensitivity_mismatch))?;
    out.set_item("list_extrapolated", col(|d| d.list_extrapolated))?;
    out.set_item("polynomial_offset", col(|d| d.polynomial_offset))?;
    out.set_item("ground_motion", col(|d| d.ground_motion))?;
    Ok(())
}

/// The spectra of the responses (columns, see [`parse_responses`]) at
/// ``frequencies`` (Hz), as ObsPy's ``Response.get_evalresp_response``
/// evaluates them (``output`` ``"DISP"``, ``"VEL"``, ``"ACC"`` or
/// ``"DEF"``; stages ``start_stage`` to ``end_stage``). Returns
/// ``{"spectra": complex128 (responses, frequencies), "sensitivity_mismatch",
/// "list_extrapolated", "polynomial_offset", "ground_motion": bool per
/// response}``.
/// ``names`` (one per response) name the response in error messages.
#[pyfunction]
#[pyo3(signature = (responses, frequencies, *, output="VEL", start_stage=None, end_stage=None,
    names=None, _debug_input_addresses=false))]
#[allow(clippy::too_many_arguments)]
fn response_spectra<'py>(
    py: Python<'py>,
    responses: &Bound<'py, PyDict>,
    frequencies: &Bound<'py, PyAny>,
    output: &str,
    start_stage: Option<i64>,
    end_stage: Option<i64>,
    names: Option<Vec<String>>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = options(output, start_stage, end_stage)?;
    let parsed = parse_responses(responses)?;
    let freq = array_arg::<f64, Ix1>(frequencies, "frequencies")?;
    let fv = view(&freq, "frequencies")?;
    let address = fv.as_ptr() as usize;
    let (n, m) = (parsed.len(), fv.len());
    check_size(n, m).map_err(value_error)?;
    let grid = Grid::from_frequencies(slice(fv, "frequencies")?);
    let par = parallel(py, n * m)?;
    let (values, diagnostics) = detach_if(py, par, || spectra(&parsed, &grid, &opts, par))?
        .map_err(|e| named(e, names.as_ref()))?;
    let values = Array2::from_shape_vec((n, m), values).expect("n rows of m values");
    let out = PyDict::new(py);
    out.set_item("spectra", values.into_pyarray(py))?;
    put_diagnostics(&out, &diagnostics)?;
    if _debug_input_addresses {
        out.set_item("_input_addresses", vec![address])?;
    }
    Ok(out)
}

macro_rules! samples {
    ($($kind:ident: $t:ty),+) => {
        /// The samples of a trace as they are given, borrowed.
        enum Samples<'py> {
            $($kind(PyReadonlyArray1<'py, $t>)),+
        }

        /// A view of [`Samples`].
        enum SamplesView<'a> {
            $($kind(ArrayView1<'a, $t>)),+
        }

        impl<'py> Samples<'py> {
            fn extract(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Self> {
                let a = obj
                    .cast::<PyUntypedArray>()
                    .map_err(|_| PyValueError::new_err(format!("{name} must be a numpy array")))?;
                if a.ndim() != 1 {
                    return Err(PyValueError::new_err(format!(
                        "{name} must be one-dimensional, not {}-dimensional",
                        a.ndim()
                    )));
                }
                let dtype = a.dtype();
                $(if dtype.is_equiv_to(&numpy::dtype::<$t>(obj.py())) {
                    return Ok(Self::$kind(obj.extract()?));
                })+
                Err(PyValueError::new_err(format!(
                    "{name} has dtype {dtype}; expected float64, float32, int64, int32 or int16 \
                     in native byte order"
                )))
            }

            fn view(&self, name: &str) -> PyResult<SamplesView<'_>> {
                Ok(match self {
                    $(Self::$kind(a) => SamplesView::$kind(view(a, name)?)),+
                })
            }
        }

        impl SamplesView<'_> {
            fn len(&self) -> usize {
                match self {
                    $(Self::$kind(v) => v.len()),+
                }
            }

            fn address(&self) -> usize {
                match self {
                    $(Self::$kind(v) => v.as_ptr() as usize),+
                }
            }

            /// A float64 copy (int64 beyond 2^53 rounds, as numpy's astype).
            fn to_f64(&self) -> Vec<f64> {
                match self {
                    $(Self::$kind(v) => match v.to_slice() {
                        Some(s) => s.iter().map(|&x| x as f64).collect(),
                        None => v.iter().map(|&x| x as f64).collect(),
                    }),+
                }
            }
        }
    };
}
samples!(F64: f64, F32: f32, I64: i64, I32: i32, I16: i16);

/// ``remove_response_arrays`` for arrays that come later: what can fail
/// without a sample has, and the spectra last used stay for the next call.
#[pyclass(frozen, name = "Removal", module = "seis._seis.response")]
struct PyRemoval {
    removal: Removal,
    npts: Vec<usize>,
    /// What [`put_diagnostics`] tells of the responses.
    #[pyo3(get)]
    report: Py<PyDict>,
}

#[pymethods]
impl PyRemoval {
    /// For arrays of `npts` samples each and the responses of one or more
    /// sets of columns, which `response_index` counts through; the rest as
    /// ``remove_response_arrays`` takes it.
    #[new]
    #[pyo3(signature = (npts, responses, response_index, delta, *, output="VEL",
        water_level=Some(60.0), pre_filt=None, zero_mean=true, taper=true, taper_fraction=0.05,
        start_stage=None, end_stage=None, names=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        npts: Vec<usize>,
        responses: Vec<Bound<'_, PyDict>>,
        response_index: &Bound<'_, PyAny>,
        delta: &Bound<'_, PyAny>,
        output: &str,
        water_level: Option<f64>,
        pre_filt: Option<[f64; 4]>,
        zero_mean: bool,
        taper: bool,
        taper_fraction: f64,
        start_stage: Option<i64>,
        end_stage: Option<i64>,
        names: Option<Vec<String>>,
    ) -> PyResult<PyRemoval> {
        let opts = RemoveOptions {
            eval: options(output, start_stage, end_stage)?,
            water_level,
            pre_filt,
            zero_mean,
            taper,
            taper_fraction,
        };
        let mut parsed = vec![];
        for columns in &responses {
            parsed.extend(parse_responses(columns)?);
        }
        let specs = trace_specs(&npts, response_index, delta)?;
        let removal = detach_if(py, false, || Removal::new(&parsed, &specs, &opts))?
            .map_err(|e| named(e, names.as_ref()))?
            .keeping(KEPT_BYTES);
        let report = PyDict::new(py);
        put_diagnostics(&report, removal.diagnostics())?;
        Ok(PyRemoval {
            removal,
            npts,
            report: report.unbind(),
        })
    }

    /// The arrays from place `first` on without their responses.
    fn process<'py>(
        &self,
        py: Python<'py>,
        first: usize,
        arrays: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
        let given = samples(&arrays)?;
        let data = views(&given)?;
        let mut stated = self.npts.iter().skip(first);
        for (i, x) in data.iter().enumerate() {
            if stated.next() != Some(&x.len()) {
                return Err(PyValueError::new_err(format!(
                    "arrays[{i}]: the array has another length than was stated"
                )));
            }
        }
        let par = parallel(py, count(&data))?;
        let traces = (first..).zip(&data).collect();
        let removed = detach_if(py, par, || removed(&self.removal, traces, par))?;
        Ok(removed.into_iter().map(|x| x.into_pyarray(py)).collect())
    }
}

/// The response and the sampling of each trace, of so many samples each.
fn trace_specs(
    npts: &[usize],
    response_index: &Bound<'_, PyAny>,
    delta: &Bound<'_, PyAny>,
) -> PyResult<Vec<TraceSpec>> {
    let index = array_arg::<i64, Ix1>(response_index, "response_index")?;
    let index = view(&index, "response_index")?;
    let delta = array_arg::<f64, Ix1>(delta, "delta")?;
    let delta = view(&delta, "delta")?;
    check_len("response_index", index.len(), npts.len())?;
    check_len("delta", delta.len(), npts.len())?;
    let spec = |(i, &npts)| TraceSpec {
        response: usize::try_from(index[i]).unwrap_or(usize::MAX),
        npts,
        delta: delta[i],
    };
    Ok(npts.iter().enumerate().map(spec).collect())
}

/// The arrays as they are given, borrowed.
fn samples<'py>(arrays: &[Bound<'py, PyAny>]) -> PyResult<Vec<Samples<'py>>> {
    let named = arrays.iter().enumerate();
    named
        .map(|(i, a)| Samples::extract(a, &format!("arrays[{i}]")))
        .collect()
}

fn views<'a>(given: &'a [Samples<'_>]) -> PyResult<Vec<SamplesView<'a>>> {
    let named = given.iter().enumerate();
    named
        .map(|(i, a)| a.view(&format!("arrays[{i}]")))
        .collect()
}

/// The number of samples in all.
fn count(data: &[SamplesView<'_>]) -> usize {
    data.iter().fold(0, |n, x| n.saturating_add(x.len()))
}

/// These traces of `removal` (their places and samples) without their
/// responses, in the order of their places.
fn removed(
    removal: &Removal,
    traces: Vec<(usize, &SamplesView<'_>)>,
    parallel: bool,
) -> Vec<Vec<f64>> {
    let one = |&(t, x): &(usize, &SamplesView<'_>)| {
        let mut x = x.to_f64();
        removal.process(t, &mut x);
        (t, x)
    };
    let mut removed: Vec<(usize, Vec<f64>)> = if parallel {
        traces.par_iter().map(one).collect()
    } else {
        traces.iter().map(one).collect()
    };
    removed.sort_unstable_by_key(|&(t, _)| t);
    removed.into_iter().map(|(_, x)| x).collect()
}

/// ``Trace.remove_response`` of each array with response
/// ``responses[response_index[i]]`` and sample interval ``delta[i]``;
/// the parameters as ObsPy's (``water_level`` ``None`` for none,
/// ``pre_filt`` four corner frequencies). Arrays are float64, float32,
/// int64, int32 or int16, never written to; the results are new float64
/// arrays. A response whose first stage is a polynomial, or that has only
/// that of the instrument, is evaluated on the samples as they are. Returns
/// ``{"arrays": [...], "sensitivity_mismatch", "list_extrapolated",
/// "polynomial_offset", "ground_motion": bool per array}``; ``names`` (one
/// per array) name the trace in error messages.
#[pyfunction]
#[pyo3(signature = (arrays, responses, response_index, delta, *, output="VEL",
    water_level=Some(60.0), pre_filt=None, zero_mean=true, taper=true, taper_fraction=0.05,
    start_stage=None, end_stage=None, names=None, _debug_input_addresses=false))]
#[allow(clippy::too_many_arguments)]
fn remove_response_arrays<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    responses: &Bound<'py, PyDict>,
    response_index: &Bound<'py, PyAny>,
    delta: &Bound<'py, PyAny>,
    output: &str,
    water_level: Option<f64>,
    pre_filt: Option<[f64; 4]>,
    zero_mean: bool,
    taper: bool,
    taper_fraction: f64,
    start_stage: Option<i64>,
    end_stage: Option<i64>,
    names: Option<Vec<String>>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let opts = RemoveOptions {
        eval: options(output, start_stage, end_stage)?,
        water_level,
        pre_filt,
        zero_mean,
        taper,
        taper_fraction,
    };
    let parsed = parse_responses(responses)?;
    let given = samples(&arrays)?;
    let data = views(&given)?;
    let npts: Vec<usize> = data.iter().map(SamplesView::len).collect();
    let specs = trace_specs(&npts, response_index, delta)?;
    let par = parallel(py, count(&data))?;
    let (arrays, diagnostics) = detach_if(py, par, || {
        let mut removal = Removal::new(&parsed, &specs, &opts)?;
        removal.precompute(par);
        let traces = removal.order().into_iter().map(|t| (t, &data[t]));
        let arrays = removed(&removal, traces.collect(), par);
        Ok::<_, ResponseError>((arrays, removal.diagnostics().to_vec()))
    })?
    .map_err(|e| named(e, names.as_ref()))?;
    let out = PyDict::new(py);
    let arrays = arrays.into_iter().map(|x| x.into_pyarray(py));
    out.set_item("arrays", arrays.collect::<Vec<_>>())?;
    if _debug_input_addresses {
        let addresses: Vec<usize> = data.iter().map(SamplesView::address).collect();
        out.set_item("_input_addresses", addresses)?;
    }
    put_diagnostics(&out, &diagnostics)?;
    Ok(out)
}

/// The motion of the ground that ``units`` are of (``"displacement"``,
/// ``"velocity"`` or ``"acceleration"``), and what takes it to m, m/s or
/// m/s² (1e-9 for ``"NM/S"``); None for other units.
#[pyfunction]
fn ground_motion(units: Option<&str>) -> Option<(&'static str, f64)> {
    let unit = Unit::parse(units);
    let name = match unit.motion().filter(|_| unit.ground)? {
        Motion::Displacement => "displacement",
        Motion::Velocity => "velocity",
        Motion::Acceleration => "acceleration",
    };
    Some((name, 1.0 / unit.scale))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ground_motion, m)?)?;
    m.add_function(wrap_pyfunction!(response_spectra, m)?)?;
    m.add_function(wrap_pyfunction!(remove_response_arrays, m)?)?;
    m.add_class::<PyRemoval>()?;
    Ok(())
}
