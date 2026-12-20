//! Bindings of instrument response evaluation and removal
//! (``seis._seis.response``).
//!
//! Responses arrive as columns (see [`parse_responses`]), built by
//! ``seis.inventory`` from ObsPy ``Response`` objects; trace data arrive
//! as a list of arrays as in ``seis._seis.waveform``. Every call checks
//! all its inputs before it computes anything, so a failing call changes
//! no array, even in place. Results do not depend on the number of threads.

use numpy::ndarray::{Array2, ArrayView1, Ix1, s};
use numpy::{IntoPyArray, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use seis_response::ResponseError;
use seis_response::deconvolve::{KEPT_BYTES, Removal, RemoveOptions, TraceSpec};
use seis_response::grid::Grid;
use seis_response::model::codes::*;
use seis_response::model::{
    C, CfTransfer, Filter, PzTransfer, Response, Sensitivity, Stage, Symmetry,
};
use seis_response::plan::{Options, Output};
use seis_response::spectrum::{Diagnostics, check_size, spectra};
use seis_response::units::Unit;
use seis_waveform::par::pieces_mut;

use crate::common::{MAX_ROWS, Strings, array_arg, limit, slice, value_error, view};
use crate::waveform::{Opts, Work, detach_if, parallel, result, run, untyped};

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
///   sensitivity: none);
/// * per stage: ``kind`` (int64, see the constants), ``sequence`` (int64),
///   ``gain`` and ``gain_frequency`` (NaN gain: none), ``a0`` and
///   ``normalization_frequency`` (poles and zeros), ``input_rate`` (NaN:
///   no decimation) and ``correction``, ``input_units`` (a sequence of
///   ``str`` or ``None``);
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
    borrow!(sequence: i64);
    check_len("sequence", sequence.len(), n_stages)?;
    floats!(gain, gain_frequency, a0, normalization_frequency, input_rate, correction; n_stages);
    let units_obj = d
        .get_item("input_units")?
        .ok_or_else(|| PyValueError::new_err("responses lacks the column \"input_units\""))?;
    let units = Strings::extract(&units_obj, "input_units")?;
    check_len("input_units", units.len(), n_stages)?;
    let units: Vec<Unit> = units.iter().map(Unit::parse).collect();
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
        let mut stage = Stage::new(sequence[s], filter).with_input_units(units[s]);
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
    /// For arrays of `npts` samples each; the rest as
    /// ``remove_response_arrays`` takes it.
    #[new]
    #[pyo3(signature = (npts, responses, response_index, delta, *, output="VEL",
        water_level=Some(60.0), pre_filt=None, zero_mean=true, taper=true, taper_fraction=0.05,
        start_stage=None, end_stage=None, names=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        npts: Vec<usize>,
        responses: &Bound<'_, PyDict>,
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
        let parsed = parse_responses(responses)?;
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
    ) -> PyResult<Bound<'py, PyList>> {
        let opts = Opts {
            keep_float32: false,
            addresses: false,
            splits: false,
        };
        let npts = self.npts.get(first..).unwrap_or_default();
        let check = |i: usize, len: usize| match npts.get(i) == Some(&len) {
            true => Ok(()),
            false => Err(seis_waveform::error::WaveformError::invalid(
                "the array has another length than was stated",
            )),
        };
        let process = |i: usize, w: &mut Work<'_>| {
            self.removal.process(first + i, w.data());
            Ok(())
        };
        Ok(run(py, &arrays, opts, check, process)?.0)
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

/// ``Trace.remove_response`` of each array with response
/// ``responses[response_index[i]]`` and sample interval ``delta[i]``;
/// the parameters as ObsPy's (``water_level`` ``None`` for none,
/// ``pre_filt`` four corner frequencies). Arrays are float64, float32,
/// int64, int32 or int16, never written to; the results are new float64
/// arrays. Returns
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
    let length = |(i, a)| Ok(untyped(a, &format!("arrays[{i}]"))?.len());
    let npts = (arrays.iter().enumerate().map(length)).collect::<PyResult<Vec<usize>>>()?;
    let specs = trace_specs(&npts, response_index, delta)?;
    let n = arrays.len();
    let par = parallel(py, npts.iter().fold(0, |sum, &n| sum.saturating_add(n)))?;
    let removal = detach_if(py, par, || {
        let mut removal = Removal::new(&parsed, &specs, &opts)?;
        removal.precompute(par);
        Ok::<_, ResponseError>(removal)
    })?
    .map_err(|e| named(e, names.as_ref()))?;
    // Process in key order (see `Removal::order`), mapping back afterwards.
    let order = removal.order();
    let ordered: Vec<Bound<'py, PyAny>> = order.iter().map(|&t| arrays[t].clone()).collect();
    let (list, _, seen) = run(
        py,
        &ordered,
        Opts {
            keep_float32: false,
            addresses: _debug_input_addresses,
            splits: false,
        },
        // (The GIL was released: an array may have been resized since.)
        |i, len| {
            if len == specs[order[i]].npts {
                Ok(())
            } else {
                Err(seis_waveform::error::WaveformError::invalid(
                    "the array changed length during the call",
                ))
            }
        },
        |i, w: &mut Work<'_>| {
            removal.process(order[i], w.data());
            Ok(())
        },
    )?;
    let mut outs: Vec<Option<Bound<'py, PyAny>>> = vec![None; n];
    for (i, item) in list.iter().enumerate() {
        outs[order[i]] = Some(item);
    }
    let seen = seen.map(|seen| {
        let mut back = vec![0usize; n];
        for (i, a) in seen.into_iter().enumerate() {
            back[order[i]] = a;
        }
        back
    });
    let list = PyList::new(py, outs.into_iter().map(|o| o.expect("each trace once")))?;
    let out = result(py, list, seen)?;
    put_diagnostics(&out, removal.diagnostics())?;
    Ok(out)
}

/// ``Trace.remove_sensitivity``: each array divided by ``divisors[i]``
/// (numpy's ``data / value``: float32 stays float32, integers become
/// float64), as new arrays. Returns ``{"arrays": [...]}``.
#[pyfunction]
#[pyo3(signature = (arrays, divisors, *, _debug_input_addresses=false))]
fn divide_arrays<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    divisors: &Bound<'py, PyAny>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let divisors = array_arg::<f64, Ix1>(divisors, "divisors")?;
    let divisors = view(&divisors, "divisors")?;
    check_len("divisors", divisors.len(), arrays.len())?;
    let (list, _, seen) = run(
        py,
        &arrays,
        Opts {
            keep_float32: true,
            addresses: _debug_input_addresses,
            splits: true,
        },
        |_, _| Ok(()),
        |i, w: &mut Work<'_>| {
            // numpy divides float32 data by the divisor rounded to float32;
            // float64 division of the float32 operands rounded to float32
            // is that quotient exactly (53 >= 2 * 24 + 2 bits).
            let d = if w.is_f32() {
                f64::from(divisors[i] as f32)
            } else {
                divisors[i]
            };
            pieces_mut(w.data(), |_, part| part.iter_mut().for_each(|x| *x /= d));
            Ok(())
        },
    )?;
    result(py, list, seen)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(response_spectra, m)?)?;
    m.add_function(wrap_pyfunction!(remove_response_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(divide_arrays, m)?)?;
    m.add_class::<PyRemoval>()?;
    Ok(())
}
