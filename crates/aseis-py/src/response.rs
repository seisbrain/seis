//! Bindings of instrument response evaluation and removal
//! (``aseis._aseis.response``).
//!
//! Responses arrive as columns (see [`parse_responses`]), built by
//! ``aseis.inventory`` from ObsPy ``Response`` objects; trace data arrive
//! as a list of arrays as in ``aseis._aseis.waveform``. Every call checks
//! all its inputs before it computes anything, so a failing call changes
//! no array, even in place. Results do not depend on the number of threads.

use std::borrow::Cow;

use aseis_response::ResponseError;
use aseis_response::deconvolve::{Removal, RemoveOptions, TraceSpec};
use aseis_response::grid::Grid;
use aseis_response::model::{
    C, CfTransfer, Filter, PzTransfer, Response, Sensitivity, Stage, Symmetry,
};
use aseis_response::plan::{Options, Output};
use aseis_response::spectrum::{Diagnostics, check_size, spectra};
use aseis_response::units::Unit;
use aseis_waveform::par::pieces_mut;
use numpy::ndarray::{Array2, ArrayView1, Ix1};
use numpy::{IntoPyArray, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::common::{MAX_ROWS, Strings, array_arg, value_error, view};
use crate::waveform::{Opts, Work, detach_if, parallel, result, run, untyped};

/// Stage kinds of the ``kind`` column.
const GAIN: i64 = 0;
const PZ_LAPLACE_RADIANS: i64 = 1;
const PZ_LAPLACE_HERTZ: i64 = 2;
const PZ_DIGITAL: i64 = 3;
const CF_ANALOG_RADIANS: i64 = 4;
const CF_ANALOG_HERTZ: i64 = 5;
const CF_DIGITAL: i64 = 6;
const FIR_NONE: i64 = 7;
const FIR_ODD: i64 = 8;
const FIR_EVEN: i64 = 9;
const LIST: i64 = 10;
const POLYNOMIAL: i64 = 11;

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
    aseis_core::limits::check_offsets(offsets.iter().copied(), rows, MAX_ROWS)
        .map_err(|e| PyValueError::new_err(format!("{name}: {e}")))
}

/// Values of stage `s` from a column split by (checked) offsets.
fn part<T: Copy>(values: &[T], offs: &[i64], s: usize) -> Vec<T> {
    values[offs[s] as usize..offs[s + 1] as usize].to_vec()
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
    let response_offsets = column::<i64>(d, "response_offsets")?;
    let kind = column::<i64>(d, "kind")?;
    let kind = view(&kind, "kind")?;
    let n_stages = kind.len();
    let response_offsets = view(&response_offsets, "response_offsets")?;
    let n = offsets("response_offsets", response_offsets, n_stages)?;
    let floats = |name: &str, len: usize| -> PyResult<Vec<f64>> {
        let a = column::<f64>(d, name)?;
        let v = view(&a, name)?;
        check_len(name, v.len(), len)?;
        Ok(v.to_vec())
    };
    let sensitivity = floats("sensitivity", n)?;
    let sensitivity_frequency = floats("sensitivity_frequency", n)?;
    let sequence = column::<i64>(d, "sequence")?;
    let sequence = view(&sequence, "sequence")?;
    check_len("sequence", sequence.len(), n_stages)?;
    let gain = floats("gain", n_stages)?;
    let gain_frequency = floats("gain_frequency", n_stages)?;
    let a0 = floats("a0", n_stages)?;
    let normalization_frequency = floats("normalization_frequency", n_stages)?;
    let input_rate = floats("input_rate", n_stages)?;
    let correction = floats("correction", n_stages)?;
    let units_obj = d
        .get_item("input_units")?
        .ok_or_else(|| PyValueError::new_err("responses lacks the column \"input_units\""))?;
    let units = Strings::extract(&units_obj, "input_units")?;
    check_len("input_units", units.len(), n_stages)?;
    let units: Vec<Unit> = units.iter().map(Unit::parse).collect();
    // Values split by offsets per stage.
    let split = |values: &str, offs: &str| -> PyResult<(Vec<f64>, Vec<i64>)> {
        let v = column::<f64>(d, values)?;
        let o = column::<i64>(d, offs)?;
        let (v, o) = (view(&v, values)?, view(&o, offs)?);
        offsets(offs, o, v.len())?;
        check_len(offs, o.len(), n_stages + 1)?;
        Ok((v.to_vec(), o.to_vec()))
    };
    let split_c = |values: &str, offs: &str| -> PyResult<(Vec<C>, Vec<i64>)> {
        let v = column::<C>(d, values)?;
        let o = column::<i64>(d, offs)?;
        let (v, o) = (view(&v, values)?, view(&o, offs)?);
        offsets(offs, o, v.len())?;
        check_len(offs, o.len(), n_stages + 1)?;
        Ok((v.to_vec(), o.to_vec()))
    };
    let (coefficients, co) = split("coefficients", "coefficient_offsets")?;
    let (denominators, deo) = split("denominators", "denominator_offsets")?;
    let (list_frequency, lo) = split("list_frequency", "list_offsets")?;
    let list_amplitude = floats("list_amplitude", list_frequency.len())?;
    let list_phase = floats("list_phase", list_frequency.len())?;
    let (zeros, zo) = split_c("zeros", "zero_offsets")?;
    let (poles, po) = split_c("poles", "pole_offsets")?;
    let mut stages = Vec::with_capacity(n_stages);
    for s in 0..n_stages {
        let coef = || part(&coefficients, &co, s);
        let den = || part(&denominators, &deo, s);
        let zp = || (part(&zeros, &zo, s), part(&poles, &po, s));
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
                frequency: part(&list_frequency, &lo, s),
                amplitude: part(&list_amplitude, &lo, s),
                phase: part(&list_phase, &lo, s),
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
    Ok(())
}

/// The spectra of the responses (columns, see [`parse_responses`]) at
/// ``frequencies`` (Hz), as ObsPy's ``Response.get_evalresp_response``
/// evaluates them (``output`` ``"DISP"``, ``"VEL"``, ``"ACC"`` or
/// ``"DEF"``; stages ``start_stage`` to ``end_stage``). Returns
/// ``{"spectra": complex128 (responses, frequencies), "sensitivity_mismatch",
/// "list_extrapolated", "polynomial_offset": bool per response}``.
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
    let f = match fv.to_slice() {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(fv.to_vec()),
    };
    let grid = Grid::from_frequencies(f);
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

/// ``Trace.remove_response`` of each array with response
/// ``responses[response_index[i]]`` and sample interval ``delta[i]``;
/// the parameters as ObsPy's (``water_level`` ``None`` for none,
/// ``pre_filt`` four corner frequencies). Arrays are float64, float32,
/// int64, int32 or int16; with ``inplace`` a writeable, contiguous float64
/// array is processed in place (its output ``None``), any other is
/// converted to float64 and the result returned. Returns
/// ``{"arrays": [...], "sensitivity_mismatch", "list_extrapolated",
/// "polynomial_offset": bool per array}``; ``names`` (one per array) name
/// the trace in error messages.
#[pyfunction]
#[pyo3(signature = (arrays, responses, response_index, delta, *, output="VEL",
    water_level=Some(60.0), pre_filt=None, zero_mean=true, taper=true, taper_fraction=0.05,
    start_stage=None, end_stage=None, names=None, inplace=false,
    _debug_input_addresses=false))]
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
    inplace: bool,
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
    let index = array_arg::<i64, Ix1>(response_index, "response_index")?;
    let index = view(&index, "response_index")?;
    let delta = array_arg::<f64, Ix1>(delta, "delta")?;
    let delta = view(&delta, "delta")?;
    let n = arrays.len();
    check_len("response_index", index.len(), n)?;
    check_len("delta", delta.len(), n)?;
    let mut specs = Vec::with_capacity(n);
    let mut samples = 0usize;
    for (i, a) in arrays.iter().enumerate() {
        let npts = untyped(a, &format!("arrays[{i}]"))?.len();
        samples = samples.saturating_add(npts);
        let response = usize::try_from(index[i]).unwrap_or(usize::MAX);
        specs.push(TraceSpec {
            response,
            npts,
            delta: delta[i],
        });
    }
    let par = parallel(py, samples)?;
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
            inplace,
            keep_float32: false,
            addresses: _debug_input_addresses,
            splits: false,
        },
        // (The GIL was released: an array may have been resized since.)
        |i, len| {
            if len == specs[order[i]].npts {
                Ok(())
            } else {
                Err(aseis_waveform::error::WaveformError::invalid(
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
/// float64). With ``inplace`` a writeable, contiguous float64 array is
/// divided in place (its output ``None``). Returns ``{"arrays": [...]}``.
#[pyfunction]
#[pyo3(signature = (arrays, divisors, *, inplace=false, _debug_input_addresses=false))]
fn divide_arrays<'py>(
    py: Python<'py>,
    arrays: Vec<Bound<'py, PyAny>>,
    divisors: &Bound<'py, PyAny>,
    inplace: bool,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let divisors = array_arg::<f64, Ix1>(divisors, "divisors")?;
    let divisors = view(&divisors, "divisors")?;
    check_len("divisors", divisors.len(), arrays.len())?;
    let (list, _, seen) = run(
        py,
        &arrays,
        Opts {
            inplace,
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
    Ok(())
}
