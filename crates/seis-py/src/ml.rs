//! Bindings of the deep-learning pickers (``seis._seis.ml``).
//!
//! ``Network(template, names, arrays)`` fills a weightless graph template
//! of ``templates()`` with the arrays of a state dict and loads it (tract,
//! CPU); only seis's templates run, never a graph from elsewhere.
//! ``annotate`` runs SeisBench's annotate pipeline on
//! traces (a sequence of 1-D float64 arrays, borrowed without a copy when
//! contiguous, with per-trace ``sampling_rate``, ``start`` in ns, ids,
//! numpy dtype numbers and calibration) and returns the annotation traces
//! as columns, their data a list of float32 arrays moved into numpy.
//! ``classify`` triggers on annotation traces; ``predict`` runs the
//! normalisation and the network on windows. Work runs without the GIL on
//! seis's pool; results do not depend on the number of threads. Invalid
//! input raises ``ValueError``.

use std::borrow::Cow;
use std::collections::HashMap;

use numpy::ndarray::{Array3, Ix1, Ix3, IxDyn};
use numpy::{IntoPyArray, PyReadonlyArray, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use seis_ml::annotate::{Annotated, normalise};
use seis_ml::classify::{self, Kind, Rule};
use seis_ml::group::Span;
use seis_ml::network::run_windows;
use seis_ml::pieces::{self, Picker, Read};
use seis_ml::spec::{AnnotateParams, Bandpass, ModelSpec, Norm, NormAxes, Stacking};
use seis_ml::stream::{Notes, Trace, TraceId};
use seis_ml::template::{self, Weight};
use seis_ml::{Network as _, TractNetwork};

use crate::common::traces::Traces;
use crate::common::{
    Addresses, Columns, MAX_ROWS, Strings, Text, Unlocked, array_arg, count, detach, detach_with,
    functions, limit, same_len, slice, value_error, view,
};

/// A sequence of numpy arrays of one dtype and dimension.
fn array_list<'py, T: numpy::Element, D: ndarray::Dimension>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Vec<PyReadonlyArray<'py, T, D>>> {
    let not = || value_error(format!("{name} must be a sequence of arrays"));
    if obj.is_instance_of::<pyo3::types::PyString>() {
        return Err(not());
    }
    let mut out = Vec::new();
    for (i, item) in obj.try_iter().map_err(|_| not())?.enumerate() {
        out.push(array_arg::<T, D>(&item?, &format!("{name}[{i}]"))?);
    }
    limit(&format!("the number of {name}"), out.len(), MAX_ROWS)?;
    Ok(out)
}

/// Template `template` filled with the weights `names` and `arrays`
/// (float32, any shape) and loaded by tract:
/// ``Network(template, names, arrays)``. The weights are copied into the
/// network.
#[pyclass(frozen, name = "Network", module = "seis._seis.ml")]
struct PyNetwork(TractNetwork);

#[pymethods]
impl PyNetwork {
    #[new]
    fn new<'py>(
        py: Python<'py>,
        template: &str,
        names: Vec<String>,
        arrays: &Bound<'py, PyAny>,
    ) -> PyResult<Self> {
        let t = template::template(template).map_err(value_error)?;
        let arrs: Vec<PyReadonlyArray<'py, f32, IxDyn>> = array_list(arrays, "arrays")?;
        if arrs.len() != names.len() {
            return Err(value_error(format!(
                "{} names but {} arrays",
                names.len(),
                arrs.len()
            )));
        }
        // Shapes are checked against the template before any array is read
        // or copied.
        let slots: HashMap<String, Vec<usize>> = template::slots(t)
            .map_err(value_error)?
            .into_iter()
            .collect();
        for (i, (name, arr)) in names.iter().zip(&arrs).enumerate() {
            let Some(shape) = slots.get(name) else {
                return Err(value_error(format!(
                    "the {template} template has no weight {name:?} (arrays[{i}])"
                )));
            };
            if arr.shape() != shape.as_slice() {
                return Err(value_error(format!(
                    "arrays[{i}] ({name}) has shape {:?}, the template's is {shape:?}",
                    arr.shape()
                )));
            }
        }
        let views: Vec<ndarray::ArrayViewD<'_, f32>> = arrs
            .iter()
            .enumerate()
            .map(|(i, a)| view(a, &format!("arrays[{i}]")))
            .collect::<PyResult<_>>()?;
        py.detach(|| {
            // Arrays not in C order are copied in logical order.
            let values: Vec<Cow<'_, [f32]>> = views
                .iter()
                .map(|v| {
                    v.as_slice()
                        .map_or_else(|| Cow::Owned(v.iter().copied().collect()), Cow::Borrowed)
                })
                .collect();
            let weights: Vec<Weight<'_>> = names
                .iter()
                .zip(&views)
                .zip(&values)
                .map(|((name, v), values)| Weight {
                    name,
                    shape: v.shape(),
                    values,
                })
                .collect();
            TractNetwork::from_onnx(&template::fill(t, &weights)?)
        })
        .map(Self)
        .map_err(value_error)
    }

    /// Input components.
    #[getter]
    fn channels(&self) -> usize {
        self.0.channels()
    }

    /// Samples per window.
    #[getter]
    fn samples(&self) -> usize {
        self.0.samples()
    }

    /// Output classes.
    #[getter]
    fn classes(&self) -> usize {
        self.0.classes()
    }
}

/// The names of the weightless graph templates.
#[pyfunction]
fn templates() -> Vec<&'static str> {
    template::TEMPLATES.iter().map(|(n, _)| *n).collect()
}

/// The weight slots of template `name`: a dict of ``name`` (list of str)
/// and ``shape`` (list of tuples).
#[pyfunction]
fn template_slots<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    let t = template::template(name).map_err(value_error)?;
    let slots = template::slots(t).map_err(value_error)?;
    let d = PyDict::new(py);
    let (names, shapes): (Vec<String>, Vec<Vec<usize>>) = slots.into_iter().unzip();
    d.set_item("name", names)?;
    d.set_item(
        "shape",
        PyList::new(
            py,
            shapes
                .into_iter()
                .map(|s| pyo3::types::PyTuple::new(py, s))
                .collect::<PyResult<Vec<_>>>()?,
        )?,
    )?;
    Ok(d)
}

/// Four text columns of `n` values without nulls.
fn id_columns(
    a: &mut Addresses,
    columns: [(&Bound<'_, PyAny>, &str); 4],
    n: usize,
) -> PyResult<Vec<Strings>> {
    columns
        .into_iter()
        .map(|(obj, name)| {
            let s = a.strings(obj, name)?;
            if s.null_count() > 0 {
                return Err(value_error(format!("{name} must not hold missing values")));
            }
            if s.len() != n {
                return Err(value_error(format!(
                    "{name} has {} values but there are {n} traces",
                    s.len()
                )));
            }
            Ok(s)
        })
        .collect()
}

/// The trace ids of the columns, deduplicated: the ids and each trace's
/// index into them.
fn trace_ids(cols: &[Strings]) -> (Vec<TraceId>, Vec<usize>) {
    let cols: Vec<Vec<&str>> = cols
        .iter()
        .map(|c| c.iter().map(Option::unwrap_or_default).collect())
        .collect();
    let mut ids: Vec<TraceId> = Vec::new();
    let mut pos: HashMap<[&str; 4], usize> = HashMap::new();
    let index = (0..cols[0].len())
        .map(|i| {
            let key = [cols[0][i], cols[1][i], cols[2][i], cols[3][i]];
            *pos.entry(key).or_insert_with(|| {
                ids.push(TraceId {
                    network: key[0].to_string(),
                    station: key[1].to_string(),
                    location: key[2].to_string(),
                    channel: key[3].to_string(),
                });
                ids.len() - 1
            })
        })
        .collect();
    (ids, index)
}

/// The model's needs from keywords.
#[allow(clippy::too_many_arguments)]
fn model_spec(
    component_order: String,
    in_samples: usize,
    model_sampling_rate: f64,
    norm: &str,
    norm_axes: &str,
    taper: bool,
    filter: Option<(f64, f64, i64, bool)>,
) -> PyResult<ModelSpec> {
    let filter = match filter {
        Some((freqmin, freqmax, corners, zerophase)) => Some(Bandpass {
            freqmin,
            freqmax,
            corners: count("filter corners", corners)?,
            zerophase,
        }),
        None => None,
    };
    let norm = match norm {
        "std" => Norm::Std,
        "peak" => Norm::Peak,
        _ => {
            return Err(value_error(format!(
                "norm must be \"std\" or \"peak\", got {norm:?}"
            )));
        }
    };
    let norm_axes = match norm_axes {
        "channel" => NormAxes::Channel,
        "window" => NormAxes::Window,
        _ => {
            return Err(value_error(format!(
                "norm_axes must be \"channel\" or \"window\", got {norm_axes:?}"
            )));
        }
    };
    let spec = ModelSpec {
        component_order,
        in_samples,
        sampling_rate: model_sampling_rate,
        norm,
        norm_axes,
        taper,
        filter,
    };
    spec.validate().map_err(value_error)?;
    Ok(spec)
}

/// The model and how to annotate, from the keywords of [`annotate`] and
/// [`pick`].
#[allow(clippy::type_complexity)]
fn model(
    (component_order, in_samples, model_sampling_rate, norm, norm_axes, taper, filter): (
        String,
        i64,
        f64,
        &str,
        &str,
        bool,
        Option<(f64, f64, i64, bool)>,
    ),
    (overlap, blinding, stacking, strict, flexible, zerophase_resample, batch_size): (
        f64,
        (i64, i64),
        &str,
        bool,
        bool,
        bool,
        i64,
    ),
) -> PyResult<(ModelSpec, AnnotateParams)> {
    let in_samples = count("in_samples", in_samples)?;
    let blinding = (
        count("blinding", blinding.0)?,
        count("blinding", blinding.1)?,
    );
    let batch_size = count("batch_size", batch_size)?;
    let spec = model_spec(
        component_order,
        in_samples,
        model_sampling_rate,
        norm,
        norm_axes,
        taper,
        filter,
    )?;
    let params = AnnotateParams {
        overlap: AnnotateParams::overlap_samples(overlap, in_samples).map_err(value_error)?,
        blinding,
        stacking: Stacking::from_name(stacking).map_err(value_error)?,
        strict,
        flexible_horizontal_components: flexible,
        zerophase_resample,
        batch_size,
    };
    params.validate(in_samples).map_err(value_error)?;
    Ok((spec, params))
}

/// When traces began, and when the sample after their last one would be (two
/// int64 arrays, ns), if their recorders' clocks counted other times.
type Recorded<'py> = Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>;

/// The pairs of [`Recorded`] of `n` traces, or none.
fn pairs(recorded: &Recorded<'_>, n: usize) -> PyResult<Vec<(i64, i64)>> {
    let Some((first, last)) = recorded else {
        return Ok(Vec::new());
    };
    let first = array_arg::<i64, Ix1>(first, "recorded")?;
    let last = array_arg::<i64, Ix1>(last, "recorded")?;
    let (first, last) = (view(&first, "recorded")?, view(&last, "recorded")?);
    let lens = [
        ("start", n),
        ("recorded[0]", first.len()),
        ("recorded[1]", last.len()),
    ];
    same_len(&lens, MAX_ROWS)?;
    Ok(first.iter().copied().zip(last.iter().copied()).collect())
}

/// SeisBench's ``annotate`` with the network `network`, of one instrument of a
/// station at each time: a dict of the annotation traces (``network``,
/// ``station``, ``location`` and ``instrument``, the channel code without the
/// component, as pyarrow strings; ``label``, ``start`` in ns, ``sampling_rate``; ``data``, a
/// list of float32 arrays) and what SeisBench would have warned about
/// (``short_fragments``, ``mismatching_records``, ``became_highpass``,
/// ``one_sample``, ``both_horizontals``).
#[pyfunction]
#[pyo3(signature = (
    network, traces, sampling_rate, start, trace_network, trace_station, trace_location,
    trace_channel, dtype, calib, *, recorded=None, component_order, in_samples, model_sampling_rate, norm,
    norm_axes, taper, filter, overlap, blinding, stacking, strict, flexible_horizontal_components,
    zerophase_resample, batch_size, _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn annotate<'py>(
    py: Python<'py>,
    network: &PyNetwork,
    traces: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    start: &Bound<'py, PyAny>,
    trace_network: &Bound<'py, PyAny>,
    trace_station: &Bound<'py, PyAny>,
    trace_location: &Bound<'py, PyAny>,
    trace_channel: &Bound<'py, PyAny>,
    dtype: &Bound<'py, PyAny>,
    calib: &Bound<'py, PyAny>,
    recorded: Recorded<'py>,
    component_order: String,
    in_samples: i64,
    model_sampling_rate: f64,
    norm: &str,
    norm_axes: &str,
    taper: bool,
    filter: Option<(f64, f64, i64, bool)>,
    overlap: f64,
    blinding: (i64, i64),
    stacking: &str,
    strict: bool,
    flexible_horizontal_components: bool,
    zerophase_resample: bool,
    batch_size: i64,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let (spec, params) = model(
        (
            component_order,
            in_samples,
            model_sampling_rate,
            norm,
            norm_axes,
            taper,
            filter,
        ),
        (
            overlap,
            blinding,
            stacking,
            strict,
            flexible_horizontal_components,
            zerophase_resample,
            batch_size,
        ),
    )?;
    let t = Traces::new(traces, sampling_rate, "traces")?;
    let n = t.arrays.len();
    let mut a = Addresses::new(_debug_input_addresses);
    let data = t.data(&mut a, "traces")?;
    let rates = t.rates(&mut a)?;
    let starts = array_arg::<i64, Ix1>(start, "start")?;
    let dtypes = array_arg::<i64, Ix1>(dtype, "dtype")?;
    let calibs = array_arg::<f64, Ix1>(calib, "calib")?;
    let (starts, dtypes, calibs) = (
        a.view(&starts, "start")?,
        a.view(&dtypes, "dtype")?,
        a.view(&calibs, "calib")?,
    );
    for (name, len) in [
        ("start", starts.len()),
        ("dtype", dtypes.len()),
        ("calib", calibs.len()),
    ] {
        if len != n {
            return Err(value_error(format!(
                "{name} has {len} values but there are {n} traces"
            )));
        }
    }
    let cols = id_columns(
        &mut a,
        [
            (trace_network, "trace_network"),
            (trace_station, "trace_station"),
            (trace_location, "trace_location"),
            (trace_channel, "trace_channel"),
        ],
        n,
    )?;
    let recorded = pairs(&recorded, n)?;
    let net = &network.0;
    let run = |u: &Unlocked| -> Result<AnnotationColumns, String> {
        let (ids, index) = trace_ids(&cols);
        let mut input = Vec::with_capacity(n);
        for (i, d) in data.iter().enumerate() {
            input.push(Trace {
                id: index[i],
                start: starts[i],
                sampling_rate: rates[i],
                data: Cow::Borrowed(d.as_ref()),
                dtype: i32::try_from(dtypes[i]).map_err(|_| not_a_type(i))?,
                calib: calibs[i],
            });
        }
        let out = seis_ml::annotate(input, &ids, &recorded, &spec, &params, net)
            .map_err(|e| e.to_string())?;
        Ok(AnnotationColumns::from(u, out, &ids))
    };
    let out = detach_with(py, run)?.map_err(value_error)?;
    let c = Columns::new(py);
    c.put_text("network", out.network)?;
    c.put_text("station", out.station)?;
    c.put_text("location", out.location)?;
    c.put_text("instrument", out.instrument)?;
    c.put("label", out.label)?;
    c.put("start", out.start)?;
    c.put("sampling_rate", out.sampling_rate)?;
    c.put_value(
        "data",
        PyList::new(py, out.data.into_iter().map(|x| x.into_pyarray(py)))?,
    )?;
    put_notes(&c, out.notes)?;
    let d = c.into_dict();
    a.attach(&d)?;
    Ok(d)
}

fn not_a_type(i: usize) -> String {
    format!("dtype[{i}] is not a numpy type number")
}

/// Where traces lie, their types and their ids, from the columns of [`pick`]
/// and [`shares`].
fn lying(
    py: Python<'_>,
    sampling_rate: &Bound<'_, PyAny>,
    start: &Bound<'_, PyAny>,
    npts: &Bound<'_, PyAny>,
    [network, station, location, channel]: [&Bound<'_, PyAny>; 4],
    dtype: &Bound<'_, PyAny>,
) -> PyResult<(Vec<Span>, Vec<i32>, Vec<TraceId>)> {
    let rates = array_arg::<f64, Ix1>(sampling_rate, "sampling_rate")?;
    let starts = array_arg::<i64, Ix1>(start, "start")?;
    let npts = array_arg::<i64, Ix1>(npts, "npts")?;
    let dtypes = array_arg::<i64, Ix1>(dtype, "dtype")?;
    let (rates, starts, npts, dtypes) = (
        view(&rates, "sampling_rate")?,
        view(&starts, "start")?,
        view(&npts, "npts")?,
        view(&dtypes, "dtype")?,
    );
    let n = same_len(
        &[
            ("sampling_rate", rates.len()),
            ("start", starts.len()),
            ("npts", npts.len()),
            ("dtype", dtypes.len()),
        ],
        MAX_ROWS,
    )?;
    let cols = id_columns(
        &mut Addresses::new(false),
        [
            (network, "trace_network"),
            (station, "trace_station"),
            (location, "trace_location"),
            (channel, "trace_channel"),
        ],
        n,
    )?;
    let (ids, index) = detach(py, || trace_ids(&cols))?;
    let spans = (0..n)
        .map(|i| {
            Ok(Span {
                id: index[i],
                start: starts[i],
                sampling_rate: rates[i],
                npts: count(&format!("npts[{i}]"), npts[i])?,
                t_offset: 0.0,
            })
        })
        .collect::<PyResult<Vec<Span>>>()?;
    let dtypes = (dtypes.iter().enumerate())
        .map(|(i, &d)| i32::try_from(d).map_err(|_| value_error(not_a_type(i))))
        .collect::<PyResult<Vec<i32>>>()?;
    Ok((spans, dtypes, ids))
}

/// How much of the instrument of each trace is annotated beside the others of
/// its station, as far as the times of the traces tell: whether it is to
/// ``read``, and for how long (s) something would be predicted from it
/// ``alone``, and is (``chosen``); NaN if it has the station for itself.
#[pyfunction]
#[pyo3(signature = (
    sampling_rate, start, npts, trace_network, trace_station, trace_location, trace_channel, dtype,
    *, recorded=None, component_order, in_samples, model_sampling_rate, norm, norm_axes, taper, filter, overlap,
    blinding, stacking, strict, flexible_horizontal_components, zerophase_resample, batch_size
))]
#[allow(clippy::too_many_arguments)]
fn shares<'py>(
    py: Python<'py>,
    sampling_rate: &Bound<'py, PyAny>,
    start: &Bound<'py, PyAny>,
    npts: &Bound<'py, PyAny>,
    trace_network: &Bound<'py, PyAny>,
    trace_station: &Bound<'py, PyAny>,
    trace_location: &Bound<'py, PyAny>,
    trace_channel: &Bound<'py, PyAny>,
    dtype: &Bound<'py, PyAny>,
    recorded: Recorded<'py>,
    component_order: String,
    in_samples: i64,
    model_sampling_rate: f64,
    norm: &str,
    norm_axes: &str,
    taper: bool,
    filter: Option<(f64, f64, i64, bool)>,
    overlap: f64,
    blinding: (i64, i64),
    stacking: &str,
    strict: bool,
    flexible_horizontal_components: bool,
    zerophase_resample: bool,
    batch_size: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let (spec, params) = model(
        (
            component_order,
            in_samples,
            model_sampling_rate,
            norm,
            norm_axes,
            taper,
            filter,
        ),
        (
            overlap,
            blinding,
            stacking,
            strict,
            flexible_horizontal_components,
            zerophase_resample,
            batch_size,
        ),
    )?;
    let codes = [trace_network, trace_station, trace_location, trace_channel];
    let (spans, dtypes, ids) = lying(py, sampling_rate, start, npts, codes, dtype)?;
    let recorded = pairs(&recorded, spans.len())?;
    let shares = detach(py, || {
        pieces::shares(&spans, &dtypes, &ids, &recorded, &spec, &params)
    })?
    .map_err(value_error)?;
    let c = Columns::new(py);
    c.put("read", shares.iter().map(|s| s.read).collect::<Vec<_>>())?;
    c.put("alone", shares.iter().map(|s| s.alone).collect::<Vec<_>>())?;
    c.put(
        "chosen",
        shares.iter().map(|s| s.chosen).collect::<Vec<_>>(),
    )?;
    Ok(c.into_dict())
}

/// The picks and detections of `rules` (as of [`classify_annotations`]) in
/// traces whose samples are read as they are needed, about `longest` at a
/// time: ``read(trace, first, count, again)`` gets three int64 arrays and one
/// of booleans, whether more of the trace is read soon, and returns the float64
/// array of ``count[i]`` samples from ``first[i]`` on of each ``trace[i]``
/// (``dtype`` is that of the stored ones). A dict of
/// ``network``, ``station``, ``location`` and ``instrument`` (pyarrow strings,
/// as of [`annotate`]), ``rule`` (index), ``start``, ``end``, ``peak`` (ns) and ``peak_value``, in no
/// order, and what [`annotate`] notes.
#[pyfunction]
#[pyo3(signature = (
    network, read, sampling_rate, start, npts, trace_network, trace_station, trace_location,
    trace_channel, dtype, *, rules, longest, recorded=None, component_order, in_samples, model_sampling_rate, norm,
    norm_axes, taper, filter, overlap, blinding, stacking, strict, flexible_horizontal_components,
    zerophase_resample, batch_size
))]
#[allow(clippy::too_many_arguments)]
fn pick<'py>(
    py: Python<'py>,
    network: &PyNetwork,
    read: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    start: &Bound<'py, PyAny>,
    npts: &Bound<'py, PyAny>,
    trace_network: &Bound<'py, PyAny>,
    trace_station: &Bound<'py, PyAny>,
    trace_location: &Bound<'py, PyAny>,
    trace_channel: &Bound<'py, PyAny>,
    dtype: &Bound<'py, PyAny>,
    rules: Vec<(i64, f64, String)>,
    longest: i64,
    recorded: Recorded<'py>,
    component_order: String,
    in_samples: i64,
    model_sampling_rate: f64,
    norm: &str,
    norm_axes: &str,
    taper: bool,
    filter: Option<(f64, f64, i64, bool)>,
    overlap: f64,
    blinding: (i64, i64),
    stacking: &str,
    strict: bool,
    flexible_horizontal_components: bool,
    zerophase_resample: bool,
    batch_size: i64,
) -> PyResult<Bound<'py, PyDict>> {
    let (spec, params) = model(
        (
            component_order,
            in_samples,
            model_sampling_rate,
            norm,
            norm_axes,
            taper,
            filter,
        ),
        (
            overlap,
            blinding,
            stacking,
            strict,
            flexible_horizontal_components,
            zerophase_resample,
            batch_size,
        ),
    )?;
    let rules = class_rules(rules)?;
    let longest = count("longest", longest)?;
    let codes = [trace_network, trace_station, trace_location, trace_channel];
    let (spans, dtypes, ids) = lying(py, sampling_rate, start, npts, codes, dtype)?;
    let recorded = pairs(&recorded, spans.len())?;
    let net = &network.0;
    let mut picker = detach(py, || {
        Picker::new(
            spans, &dtypes, &ids, &recorded, &spec, &params, &rules, net, longest,
        )
    })?
    .map_err(value_error)?;
    while let Some(wanted) = detach(py, || picker.next())?.map_err(value_error)? {
        py.check_signals()?;
        let column =
            |of: fn(&Read) -> usize| -> Vec<i64> { wanted.iter().map(|r| of(r) as i64).collect() };
        let columns = [
            column(|r| r.trace),
            column(|r| r.first),
            column(|r| r.count),
        ]
        .map(|c| c.into_pyarray(py));
        let [trace, first, count] = columns;
        let given = (trace, first, count, picker.again().into_pyarray(py));
        let arrays = array_list::<f64, Ix1>(&read.call1(given)?, "samples")?;
        let samples = (arrays.iter())
            .map(|a| slice(view(a, "samples")?, "samples"))
            .collect::<PyResult<Vec<_>>>()?;
        detach(py, || picker.give(samples))?.map_err(value_error)?;
    }
    let (found, notes) = picker.finish();
    let (text, times, peak_value) = detach_with(py, |u| {
        let text = |f: fn(&TraceId) -> &str| u.text(found.iter().map(|x| f(&ids[x.trace])));
        let col = |f: fn(&classify::Found) -> i64| found.iter().map(f).collect::<Vec<_>>();
        (
            [
                text(|i| &i.network),
                text(|i| &i.station),
                text(|i| &i.location),
                text(TraceId::instrument_code),
            ],
            [
                col(|f| f.rule as i64),
                col(|f| f.start),
                col(|f| f.end),
                col(|f| f.peak),
            ],
            found.iter().map(|f| f.peak_value).collect::<Vec<f32>>(),
        )
    })?;
    let c = Columns::new(py);
    let codes = ["network", "station", "location", "instrument"];
    for (name, column) in codes.into_iter().zip(text) {
        c.put_text(name, column)?;
    }
    for (name, column) in ["rule", "start", "end", "peak"].into_iter().zip(times) {
        c.put(name, column)?;
    }
    c.put("peak_value", peak_value)?;
    put_notes(&c, notes)?;
    Ok(c.into_dict())
}

/// What the pipeline noticed, as columns of a result.
fn put_notes(c: &Columns<'_>, notes: Notes) -> PyResult<()> {
    c.put_value("short_fragments", notes.short_fragments)?;
    // (the channels, and the seconds that are missing of each)
    let missing = (notes.mismatching_records.into_iter())
        .map(|(id, ns)| (id, ns as f64 / 1e9))
        .collect::<Vec<_>>();
    c.put_value("mismatching_records", missing)?;
    c.put_value("became_highpass", notes.became_highpass)?;
    c.put_value("one_sample", notes.one_sample)?;
    c.put_value("both_horizontals", notes.both_horizontals)?;
    Ok(())
}

/// Rules from their (label, threshold, kind).
fn class_rules(rules: Vec<(i64, f64, String)>) -> PyResult<Vec<Rule>> {
    rules
        .into_iter()
        .map(|(label, threshold, kind)| {
            let kind = match kind.as_str() {
                "pick" => Kind::Pick,
                "detection" => Kind::Detection,
                _ => {
                    return Err(value_error(format!(
                        "a rule's kind must be \"pick\" or \"detection\", got {kind:?}"
                    )));
                }
            };
            Ok(Rule {
                label: count("a rule's label", label)?,
                threshold,
                kind,
            })
        })
        .collect()
}

/// The annotations as columns, built without the GIL.
struct AnnotationColumns {
    network: Text,
    station: Text,
    location: Text,
    instrument: Text,
    label: Vec<i64>,
    start: Vec<i64>,
    sampling_rate: Vec<f64>,
    data: Vec<Vec<f32>>,
    notes: Notes,
}

impl AnnotationColumns {
    fn from(u: &Unlocked, out: Annotated, ids: &[TraceId]) -> Self {
        let inst = |f: fn(&TraceId) -> &str| u.text(out.annotations.iter().map(|x| f(&ids[x.id])));
        Self {
            network: inst(|i| &i.network),
            station: inst(|i| &i.station),
            location: inst(|i| &i.location),
            instrument: inst(TraceId::instrument_code),
            label: out.annotations.iter().map(|x| x.label as i64).collect(),
            start: out.annotations.iter().map(|x| x.start).collect(),
            sampling_rate: out.annotations.iter().map(|x| x.sampling_rate).collect(),
            data: out.annotations.into_iter().map(|x| x.data).collect(),
            notes: out.notes,
        }
    }
}

/// Picks and detections of annotation traces (``label``, ``start`` in ns,
/// ``sampling_rate``, float32 ``data``) under `rules`, a list of
/// ``(label, threshold, kind)`` with kind ``"pick"`` or ``"detection"``:
/// a dict of ``trace`` and ``rule`` (indices), ``start``, ``end``, ``peak``
/// (ns) and ``peak_value``.
#[pyfunction]
#[pyo3(signature = (label, start, sampling_rate, data, rules, *, _debug_input_addresses=false))]
fn classify_annotations<'py>(
    py: Python<'py>,
    label: &Bound<'py, PyAny>,
    start: &Bound<'py, PyAny>,
    sampling_rate: &Bound<'py, PyAny>,
    data: &Bound<'py, PyAny>,
    rules: Vec<(i64, f64, String)>,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mut a = Addresses::new(_debug_input_addresses);
    let labels = array_arg::<i64, Ix1>(label, "label")?;
    let starts = array_arg::<i64, Ix1>(start, "start")?;
    let rates = array_arg::<f64, Ix1>(sampling_rate, "sampling_rate")?;
    let arrs: Vec<PyReadonlyArray<'py, f32, Ix1>> = array_list(data, "data")?;
    let (labels, starts, rates) = (
        a.view(&labels, "label")?,
        a.view(&starts, "start")?,
        a.view(&rates, "sampling_rate")?,
    );
    let n = arrs.len();
    for (name, len) in [
        ("label", labels.len()),
        ("start", starts.len()),
        ("sampling_rate", rates.len()),
    ] {
        if len != n {
            return Err(value_error(format!(
                "{name} has {len} values but there are {n} annotations"
            )));
        }
    }
    let views: Vec<_> = arrs
        .iter()
        .enumerate()
        .map(|(i, x)| a.view(x, &format!("data[{i}]")))
        .collect::<PyResult<_>>()?;
    // Contiguous arrays are read in place, whatever their size; strided ones
    // are copied, together at most as many samples as one trace may have.
    let copied = views
        .iter()
        .filter(|v| v.as_slice().is_none())
        .fold(0_usize, |s, v| s.saturating_add(v.len()));
    limit(
        "the samples of strided data, which are copied,",
        copied,
        seis_ml::MAX_SAMPLES,
    )?;
    let labels: Vec<usize> = labels
        .iter()
        .enumerate()
        .map(|(i, &l)| {
            usize::try_from(l).map_err(|_| value_error(format!("label[{i}] must not be negative")))
        })
        .collect::<PyResult<_>>()?;
    let rules = class_rules(rules)?;
    let found = detach(py, || {
        // Strided arrays are copied.
        let data: Vec<Cow<'_, [f32]>> = views
            .iter()
            .map(|v| {
                v.as_slice()
                    .map_or_else(|| Cow::Owned(v.to_vec()), Cow::Borrowed)
            })
            .collect();
        let traces: Vec<classify::Trace<'_>> = data
            .iter()
            .enumerate()
            .map(|(i, d)| classify::Trace {
                label: labels[i],
                start: starts[i],
                sampling_rate: rates[i],
                data: d,
            })
            .collect();
        classify::classify(&traces, &rules).map(|found| {
            let col = |f: fn(&classify::Found) -> i64| found.iter().map(f).collect::<Vec<_>>();
            (
                [
                    col(|f| f.trace as i64),
                    col(|f| f.rule as i64),
                    col(|f| f.start),
                    col(|f| f.end),
                    col(|f| f.peak),
                ],
                found.iter().map(|f| f.peak_value).collect::<Vec<f32>>(),
            )
        })
    })?
    .map_err(value_error)?;
    let ([trace, rule, start, end, peak], peak_value) = found;
    let c = Columns::new(py);
    c.put("trace", trace)?;
    c.put("rule", rule)?;
    c.put("start", start)?;
    c.put("end", end)?;
    c.put("peak", peak)?;
    c.put("peak_value", peak_value)?;
    let d = c.into_dict();
    a.attach(&d)?;
    Ok(d)
}

/// The network's output for windows ``(n, channels, samples)`` (float32),
/// normalised as the model does first: ``(n, classes, samples)``.
#[pyfunction]
#[pyo3(signature = (
    network, windows, *, component_order, norm, norm_axes, taper, _debug_input_addresses=false
))]
#[allow(clippy::too_many_arguments)]
fn predict<'py>(
    py: Python<'py>,
    network: &PyNetwork,
    windows: &Bound<'py, PyAny>,
    component_order: String,
    norm: &str,
    norm_axes: &str,
    taper: bool,
    _debug_input_addresses: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let net = &network.0;
    let spec = model_spec(
        component_order,
        net.samples(),
        1.0,
        norm,
        norm_axes,
        taper,
        None,
    )?;
    let mut a = Addresses::new(_debug_input_addresses);
    let w = array_arg::<f32, Ix3>(windows, "windows")?;
    let w = a.view(&w, "windows")?;
    let (b, c, n) = w.dim();
    if c != net.channels() || n != net.samples() {
        return Err(value_error(format!(
            "windows must be (n, {}, {}), not ({b}, {c}, {n})",
            net.channels(),
            net.samples()
        )));
    }
    limit("the number of windows", b, MAX_ROWS)?;
    // The normalised copy and the prediction are allocated in full.
    let classes = net.classes();
    limit(
        "the samples of windows",
        b.saturating_mul(c.max(classes)).saturating_mul(n),
        seis_ml::MAX_SAMPLES,
    )?;
    let y = detach(py, || {
        use rayon::prelude::*;
        let mut x = Array3::<f32>::zeros((b, c, n));
        x.as_slice_mut()
            .expect("a new array is contiguous")
            .par_chunks_mut(c * n)
            .enumerate()
            .for_each(|(i, row)| {
                let row = ndarray::ArrayViewMut2::from_shape((c, n), row).expect("a window");
                normalise(w.index_axis(ndarray::Axis(0), i), row, &spec);
            });
        run_windows(net, x.view())
    })?
    .map_err(value_error)?;
    let d = PyDict::new(py);
    d.set_item("prediction", y.into_pyarray(py))?;
    a.attach(&d)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyNetwork>()?;
    functions!(m; templates, template_slots, annotate, classify_annotations, pick, predict, shares);
    Ok(())
}
