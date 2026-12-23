//! Traces passed as a 2-D float64 numpy array, one in each row, or as a
//! sequence of 1-D ones (any lengths), with one sampling rate each: borrowed
//! without a copy when contiguous, strided ones copied (at most
//! [`MAX_ROWS`] samples each).

use std::borrow::Cow;

use numpy::ndarray::{ArrayView1, Axis, Ix1, Ix2};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::prelude::*;

use super::{Addresses, MAX_ROWS, array_arg, limit, slice, value_error, view};

/// The arrays that hold some traces.
pub(crate) enum Arrays<'py> {
    /// One in each row.
    Rows(PyReadonlyArray2<'py, f64>),
    Each(Vec<PyReadonlyArray1<'py, f64>>),
}

impl Arrays<'_> {
    /// The number of traces.
    pub(crate) fn len(&self) -> usize {
        match self {
            Arrays::Rows(rows) => rows.shape()[0],
            Arrays::Each(arrays) => arrays.len(),
        }
    }
}

/// The traces and their rates, borrowed.
pub(crate) struct Traces<'py> {
    pub(crate) arrays: Arrays<'py>,
    rates: PyReadonlyArray1<'py, f64>,
}

impl<'py> Traces<'py> {
    /// Read `traces` ([`arrays`]) and `sampling_rate` (an array of one rate
    /// per trace).
    pub(crate) fn new(
        traces: &Bound<'py, PyAny>,
        sampling_rate: &Bound<'py, PyAny>,
        name: &str,
    ) -> PyResult<Self> {
        let arrays = arrays(traces, name)?;
        let rates = array_arg::<f64, Ix1>(sampling_rate, "sampling_rate")?;
        let n = view(&rates, "sampling_rate")?.len();
        if n != arrays.len() {
            return Err(value_error(format!(
                "sampling_rate has {n} values but there are {} traces",
                arrays.len()
            )));
        }
        Ok(Self { arrays, rates })
    }

    /// The rates (borrowed, one per trace), recording their address as
    /// ``sampling_rate``.
    pub(crate) fn rates(&self, a: &mut Addresses) -> PyResult<ArrayView1<'_, f64>> {
        a.view(&self.rates, "sampling_rate")
    }

    /// The data of each trace (borrowed when contiguous), recording their
    /// addresses as ``<name>[i]``.
    pub(crate) fn data(&self, a: &mut Addresses, name: &str) -> PyResult<Vec<Cow<'_, [f64]>>> {
        slices(&self.arrays, a, name)
    }
}

/// The traces of a 2-D float64 array (its rows) or of a sequence of 1-D
/// ones.
pub(crate) fn arrays<'py>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Arrays<'py>> {
    let refuse = || value_error(format!("{name}: must be a sequence of 1-D float64 arrays"));
    let count = format!("the number of {name}");
    if obj.is_instance_of::<pyo3::types::PyString>() {
        return Err(refuse());
    }
    if let Ok(array) = obj.cast::<PyUntypedArray>()
        && array.ndim() == 2
    {
        limit(&count, array.shape()[0], MAX_ROWS)?;
        return Ok(Arrays::Rows(array_arg::<f64, Ix2>(obj, name)?));
    }
    let mut out = Vec::new();
    for (i, item) in obj.try_iter().map_err(|_| refuse())?.enumerate() {
        out.push(array_arg::<f64, Ix1>(&item?, &format!("{name}[{i}]"))?);
    }
    limit(&count, out.len(), MAX_ROWS)?;
    Ok(Arrays::Each(out))
}

/// Each trace's data as a [`slice`], whose address is recorded.
pub(crate) fn slices<'a>(
    arrays: &'a Arrays<'_>,
    a: &mut Addresses,
    name: &str,
) -> PyResult<Vec<Cow<'a, [f64]>>> {
    let label = |i: usize| format!("{name}[{i}]");
    let views: Vec<_> = match arrays {
        Arrays::Rows(rows) => {
            let rows = view(rows, name)?;
            let row = |i| rows.index_axis_move(Axis(0), i);
            (0..rows.nrows()).map(row).collect()
        }
        Arrays::Each(arrays) => (arrays.iter().enumerate())
            .map(|(i, array)| view(array, &label(i)))
            .collect::<PyResult<_>>()?,
    };
    (views.into_iter().enumerate())
        .map(|(i, view)| {
            let samples = slice(view, &label(i))?;
            a.record(&label(i), samples.as_ptr());
            Ok(samples)
        })
        .collect()
}
