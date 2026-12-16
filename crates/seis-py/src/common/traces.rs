//! Traces passed as a sequence of 1-D float64 numpy arrays (any lengths)
//! with one sampling rate each: borrowed without a copy when contiguous,
//! strided ones copied (at most [`MAX_ROWS`] samples each).

use std::borrow::Cow;

use numpy::PyReadonlyArray1;
use numpy::ndarray::{ArrayView1, Ix1};
use pyo3::prelude::*;

use super::{Addresses, MAX_ROWS, array_arg, limit, value_error, view};

/// The traces and their rates, borrowed.
pub(crate) struct Traces<'py> {
    pub(crate) arrays: Vec<PyReadonlyArray1<'py, f64>>,
    rates: PyReadonlyArray1<'py, f64>,
}

impl<'py> Traces<'py> {
    /// Read `traces` (a sequence of arrays) and `sampling_rate` (an array
    /// of one rate per trace).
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

/// A sequence of 1-D float64 arrays.
pub(crate) fn arrays<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Vec<PyReadonlyArray1<'py, f64>>> {
    if obj.is_instance_of::<pyo3::types::PyString>() {
        return Err(value_error(format!(
            "{name} must be a sequence of 1-D float64 arrays"
        )));
    }
    let items = obj
        .try_iter()
        .map_err(|_| value_error(format!("{name} must be a sequence of 1-D float64 arrays")))?;
    let mut out = Vec::new();
    for (i, item) in items.enumerate() {
        out.push(array_arg::<f64, Ix1>(&item?, &format!("{name}[{i}]"))?);
    }
    limit(&format!("the number of {name}"), out.len(), MAX_ROWS)?;
    Ok(out)
}

/// Each array's data: borrowed when contiguous, else copied (at most
/// ``MAX_ROWS`` samples, so a broadcast array cannot claim terabytes).
pub(crate) fn slices<'a>(
    arrays: &'a [PyReadonlyArray1<'_, f64>],
    a: &mut Addresses,
    name: &str,
) -> PyResult<Vec<Cow<'a, [f64]>>> {
    arrays
        .iter()
        .enumerate()
        .map(|(i, arr)| {
            let label = format!("{name}[{i}]");
            let v = a.view(arr, &label)?;
            match v.to_slice() {
                Some(s) => Ok(Cow::Borrowed(s)),
                None => {
                    limit(
                        &format!("the samples of strided {label}"),
                        v.len(),
                        MAX_ROWS,
                    )?;
                    Ok(Cow::Owned(v.to_vec()))
                }
            }
        })
        .collect()
}
