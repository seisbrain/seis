//! Bindings of the interpolation of patches and of rotation
//! (``seis._seis.waveform``).

use numpy::ndarray::Ix1;
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;
use seis_waveform::resample;

use crate::common::{array_arg, detach, functions, slice, value_error, view};

/// ``data`` (float64, any strides, borrowed) at ``places`` (in its samples
/// from the first one), interpolated with a Lanczos kernel of 20 samples; 0 is
/// taken outside it.
#[pyfunction]
fn lanczos_at<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    places: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let data = array_arg::<f64, Ix1>(data, "data")?;
    let data = slice(view(&data, "data")?, "data")?;
    let places = array_arg::<f64, Ix1>(places, "places")?;
    let places = slice(view(&places, "places")?, "places")?;
    let out = detach(py, || resample::lanczos_at(&data, &places))?.map_err(value_error)?;
    Ok(out.into_pyarray(py))
}

/// North and east as radial and transverse, radial pointing to `direction`
/// (degrees clockwise from north).
#[pyfunction]
fn ne_to_rt(north: f64, east: f64, direction: f64) -> (f64, f64) {
    seis_greens::basis::ne_to_rt(north, east, direction)
}

/// The ``seis._seis.waveform`` module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    functions!(m; lanczos_at, ne_to_rt);
    Ok(())
}
