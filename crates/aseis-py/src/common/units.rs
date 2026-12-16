//! The unit boundary between aseis's Python API and the program crates.
//!
//! aseis's Python API is in SI base units (metres, m/s); the program crates
//! keep the original programs' kilometres internally. Every binding converts
//! at its boundary with these two functions: scalars as they are read or
//! written, arrays element by element as the binding reads them or fills its
//! outputs, so numpy inputs and outputs stay zero-copy. Dividing by 1000
//! (not multiplying by 0.001) keeps whole-metre values exact in km where
//! the decimal value is (8386 m is the nearest double to 8.386 km).

use pyo3::prelude::*;

use super::settings::Setting;

/// Metres per kilometre.
pub(crate) const M_PER_KM: f64 = 1000.0;

/// Kilometres of `m` metres (also km/s of m/s).
#[inline]
pub(crate) fn km(m: f64) -> f64 {
    m / M_PER_KM
}

/// Metres of `km` kilometres (also m/s of km/s).
#[inline]
pub(crate) fn m(km: f64) -> f64 {
    km * M_PER_KM
}

/// A length (or speed) setting of [`super::settings!`] (``name as Metres``):
/// metres in Python, kilometres in the crate's field.
pub(crate) struct Metres(f64);

impl From<f64> for Metres {
    fn from(km: f64) -> Self {
        Self(m(km))
    }
}

impl From<Metres> for f64 {
    fn from(v: Metres) -> Self {
        km(v.0)
    }
}

impl Setting for Metres {
    fn get(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Self> {
        f64::get(value, name).map(Self)
    }
    fn put<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.put(py)
    }
}

/// The values (km) of an output the binding fills, converted in place to
/// metres before they move into numpy.
pub(crate) fn to_m(values: &mut [f64]) {
    for v in values {
        *v = m(*v);
    }
}

/// The values (m) of a borrowed input, read element by element into a new
/// array of km for the crate.
pub(crate) fn km_array<D: ndarray::Dimension>(
    values: ndarray::ArrayView<'_, f64, D>,
) -> ndarray::Array<f64, D> {
    values.mapv(km)
}

/// `values` (m or m/s) in km or km/s, as a Rust-owned copy for a crate that
/// takes array views; ``ValueError`` before anything is allocated when
/// there are more than `max` (`what`, e.g. a broadcast array of 10^10
/// elements).
pub(crate) fn km_bounded(
    what: &str,
    values: ndarray::ArrayView1<'_, f64>,
    max: usize,
) -> PyResult<ndarray::Array1<f64>> {
    super::limit(what, values.len(), max)?;
    Ok(km_array(values))
}
