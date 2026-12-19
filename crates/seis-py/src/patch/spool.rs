//! The class under `seis.Spool`.

use std::path::PathBuf;

use dasrust::{LabelKind, Patch, Spool};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::values::{self, raised};
use super::{PyPatch, named, size_engine};
use crate::common::detach_serial;

/// Patches in order, read from files as they are taken.
#[pyclass(frozen, name = "Spool", module = "seis._seis.patch")]
pub(super) struct PySpool(pub(super) Spool);

impl PySpool {
    fn of(patches: Vec<Patch>) -> PyResult<PySpool> {
        Ok(PySpool(Spool::new(patches).map_err(raised)?))
    }
}

#[pymethods]
impl PySpool {
    #[staticmethod]
    fn make(patches: Vec<PyRef<'_, PyPatch>>) -> PyResult<PySpool> {
        PySpool::of(patches.iter().map(|p| p.patch.clone()).collect())
    }

    /// The patches of these files, their data read when they are taken.
    #[staticmethod]
    fn read(py: Python<'_>, paths: Vec<PathBuf>) -> PyResult<PySpool> {
        size_engine();
        let read = || {
            let patches = paths.iter().map(dasrust::read);
            patches.collect::<Result<Vec<_>, _>>()
        };
        let patches = detach_serial(py, |_| read()).map_err(raised)?;
        PySpool::of(patches.concat())
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        detach_serial(py, |_| self.0.len()).map_err(raised)
    }

    /// The patch at `index`, from 0.
    fn get(&self, py: Python<'_>, index: usize) -> PyResult<PyPatch> {
        let patch = detach_serial(py, |_| self.0.get(index)).map_err(raised)?;
        Ok(patch.into())
    }

    /// The spool of the patches at these indices.
    fn take(&self, py: Python<'_>, indices: Vec<usize>) -> PyResult<PySpool> {
        let get = || {
            indices
                .iter()
                .map(|&k| self.0.get(k))
                .collect::<Result<Vec<_>, _>>()
        };
        PySpool::of(detach_serial(py, |_| get()).map_err(raised)?)
    }

    #[pyo3(signature = (queries, samples))]
    fn select(
        &self,
        py: Python<'_>,
        queries: &Bound<'_, PyDict>,
        samples: bool,
    ) -> PyResult<PySpool> {
        let out = if samples {
            let queries = values::sample_queries(queries)?;
            detach_serial(py, |_| self.0.iselect(&named(&queries)))
        } else {
            // a number on times is a time, so the kind of labels a name
            // holds is read off the first patch that has the coordinate
            let kind_of = |name: &str| -> Option<LabelKind> {
                detach_serial(py, |_| {
                    (0..self.0.len().ok()?)
                        .filter_map(|k| self.0.get(k).ok())
                        .find_map(|patch| Some(patch.coordinate(name).ok()?.kind()))
                })
            };
            let queries = values::spool_queries(queries, kind_of)?;
            detach_serial(py, |_| self.0.select(&named(&queries)))
        };
        Ok(PySpool(out.map_err(raised)?))
    }

    /// Patches that follow one another along `dim` joined.
    fn merge(&self, py: Python<'_>, dim: &str) -> PyResult<PySpool> {
        let merged = detach_serial(py, |_| self.0.merge(dim)).map_err(raised)?;
        Ok(PySpool(merged))
    }
}
