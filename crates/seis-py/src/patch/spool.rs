//! The class under `seis.Spool`.

use std::collections::HashMap;
use std::path::PathBuf;

use dasrust::{Error, LabelKind, Patch, Spool};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::join::joined;
use super::lanes::codes;
use super::values::{self, raised, unknown};
use super::write::PyWriter;
use super::{PyPatch, named, size_engine};
use crate::common::{detach_serial, value_error};

/// What dasrust advises where patches that follow one another differ in an
/// attr, though it has no such argument yet, and what can be done.
const CONFLICT: &str = "Consider using the `conflict` argument to loosen this restriction.";
const SETTLE: &str = "Select the patches that agree, or clear the attr in all of them first: \
                      patch.update_attrs(name=None).";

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

    /// The patches of these files, one for each recording without a gap,
    /// their data read when they are taken.
    #[staticmethod]
    fn read(py: Python<'_>, paths: Vec<PathBuf>) -> PyResult<PySpool> {
        size_engine();
        let read = || {
            let patches = paths.iter().map(|path| joined(dasrust::read(path)?));
            let patches = patches.collect::<Result<Vec<_>, _>>().map_err(raised)?;
            Spool::new(patches.concat()).map_err(|error| {
                // which file it is (a patch may have a step that no spool holds)
                let mut files = paths.iter().zip(patches);
                let refused = files.find_map(|(path, p)| Some((path, Spool::new(p).err()?)));
                refused.map_or_else(
                    || raised(error),
                    |(path, e)| unknown(format!("{} was not read: {e}.", path.display())),
                )
            })
        };
        Ok(PySpool(detach_serial(py, |_| read())?))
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

    fn write(&self, py: Python<'_>, path: PathBuf, writer: &PyWriter) -> PyResult<()> {
        let written = detach_serial(py, |_| writer.spool(&self.0, &path));
        let one = "file_format: a SAC file holds one channel; write each patch to a folder of \
                   its own, as patch.write(\"folder\", \"SAC\")";
        written.ok_or_else(|| value_error(one))?.map_err(raised)
    }

    /// Patches of one dtype that follow one another along `dim` joined;
    /// along time, those of the same channels by their codes, which dasrust
    /// would take for overlapping pieces of one recording (dasrust #41).
    /// What cannot be joined is refused here, not when it is taken.
    fn merge(&self, py: Python<'_>, dim: &str) -> PyResult<PySpool> {
        let merge = || {
            let mut alike: Vec<Vec<Patch>> = vec![];
            let mut groups = HashMap::new();
            for patch in self.0.iter() {
                let patch = patch?;
                if patch.shape().contains(&0) {
                    continue;
                }
                let named = (dim == "time").then(|| codes(&patch).ok()).flatten();
                let named = named.filter(|codes| codes.iter().flatten().any(|c| !c.is_empty()));
                // (nor does the engine convert dtypes)
                let group = groups.entry((patch.dtype().name(), named));
                let group = *group.or_insert_with(|| {
                    alike.push(vec![]);
                    alike.len() - 1
                });
                alike[group].push(patch);
            }
            let mut joined = vec![];
            for patches in alike {
                let merged = Spool::new(patches)?.merge(dim)?;
                joined.extend(merged.iter().collect::<Result<Vec<_>, _>>()?);
            }
            Spool::new(joined)
        };
        Ok(PySpool(detach_serial(py, |_| merge()).map_err(
            |error| match &error {
                Error::Core(e) => value_error(e.message().replace(CONFLICT, SETTLE)),
                _ => raised(error),
            },
        )?))
    }
}
