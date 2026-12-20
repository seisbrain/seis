//! The class under `seis.Spool`.

use std::path::PathBuf;

use dasrust::{Error, LabelKind, Merge, Patch, Spool};
use pyo3::exceptions::PyBaseException;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::join::{by_channel, by_dtype};
use super::process::PyStep;
use super::values::{self, raised, unknown};
use super::write::PyWriter;
use super::{PyPatch, blank, engine, named, refusal, size_engine};
use crate::common::{detach_serial, value_error};

/// What dasrust advises where patches that follow one another differ in an
/// attr, an argument that `chunk` has not, and what can be done.
const CONFLICT: &str = "Consider using the `conflict` argument to loosen this restriction.";
const SETTLE: &str = "Select the patches that agree, or clear the attr in all of them first: \
                      patch.update_attrs(name=None).";

/// The most intervals a sample is moved by where patches join in time.
const MOVED: f64 = 1.0;

/// Patches in order, read from files as they are taken.
#[pyclass(frozen, name = "Spool", module = "seis._seis.patch")]
pub(super) struct PySpool(pub(super) Spool);

impl PySpool {
    fn of(patches: Vec<Patch>) -> PyResult<PySpool> {
        Ok(PySpool(Spool::new(patches).map_err(raised)?))
    }

    fn patches(&self, py: Python<'_>) -> PyResult<Vec<Patch>> {
        let get = || self.0.iter().collect::<Result<Vec<_>, _>>();
        detach_serial(py, |_| get()).map_err(raised)
    }
}

/// The patches, or the first that was refused, by its place.
fn first_refused(made: Vec<Result<Patch, Error>>) -> Result<Vec<Patch>, (usize, Error)> {
    let placed = made.into_iter().enumerate();
    placed
        .map(|(k, made)| made.map_err(|error| (k, error)))
        .collect()
}

/// An exception of one patch of a spool, which it names.
#[pyfunction]
pub(super) fn of_patch(k: usize, why: &Bound<'_, PyBaseException>) -> PyErr {
    PyErr::from_type(why.get_type(), format!("patch {k}: {why}"))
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
            let patches = paths.iter().map(dasrust::read);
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

    /// The dimensions that some patch has.
    #[getter]
    fn dims(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let mut dims: Vec<String> = vec![];
        for dim in self.patches(py)?.iter().flat_map(|patch| patch.dims()) {
            if !dims.contains(dim) {
                dims.push(dim.clone());
            }
        }
        Ok(dims)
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
        if self.0.is_empty().map_err(raised)? {
            return PySpool::of(vec![]); // (as DASCore it would miss the names, dasrust #66)
        }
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
            let names: Vec<String> = queries.keys().extract()?;
            let refuse = |error| match self.patches(py) {
                Ok(patches) => (patches.iter())
                    .find_map(|patch| blank(patch, &names))
                    .map_or(error, value_error),
                Err(_) => error,
            };
            let queries = values::spool_queries(queries, kind_of).map_err(refuse)?;
            let out = detach_serial(py, |_| self.0.select(&named(&queries)));
            return Ok(PySpool(out.map_err(|error| refuse(raised(error)))?));
        };
        Ok(PySpool(out.map_err(raised)?))
    }

    /// The spool of what a processing step makes of each patch, several at
    /// once on the engine's threads. Of patches it refuses, or whose result
    /// no spool holds (a step of many digits), the first is named.
    fn run(&self, py: Python<'_>, step: &PyStep) -> PyResult<PySpool> {
        let patches = self.patches(py)?;
        let run = || {
            let made = first_refused(engine::each(&patches, |patch| step.run(patch)))?;
            Spool::new(made.iter().cloned()).map_err(|error| {
                let alone = |patch: &Patch| Spool::new([patch.clone()]).is_err();
                (made.iter().position(alone).unwrap_or_default(), error)
            })
        };
        let spool = detach_serial(py, |_| run())
            .map_err(|(k, error)| of_patch(k, refusal(&patches[k], error).value(py)))?;
        Ok(PySpool(spool))
    }

    fn write(&self, py: Python<'_>, path: PathBuf, writer: &PyWriter) -> PyResult<()> {
        let written = detach_serial(py, |_| writer.spool(&self.0, &path));
        let one = "file_format: a SAC file holds one channel";
        written.ok_or_else(|| value_error(one))?.map_err(raised)
    }

    /// The spool with every patch read or computed, several at once.
    fn load(&self, py: Python<'_>) -> PyResult<PySpool> {
        let patches = self.patches(py)?;
        let load = || {
            let held = engine::each(&patches, |patch| patch.load());
            first_refused(held)
        };
        let held = detach_serial(py, |_| load());
        let held = held.map_err(|(k, error)| of_patch(k, raised(error).value(py)))?;
        PySpool::of(held)
    }

    /// Patches, by their places, each to the files given
    /// (`PyWriter::files`), several at once: for each None, or the
    /// exception that left it out.
    fn write_each(
        &self,
        py: Python<'_>,
        jobs: Vec<(usize, Vec<PathBuf>)>,
        writer: &PyWriter,
    ) -> PyResult<Vec<Option<PyErr>>> {
        let write = |(k, paths): &(usize, Vec<PathBuf>)| writer.files(self.0.get(*k), paths);
        let written = detach_serial(py, |_| {
            let written = engine::each(&jobs, write);
            crate::give_back_memory();
            written
        });
        written.into_iter().collect()
    }

    /// Patches of one dtype that follow one another along `dim` joined;
    /// along time channel by channel, as dasrust would take the records of
    /// several stations for overlapping pieces of one recording (dasrust
    /// #41). What cannot be joined is refused here, not when it is taken.
    fn merge(&self, py: Python<'_>, dim: &str) -> PyResult<PySpool> {
        let merge = || {
            let patches = self.0.iter().collect::<Result<Vec<_>, _>>()?;
            let without = |patch: &Patch| !patch.dims().iter().any(|held| held == dim);
            if let Some(k) = patches.iter().position(without) {
                let dims = patches[k].dims().join(", ");
                let why = format!("{dim}: patch {k} has no such dimension, only {dims}");
                return Err(engine::refused(why));
            }
            let (groups, options) = match dim {
                // (dasrust alone joins steps up to 5 % apart)
                "time" => (by_channel(patches)?, Merge::default().max_drift(MOVED)),
                _ => (by_dtype(patches), Merge::default()),
            };
            let mut joined = vec![];
            for patches in groups {
                let merged = Spool::new(patches)?.merge_with(dim, &options)?;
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
