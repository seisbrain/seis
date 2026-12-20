//! The class under `seis.Spool`.

use std::path::PathBuf;

use dasrust::{Backend, Error, LabelKind, Patch, Spool};
use pyo3::exceptions::PyBaseException;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::join::{by_channel, by_dtype, merged};
use super::process::PyStep;
use super::values::{self, raised, retold, unknown};
use super::write::PyWriter;
use super::{PyPatch, backend_in, backend_name, blank, engine, named, refusal, size_engine};
use crate::common::{detach_serial, value_error};

/// What dasrust advises where patches that follow one another differ in an
/// attr, though it has no such argument yet, and what can be done.
const CONFLICT: &str = "Consider using the `conflict` argument to loosen this restriction.";
const SETTLE: &str = "Select the patches that agree, or clear the attr in all of them first: \
                      patch.update_attrs(name=None).";

/// Patches in order, read from files as they are taken. A backend is always
/// set: the lazy one, unless the caller chose another.
#[pyclass(frozen, name = "Spool", module = "seis._seis.patch")]
pub(super) struct PySpool {
    spool: Spool,
    /// Of the files of a directory, none of which is opened before its patch
    /// is taken: the steps that each patch takes then. None of patches.
    steps: Option<Vec<PyStep>>,
}

impl PySpool {
    /// A spool of patches.
    fn held(spool: Spool, backend: Backend) -> PySpool {
        let spool = spool.set_backend(backend);
        PySpool { spool, steps: None }
    }

    fn on(&self) -> Backend {
        self.spool.backend().expect("a spool's backend is set")
    }

    /// A spool of other patches, on the backend of this one.
    fn of(&self, patches: Vec<Patch>) -> PyResult<PySpool> {
        let spool = Spool::new(patches).map_err(raised)?;
        Ok(PySpool::held(spool, self.on()))
    }

    /// This patch, after the steps that waited for it.
    fn stepped(&self, patch: Patch) -> PyResult<Patch> {
        (self.steps.iter().flatten()).try_fold(patch, |patch, step| {
            step.run(&patch).map_err(|error| refusal(&patch, error))
        })
    }

    /// The patch at `k`.
    fn member(&self, k: usize) -> PyResult<Patch> {
        let patch = self.spool.get(k).map_err(raised)?;
        self.stepped(patch).map_err(|error| at(k, error))
    }

    /// Every patch. It opens the files of a directory, several at once.
    pub(super) fn patches(&self) -> PyResult<Vec<Patch>> {
        let all: Vec<usize> = (0..self.spool.len().map_err(raised)?).collect();
        let patches = engine::each(&all, |&k| self.member(k));
        patches.into_iter().collect()
    }

    /// The patches that tell what a call can be refused for: of a directory
    /// the first, as the others are not opened for it.
    fn seen(&self) -> PyResult<Vec<Patch>> {
        match self.steps {
            Some(_) if self.spool.is_empty().map_err(raised)? => Ok(vec![]),
            Some(_) => Ok(vec![self.member(0)?]),
            None => self.patches(),
        }
    }

    /// The spool where no step waits for a patch to be taken.
    fn taken(&self) -> PyResult<Spool> {
        match self.steps.iter().flatten().next() {
            Some(_) => Ok(self.of(self.patches()?)?.spool),
            None => Ok(self.spool.clone()),
        }
    }
}

/// The patches, or what the first that was refused raises, which names it.
fn first_refused(
    made: Vec<Result<Patch, Error>>,
    raised: impl Fn(usize, Error) -> PyErr,
) -> PyResult<Vec<Patch>> {
    let placed = made.into_iter().enumerate();
    placed
        .map(|(k, made)| made.map_err(|error| at(k, raised(k, error))))
        .collect()
}

/// What the patch at `k` raises, which names it.
fn at(k: usize, why: PyErr) -> PyErr {
    retold(why, |why| format!("patch {k}: {why}"))
}

/// An exception of one patch of a spool, which it names.
#[pyfunction]
pub(super) fn of_patch(k: usize, why: Bound<'_, PyBaseException>) -> PyErr {
    at(k, PyErr::from_value(why.into_any()))
}

#[pymethods]
impl PySpool {
    #[staticmethod]
    fn make(patches: Vec<PyRef<'_, PyPatch>>) -> PyResult<PySpool> {
        let patches = patches.iter().map(|p| p.patch.clone());
        let spool = Spool::new(patches).map_err(raised)?;
        Ok(PySpool::held(spool, Backend::Lazy))
    }

    #[getter]
    fn backend(&self) -> &'static str {
        backend_name(self.on())
    }

    fn set_backend(&self, backend: &str) -> PyResult<PySpool> {
        Ok(PySpool {
            spool: self.spool.set_backend(backend_in(backend)?),
            steps: self.steps.clone(),
        })
    }

    /// A spool of these patches, on the backend of this one.
    fn holding(&self, patches: Vec<PyRef<'_, PyPatch>>) -> PyResult<PySpool> {
        self.of(patches.iter().map(|p| p.patch.clone()).collect())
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
        let spool = detach_serial(py, |_| read())?;
        Ok(PySpool::held(spool, Backend::Lazy))
    }

    /// The patches of the files under a directory, as its index has them,
    /// which is made where there is none.
    #[staticmethod]
    fn open(py: Python<'_>, directory: PathBuf) -> PyResult<PySpool> {
        size_engine();
        let spool = detach_serial(py, |_| Spool::open(directory)).map_err(raised)?;
        Ok(PySpool {
            spool: spool.set_backend(Backend::Lazy),
            steps: Some(vec![]),
        })
    }

    /// The spool with the index of its directory brought up to date.
    fn update(&self, py: Python<'_>) -> PyResult<PySpool> {
        if self.steps.iter().flatten().next().is_some() {
            let why = "update: the spool has processing steps; update the spool of the directory \
                       and process it then";
            return Err(value_error(why));
        }
        let spool = detach_serial(py, |_| self.spool.update()).map_err(raised)?;
        Ok(PySpool {
            spool,
            steps: self.steps.clone(),
        })
    }

    /// The files of which the spool has no patch, and why, where its index
    /// was made or changed for it.
    fn left_out(&self, py: Python<'_>) -> PyResult<Vec<(PathBuf, String)>> {
        if self.spool.scanned() == 0 {
            return Ok(vec![]);
        }
        let skipped = detach_serial(py, |_| self.spool.skipped()).map_err(raised)?;
        Ok(skipped.into_iter().map(|s| (s.path, s.why)).collect())
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        detach_serial(py, |_| self.spool.len()).map_err(raised)
    }

    /// The dimensions that some patch has, or the first of a directory.
    #[getter]
    fn dims(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let mut dims: Vec<String> = vec![];
        let seen = detach_serial(py, |_| self.seen())?;
        for dim in seen.iter().flat_map(|patch| patch.dims()) {
            if !dims.contains(dim) {
                dims.push(dim.clone());
            }
        }
        Ok(dims)
    }

    /// The patch at `index`, from 0.
    fn get(&self, py: Python<'_>, index: usize) -> PyResult<PyPatch> {
        Ok(detach_serial(py, |_| self.member(index))?.into())
    }

    /// The spool of the patches at these indices.
    fn take(&self, py: Python<'_>, indices: Vec<usize>) -> PyResult<PySpool> {
        let get = || -> PyResult<Vec<Patch>> { indices.iter().map(|&k| self.member(k)).collect() };
        self.of(detach_serial(py, |_| get())?)
    }

    #[pyo3(signature = (queries, samples))]
    fn select(
        &self,
        py: Python<'_>,
        queries: &Bound<'_, PyDict>,
        samples: bool,
    ) -> PyResult<PySpool> {
        if self.spool.is_empty().map_err(raised)? {
            return self.of(vec![]); // (as DASCore it would miss the names, dasrust #66)
        }
        let spool = detach_serial(py, |_| self.taken())?;
        let out = if samples {
            let queries = values::sample_queries(queries)?;
            detach_serial(py, |_| spool.iselect(&named(&queries))).map_err(raised)?
        } else {
            // a number on times is a time, so the kind of labels a name
            // holds is read off the first patch that has the coordinate
            let kind_of = |name: &str| -> Option<LabelKind> {
                detach_serial(py, |_| {
                    (0..spool.len().ok()?)
                        .filter_map(|k| spool.get(k).ok())
                        .find_map(|patch| Some(patch.coordinate(name).ok()?.kind()))
                })
            };
            let names: Vec<String> = queries.keys().extract()?;
            let refuse = |error| match detach_serial(py, |_| self.seen()) {
                Ok(patches) => (patches.iter())
                    .find_map(|patch| blank(patch, &names))
                    .map_or(error, value_error),
                Err(_) => error,
            };
            let queries = values::spool_queries(queries, kind_of).map_err(refuse)?;
            let out = detach_serial(py, |_| spool.select(&named(&queries)));
            out.map_err(|error| refuse(raised(error)))?
        };
        // (still of the directory, where no step was taken for it)
        let steps = self.steps.clone().filter(Vec::is_empty);
        Ok(PySpool { spool: out, steps })
    }

    /// The spool of what a processing step makes of each patch: on the lazy
    /// backend the steps wait, else they run, several at once on the engine's
    /// threads. Of patches it refuses, or whose result no spool holds (a step
    /// of many digits), the first is named. The files of a directory are not
    /// opened for it, but the first.
    fn run(&self, py: Python<'_>, step: &PyStep) -> PyResult<PySpool> {
        if let (Some(steps), Backend::Lazy) = (&self.steps, self.on()) {
            let steps = steps.iter().chain([step]).cloned().collect();
            let out = PySpool {
                spool: self.spool.clone(),
                steps: Some(steps),
            };
            detach_serial(py, |_| out.seen())?;
            return Ok(out);
        }
        let run = || {
            let patches = self.patches()?;
            let made = engine::each(&patches, |patch| step.run(patch));
            let made = first_refused(made, |k, error| refusal(&patches[k], error))?;
            Spool::new(made.iter().cloned()).map_err(|error| {
                let alone = |patch: &Patch| Spool::new([patch.clone()]).is_err();
                let k = made.iter().position(alone).unwrap_or_default();
                at(k, refusal(&patches[k], error))
            })
        };
        Ok(PySpool::held(detach_serial(py, |_| run())?, self.on()))
    }

    fn write(&self, py: Python<'_>, path: PathBuf, writer: &PyWriter) -> PyResult<()> {
        let spool = detach_serial(py, |_| self.taken())?;
        let written = detach_serial(py, |_| writer.spool(&spool, &path));
        let one = "file_format: a SAC file holds one channel";
        written.ok_or_else(|| value_error(one))?.map_err(raised)
    }

    /// The spool with every patch read or computed, several at once.
    fn load(&self, py: Python<'_>) -> PyResult<PySpool> {
        let load = || {
            let patches = self.patches()?;
            let held = engine::each(&patches, |patch| patch.load());
            first_refused(held, |_, error| raised(error))
        };
        self.of(detach_serial(py, |_| load())?)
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
        let write = |(k, paths): &(usize, Vec<PathBuf>)| {
            let patch = self.spool.get(*k).map_err(raised);
            writer.files(patch.and_then(|patch| self.stepped(patch)), paths)
        };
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
        let refuse = |error: Error| match &error {
            Error::Core(e) => value_error(e.message().replace(CONFLICT, SETTLE)),
            _ => raised(error),
        };
        let merge = || {
            if let Some(k) = self.seen()?.iter().position(Patch::is_pending) {
                return Err(value_error(format!(
                    "chunk: patch {k} waits for a processing step, which the join would change; \
                     chunk the spool first and process it then, or load() it"
                )));
            }
            let patches = self.patches()?;
            let without = |patch: &Patch| !patch.dims().iter().any(|held| held == dim);
            if let Some(k) = patches.iter().position(without) {
                let dims = patches[k].dims().join(", ");
                let why = format!("{dim}: patch {k} has no such dimension, only {dims}");
                return Err(value_error(why));
            }
            let groups = match dim {
                "time" => by_channel(patches).map_err(refuse)?,
                _ => by_dtype(patches),
            };
            self.of(merged(groups, dim).map_err(refuse)?)
        };
        detach_serial(py, |_| merge())
    }
}
