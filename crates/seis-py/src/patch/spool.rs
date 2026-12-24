//! The class under `seis.Spool`.

use std::path::PathBuf;

use dasrust::{Backend, Concatenate, Conflict, Error, Kind, LabelKind, Merge, Patch, Spool};
use pyo3::exceptions::PyBaseException;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::join::{by_channel, by_dtype, no_overlap};
use super::process::{PyStep, amount, choice, count};
use super::values::{self, raised, retold};
use super::write::{PyWriter, unwritten};
use super::{PyPatch, backend_in, backend_name, blank, engine, named, refusal, size_engine};
use crate::common::{detach_serial, value_error};

/// What `chunk` does with an attr that the parts differ in.
const CONFLICTS: [(&str, Conflict); 3] = [
    ("raise", Conflict::Raise),
    ("drop", Conflict::Drop),
    ("keep_first", Conflict::KeepFirst),
];

/// The most intervals a sample is moved by where patches join in time, whose
/// clocks drift. (Along other dimensions dasrust's bound is a fifth of a step.)
const MOVED: f64 = 1.0;

/// What a spool is of, which `update()` goes by.
#[derive(Clone)]
enum Of {
    /// Every patch of a directory.
    Directory(PathBuf),
    /// What was selected from or made of those.
    Part(PathBuf),
    /// Files or patches that were given.
    Given,
}

/// Patches in order, read from files as they are used. A backend is always
/// set: the lazy one, unless the caller chose another.
#[pyclass(frozen, name = "Spool", module = "seis._seis.patch")]
pub(super) struct PySpool(Spool, Of);

impl PySpool {
    fn on(&self) -> Backend {
        self.0.backend().expect("a spool's backend is set")
    }

    /// What was made of this spool, on its backend.
    fn made(&self, spool: &Spool) -> PySpool {
        let of = match &self.1 {
            Of::Given => Of::Given,
            Of::Directory(root) | Of::Part(root) => Of::Part(root.clone()),
        };
        PySpool(spool.set_backend(self.on()), of)
    }

    /// A spool of other patches, on the backend of this one.
    fn of(&self, patches: Vec<Patch>) -> PyResult<PySpool> {
        Ok(self.made(&Spool::new(patches).map_err(raised)?))
    }

    /// The patch at `k`.
    fn member(&self, k: usize) -> PyResult<Patch> {
        self.0.get(k).map_err(|error| at(k, raised(error)))
    }

    /// Every patch. Those of a directory are made from its index.
    pub(super) fn patches(&self) -> PyResult<Vec<Patch>> {
        (0..self.0.len().map_err(raised)?)
            .map(|k| self.member(k))
            .collect()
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

/// Whether a processing step waits to be done on a patch. A selection or a
/// join that waits takes samples as they are.
fn processed(patch: &Patch) -> bool {
    let taken = ["select", "transpose", "merge"];
    let steps = patch.pending_steps();
    steps.iter().any(|step| !taken.contains(&&step[..]))
}

/// What the patch at `k` raises, which names it, once.
fn at(k: usize, why: PyErr) -> PyErr {
    let named = format!("patch {k}: ");
    retold(why, |why| match why.starts_with(&named) {
        true => why,
        false => format!("{named}{why}"),
    })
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
        Ok(PySpool(spool.set_backend(Backend::Lazy), Of::Given))
    }

    #[getter]
    fn backend(&self) -> &'static str {
        backend_name(self.on())
    }

    fn set_backend(&self, backend: &str) -> PyResult<PySpool> {
        Ok(PySpool(
            self.0.set_backend(backend_in(backend)?),
            self.1.clone(),
        ))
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
        let spool = detach_serial(py, |_| Spool::read(paths)).map_err(raised)?;
        Ok(PySpool(spool.set_backend(Backend::Lazy), Of::Given))
    }

    /// The patches of the files under a directory (an absolute path), as its
    /// index has them, which is made where there is none, else brought up to
    /// date.
    #[staticmethod]
    fn open(py: Python<'_>, directory: PathBuf) -> PyResult<PySpool> {
        size_engine();
        let root = directory.clone();
        let opened = || match Spool::open(directory)? {
            made if made.scanned() > 0 => Ok(made),
            held => held.update(),
        };
        let spool = detach_serial(py, |_| opened()).map_err(raised)?;
        Ok(PySpool(
            spool.set_backend(Backend::Lazy),
            Of::Directory(root),
        ))
    }

    /// The directory whose files the patches are of or made of, or None.
    #[getter]
    fn root(&self) -> Option<PathBuf> {
        match &self.1 {
            Of::Given => None,
            Of::Directory(root) | Of::Part(root) => Some(root.clone()),
        }
    }

    /// The spool with the index of its directory brought up to date.
    fn update(&self, py: Python<'_>) -> PyResult<PySpool> {
        let spool = match &self.1 {
            Of::Directory(_) => detach_serial(py, |_| self.0.update()).map_err(raised)?,
            Of::Given => self.0.clone(),
            Of::Part(_) => {
                return Err(value_error(
                    "update: the spool was selected from that of a directory or processed; \
                     update that of the directory and make this one of it again",
                ));
            }
        };
        Ok(PySpool(spool, self.1.clone()))
    }

    /// The files of which the spool has no patch, and those with waveforms
    /// that are not decoded: the path, why, and whether it has patches all
    /// the same. Of a directory, where its index was made or changed for it.
    /// One that holds a log beside its waveforms is not among them.
    fn left_out(&self, py: Python<'_>) -> PyResult<Vec<(PathBuf, String, bool)>> {
        if matches!(self.1, Of::Directory(_)) && self.0.scanned() == 0 {
            return Ok(vec![]);
        }
        let skipped = detach_serial(py, |_| self.0.skipped()).map_err(raised)?;
        let told = skipped.into_iter().filter(|s| s.undecoded || !s.partly);
        Ok(told.map(|s| (s.path, s.why, s.partly)).collect())
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        detach_serial(py, |_| self.0.len()).map_err(raised)
    }

    /// The dimensions that some patch has.
    #[getter]
    fn dims(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        let mut dims: Vec<String> = vec![];
        let seen = detach_serial(py, |_| self.patches())?;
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
        if self.0.is_empty().map_err(raised)? {
            return self.of(vec![]); // (as DASCore it would miss the names, dasrust #66)
        }
        let spool = &self.0;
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
            let refuse = |error| match detach_serial(py, |_| self.patches()) {
                Ok(patches) => (patches.iter())
                    .find_map(|patch| blank(patch, &names))
                    .map_or(error, value_error),
                Err(_) => error,
            };
            let queries = values::spool_queries(queries, kind_of).map_err(refuse)?;
            let out = detach_serial(py, |_| spool.select(&named(&queries)));
            out.map_err(|error| refuse(raised(error)))?
        };
        Ok(self.made(&out))
    }

    /// The spool of what a processing step makes of each patch, several at
    /// once on the engine's threads: on the lazy backend what it will make.
    /// Of patches it refuses, or whose result no spool holds (a step of many
    /// digits), the first is named.
    fn run(&self, py: Python<'_>, step: &PyStep) -> PyResult<PySpool> {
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
        Ok(self.made(&detach_serial(py, |_| run())?))
    }

    fn write(&self, py: Python<'_>, path: PathBuf, writer: &PyWriter) -> PyResult<()> {
        let written = detach_serial(py, |_| writer.spool(&self.0, &path));
        let one = "file_format: a SAC file holds one channel";
        written.ok_or_else(|| value_error(one))?.map_err(unwritten)
    }

    /// The patches at these places, read or computed, several at once.
    fn load(&self, py: Python<'_>, places: Vec<usize>) -> PyResult<Vec<PyPatch>> {
        let load = || {
            let patches = places.iter().map(|&k| self.member(k));
            let patches = patches.collect::<PyResult<Vec<_>>>()?;
            let held = engine::each(&patches, |patch| patch.load());
            let held = held.into_iter().zip(&places);
            held.map(|(held, &k)| held.map_err(|error| at(k, raised(error))))
                .collect::<PyResult<Vec<_>>>()
        };
        let held = detach_serial(py, |_| load())?;
        Ok(held.into_iter().map(PyPatch::from).collect())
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
            writer.files(self.0.get(*k).map_err(raised), paths)
        };
        let written = detach_serial(py, |_| {
            let written = engine::each(&jobs, write);
            crate::give_back_memory();
            written
        });
        written.into_iter().collect()
    }

    /// Patches of one dtype that follow one another along `dim` joined, or
    /// cut into windows of a length; along time channel by channel, as
    /// dasrust would take the records of several stations for overlapping
    /// pieces of one recording (dasrust #41). What cannot be joined is
    /// refused here, not when it is taken.
    #[allow(clippy::too_many_arguments)]
    fn merge(
        &self,
        py: Python<'_>,
        dim: &str,
        length: Option<&Bound<'_, PyAny>>,
        overlap: Option<&Bound<'_, PyAny>>,
        keep_partial: bool,
        align: bool,
        conflict: &str,
    ) -> PyResult<PySpool> {
        let conflict = choice("conflict", conflict, &CONFLICTS)?;
        let mut how = Merge::default()
            .conflict(conflict)
            .keep_partial(keep_partial)
            .align(align);
        if dim == "time" {
            how = how.max_drift(MOVED); // (dasrust alone joins steps up to 5 % apart)
        }
        how.length = length.map(|x| amount(dim, x)).transpose()?;
        how.overlap = overlap.map(|x| amount("overlap", x)).transpose()?;
        let merge = || {
            let patches = self.patches()?;
            if let Some(k) = patches.iter().position(processed) {
                return Err(value_error(format!(
                    "chunk: patch {k} waits for a processing step, which the join would change; \
                     chunk the spool first and process it then, or load() it"
                )));
            }
            let without = |patch: &Patch| !patch.dims().iter().any(|held| held == dim);
            if let Some(k) = patches.iter().position(without) {
                let dims = patches[k].dims().join(", ");
                let why = format!("{dim}: patch {k} has no such dimension, only {dims}");
                return Err(value_error(why));
            }
            let groups = match dim {
                "time" => by_channel(patches).map_err(raised)?,
                _ => by_dtype(patches),
            };
            let (mut joined, mut short) = (vec![], None);
            for patches in groups {
                if dim != "time" {
                    no_overlap(&patches, dim, conflict).map_err(raised)?;
                }
                // (a sample that comes this little before a window is its first, so
                // that a clock some microseconds ahead cuts no other windows)
                let early = match align && dim == "time" {
                    true => engine::early(&patches),
                    false => 0,
                };
                let patches = patches.into_iter().map(|patch| engine::later(patch, early));
                let merged = (patches.collect::<Result<Vec<_>, _>>().and_then(Spool::new))
                    .and_then(|spool| spool.merge_with(dim, &how));
                let members = merged.and_then(|spool| {
                    let back = |patch: Result<Patch, _>| engine::later(patch?, -early);
                    spool.iter().map(back).collect::<Result<Vec<_>, _>>()
                });
                match members {
                    // (refused where no group has a stretch as long)
                    Err(e) if e.kind() == Some(Kind::NoOutput) => short = short.or(Some(e)),
                    members => joined.extend(members.map_err(raised)?),
                }
            }
            match short {
                Some(error) if joined.is_empty() => Err(raised(error)),
                _ => self.of(joined),
            }
        };
        detach_serial(py, |_| merge())
    }

    /// Patches with the same other coordinates joined along `dim`, at most
    /// `members` to one; steps that wait go on waiting.
    fn concatenate(
        &self,
        py: Python<'_>,
        dim: &str,
        members: Option<i64>,
        conflict: &str,
    ) -> PyResult<PySpool> {
        let mut how = Concatenate::default().conflict(choice("conflict", conflict, &CONFLICTS)?);
        if let Some(members) = members {
            how = how.count(count(dim, members)?);
        }
        let join = || {
            let mut patches = engine::of_one_rate(self.patches()?).map_err(raised)?;
            if dim != "time" {
                patches = engine::at_shared_times(patches).map_err(raised)?;
            }
            let spool = Spool::new(patches).and_then(|spool| spool.concatenate(dim, &how));
            Ok(self.made(&spool.map_err(raised)?))
        };
        detach_serial(py, |_| join())
    }
}
