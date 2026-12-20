//! Patches written to files: a format of dasrust's with its options, read
//! from Python.

use std::path::Path;

use dasrust::{Coordinate, Mseed, MseedEncoding, Patch, Result, Sac, Spool, Value};
use pyo3::prelude::*;

use super::engine;
use super::lanes::codes;
use super::process::{choice, count};
use crate::common::value_error;

/// A format to write, and how.
#[pyclass(frozen, name = "Writer", module = "seis._seis.patch")]
pub(super) struct PyWriter(Format);

enum Format {
    Mseed(Mseed),
    Sac(Sac),
}

impl PyWriter {
    /// What dasrust lets pass, or says in the names of its own functions: a
    /// SAC file holds one channel, and no channel code need be stated.
    pub(super) fn check(&self, patch: &Patch, path: &Path) -> PyResult<()> {
        if let Format::Mseed(_) = self.0 {
            return Ok(());
        }
        let [.., channels] = codes(patch).map_err(value_error)?;
        if channels.len() > 1 && !path.is_dir() {
            return Err(value_error(format!(
                "path: a SAC file holds one channel and the patch has {}; give a folder \
                 that exists, for a file each",
                channels.len()
            )));
        }
        let name = "seed_channel";
        let attr = patch.attrs().get(name);
        let named = patch.coordinates().any(|c| c.name() == name)
            || attr.is_some_and(|code| !matches!(code, Value::Null) && *code != "".into());
        if !named && channels.iter().any(|code| !code.is_empty()) {
            return Err(value_error(
                "seed_channel: the file would lose the channel codes; give them this name, as \
                 a coordinate along channel or an attr",
            ));
        }
        Ok(())
    }

    /// One file; or for SAC in a folder, a file for each channel.
    pub(super) fn patch(&self, patch: &Patch, path: &Path) -> Result<()> {
        let patch = &spelled(patch)?.unwrap_or_else(|| patch.clone());
        match &self.0 {
            Format::Mseed(options) => patch.write_mseed(path, options),
            Format::Sac(options) if path.is_dir() => patch.write_sac_files(path, options).map(drop),
            Format::Sac(options) => patch.write_sac(path, options),
        }
    }

    /// One file of every patch; None where the format holds one channel.
    pub(super) fn spool(&self, spool: &Spool, path: &Path) -> Option<Result<()>> {
        let Format::Mseed(options) = &self.0 else {
            return None;
        };
        let write = || {
            let patches = spool.iter().collect::<Result<Vec<_>>>()?;
            let others = patches.iter().map(spelled).collect::<Result<Vec<_>>>()?;
            if others.iter().all(Option::is_none) {
                return spool.write_mseed(path, options);
            }
            let each = others.into_iter().zip(patches);
            let each = each.map(|(other, patch)| other.unwrap_or(patch));
            Spool::new(each)?.write_mseed(path, options)
        };
        Some(write())
    }
}

/// The patch without its source ids where a channel code has fewer than
/// three letters: an id does not tell such a code from its neighbours, and
/// the formats hold the codes, which the writer takes then. None where it
/// is to be written as it is.
fn spelled(patch: &Patch) -> Result<Option<Patch>> {
    let held = |c: &Coordinate<'_>| c.name() == "source_id";
    // (codes that cannot be read are the writer's to refuse)
    let Some([.., channels]) = codes(patch)
        .ok()
        .filter(|_| patch.coordinates().any(|c| held(&c)))
    else {
        return Ok(None);
    };
    if channels.iter().all(|code| code.chars().count() >= 3) {
        return Ok(None);
    }
    let dims = patch.dims().to_vec();
    let coords = patch.coordinates().filter(|c| !held(c)).map(|c| {
        let on = (!dims.iter().any(|dim| dim == c.name())).then(|| c.dims().to_vec());
        (c.name().to_string(), on, c.coord().clone())
    });
    let coords = engine::manager(dims.clone(), coords.collect())?;
    Patch::new(patch.data().clone(), coords, patch.attrs().clone()).map(Some)
}

/// A number that a byte holds.
fn byte(name: &str, value: i64) -> PyResult<u8> {
    u8::try_from(value).map_err(|_| value_error(format!("{name}: {value} is not 0 to 255")))
}

#[pymethods]
impl PyWriter {
    #[staticmethod]
    #[pyo3(signature = (
        version=None, *, encoding=None, record_length=None, publication_version=None,
        round_times=false
    ))]
    fn mseed(
        version: Option<i64>,
        encoding: Option<&str>,
        record_length: Option<i64>,
        publication_version: Option<i64>,
        round_times: bool,
    ) -> PyResult<PyWriter> {
        let mut options = Mseed::default().round_times(round_times);
        if let Some(version) = version {
            options = options.version(byte("file_version", version)?);
        }
        if let Some(encoding) = encoding {
            let encodings = [
                ("STEIM1", MseedEncoding::Steim1),
                ("STEIM2", MseedEncoding::Steim2),
                ("INT32", MseedEncoding::Int32),
            ];
            options = options.encoding(choice("encoding", encoding, &encodings)?);
        }
        if let Some(bytes) = record_length {
            options = options.record_length(count("record_length", bytes)?);
        }
        if let Some(publication) = publication_version {
            options = options.publication_version(byte("publication_version", publication)?);
        }
        Ok(PyWriter(Format::Mseed(options)))
    }

    #[staticmethod]
    #[pyo3(signature = (version=None, *, round_times=false, round_samples=false))]
    fn sac(version: Option<i64>, round_times: bool, round_samples: bool) -> PyResult<PyWriter> {
        let mut options = Sac::default()
            .round_times(round_times)
            .round_samples(round_samples);
        if let Some(version) = version {
            options = options.version(byte("file_version", version)?);
        }
        Ok(PyWriter(Format::Sac(options)))
    }
}
