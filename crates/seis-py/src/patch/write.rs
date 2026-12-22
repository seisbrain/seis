//! Patches written to files: a format of dasrust's with its options, read
//! from Python.

use std::io;
use std::path::{Path, PathBuf};

use dasrust::{
    Attrs, Data, Error, Mseed, MseedEncoding, Patch, Ratio, Result, Sac, Samples, Spool, Value,
    exact_time, manager,
};
use pyo3::exceptions::PyFileExistsError;
use pyo3::prelude::*;

use super::lanes::codes;
use super::process::{choice, count};
use super::values::raised;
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
        match &self.0 {
            Format::Mseed(options) => patch.write_mseed(path, options),
            Format::Sac(options) if path.is_dir() => patch.write_sac_files(path, options).map(drop),
            Format::Sac(options) => patch.write_sac(path, options),
        }
    }

    /// The patch read or computed and written to this file, or a file for
    /// each of its channels: None once it is, or why it is left out, with
    /// none of its files. What the disk refuses is an error, as it would
    /// refuse the next patch too.
    pub(super) fn files(
        &self,
        patch: PyResult<Patch>,
        paths: &[PathBuf],
    ) -> PyResult<Option<PyErr>> {
        let patch = match patch.and_then(|patch| patch.load().map_err(raised)) {
            Ok(patch) => patch,
            Err(error) => return Ok(Some(error)),
        };
        let mut own = vec![];
        let written = self.channels(&patch, paths, &mut own);
        if !matches!(written, Ok(None)) {
            for path in own {
                let _ = std::fs::remove_file(path); // the first error is the one to tell
            }
        }
        written
    }

    /// `files` of a patch in memory, with the files it made in `own`.
    fn channels<'a>(
        &self,
        patch: &Patch,
        paths: &'a [PathBuf],
        own: &mut Vec<&'a Path>,
    ) -> PyResult<Option<PyErr>> {
        let other = patch.dims().iter().find(|dim| *dim != "time");
        for (row, path) in paths.iter().enumerate() {
            let row = row as i64;
            let channel = match other {
                Some(dim) if paths.len() > 1 => {
                    patch.iselect(&[(dim, Samples::Range(Some(row), Some(row + 1)))])
                }
                _ => Ok(patch.clone()),
            };
            let channel = channel.map_err(raised)?;
            if let Err(refused) = self.check(&channel, path) {
                return Ok(Some(refused));
            }
            // (by another call or program, since the names were made)
            if path.symlink_metadata().is_ok() {
                let text = format!("{} is there; nothing is written over it", path.display());
                return Err(PyFileExistsError::new_err(text));
            }
            match self.patch(&channel, path) {
                Ok(()) => own.push(path),
                Err(disk @ Error::Io(_)) => return Err(raised(disk)),
                Err(refused) => return Ok(Some(raised(refused))),
            }
        }
        Ok(None)
    }

    /// One file of every patch; None where the format holds one channel.
    pub(super) fn spool(&self, spool: &Spool, path: &Path) -> Option<Result<()>> {
        let Format::Mseed(options) = &self.0 else {
            return None;
        };
        Some(spool.write_mseed(path, options))
    }
}

/// The writer of a format, its options refused where no file can have
/// them: where a patch that every file holds is not written.
fn writer(format: Format) -> PyResult<PyWriter> {
    let least = || {
        let time = exact_time(0, Ratio::from(1_000_000_000), 1)?;
        let coords = manager(&["time"], vec![("time", None, time)])?;
        let codes = [
            ("network", "XX"),
            ("station", "XX"),
            ("seed_channel", "BHZ"),
        ];
        let attrs: Attrs = codes
            .map(|(name, code)| (name, Value::from(code)))
            .into_iter()
            .collect();
        let patch = Patch::new(Data::from_vec(vec![0i32], vec![1])?, coords, attrs)?;
        match &format {
            Format::Mseed(options) => patch.write_mseed_to(io::sink(), options),
            Format::Sac(options) => patch.write_sac_to(io::sink(), options),
        }
    };
    least().map_err(raised)?;
    Ok(PyWriter(format))
}

/// A number that a byte holds.
fn byte(name: &str, value: i64) -> PyResult<u8> {
    u8::try_from(value).map_err(|_| value_error(format!("{name}: {value} is not 0 to 255")))
}

#[pymethods]
impl PyWriter {
    /// What the names of the format's files end in.
    #[getter]
    fn extension(&self) -> &'static str {
        match self.0 {
            Format::Mseed(_) => ".mseed",
            Format::Sac(_) => ".sac",
        }
    }

    /// Whether a file holds one channel.
    #[getter]
    fn one_channel(&self) -> bool {
        matches!(self.0, Format::Sac(_))
    }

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
        writer(Format::Mseed(options))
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
        writer(Format::Sac(options))
    }
}
