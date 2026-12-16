//! The ``aseis._aseis`` extension module.
//!
//! Each program has its own submodule file (``hash.rs``, ``growclust.rs``,
//! ...) exposing ``register``. Conventions (see AGENTS.md):
//!
//! * Array inputs are ``PyReadonlyArray`` views: no copy is made; contiguous
//!   arrays are borrowed directly.
//! * Array outputs are Rust ``Vec``/``Array`` moved into numpy with
//!   ``into_pyarray``: no copy is made.
//! * Long computations release the GIL: parallel (rayon) work runs on
//!   aseis's pool with ``common::detach``; ``py.detach`` only for serial
//!   work (parsing, formatting, file I/O), since rayon reached inside it
//!   would start rayon's global pool.

use pyo3::prelude::*;

mod common;
mod dvv;
mod growclust;
mod hash;
mod hypodd;
mod hypoinverse;
mod nonlinloc;
mod pick;
mod pyocto;
mod response;
mod source;
mod stationxml;
mod waveform;
mod xcorr;

fn add_submodule(
    parent: &Bound<'_, PyModule>,
    name: &str,
    register: fn(&Bound<'_, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let py = parent.py();
    let child = PyModule::new(py, name)?;
    register(&child)?;
    parent.add_submodule(&child)?;
    // Make ``import aseis._aseis.<name>`` work.
    py.import("sys")?
        .getattr("modules")?
        .set_item(format!("aseis._aseis.{name}"), &child)?;
    Ok(())
}

#[pymodule]
fn _aseis(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    add_submodule(m, "common", common::register)?;
    add_submodule(m, "dvv", dvv::register)?;
    add_submodule(m, "growclust", growclust::register)?;
    add_submodule(m, "hash", hash::register)?;
    add_submodule(m, "hypodd", hypodd::register)?;
    add_submodule(m, "hypoinverse", hypoinverse::register)?;
    add_submodule(m, "nonlinloc", nonlinloc::register)?;
    add_submodule(m, "pick", pick::register)?;
    add_submodule(m, "pyocto", pyocto::register)?;
    add_submodule(m, "response", response::register)?;
    add_submodule(m, "source", source::register)?;
    add_submodule(m, "stationxml", stationxml::register)?;
    add_submodule(m, "waveform", waveform::register)?;
    add_submodule(m, "xcorr", xcorr::register)?;
    Ok(())
}
