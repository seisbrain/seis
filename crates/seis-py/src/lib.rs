//! The ``seis._seis`` extension module.
//!
//! Each program has its own submodule file (``hash.rs``, ``growclust.rs``,
//! ...) exposing ``register``. Conventions (see AGENTS.md):
//!
//! * Array inputs are ``PyReadonlyArray`` views: no copy is made; contiguous
//!   arrays are borrowed directly.
//! * Array outputs are Rust ``Vec``/``Array`` moved into numpy with
//!   ``into_pyarray``: no copy is made.
//! * Long computations release the GIL: parallel (rayon) work runs on
//!   seis's pool with ``common::detach``; ``py.detach`` only for serial
//!   work (parsing, formatting, file I/O), since rayon reached inside it
//!   would start rayon's global pool.

use pyo3::prelude::*;

/// Rust's allocations in the extension (not Python's or numpy's) come from
/// mimalloc, compiled into it (no system library). Returning new arrays
/// allocates fresh output on every call; the system allocator hands large
/// blocks back to the OS on free and pays page faults on each new one,
/// while mimalloc reuses them (taper of 100 x 1e5 samples, one thread:
/// 41 ms to 15 ms). The cost is that freed memory stays resident until
/// mimalloc's next purge, about one call's output. Arrays moved into numpy
/// are freed by Rust's drop through their capsule, so every block is
/// returned to the allocator that made it. `local_dynamic_tls`: the
/// thread-local model of a library loaded with dlopen, as Python loads
/// extensions.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod common;
mod dvv;
mod growclust;
mod hash;
mod hypodd;
mod hypoinverse;
mod nonlinloc;
mod octo;
mod pick;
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
    // Make ``import seis._seis.<name>`` work.
    py.import("sys")?
        .getattr("modules")?
        .set_item(format!("seis._seis.{name}"), &child)?;
    Ok(())
}

#[pymodule]
fn _seis(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    add_submodule(m, "common", common::register)?;
    add_submodule(m, "dvv", dvv::register)?;
    add_submodule(m, "growclust", growclust::register)?;
    add_submodule(m, "hash", hash::register)?;
    add_submodule(m, "hypodd", hypodd::register)?;
    add_submodule(m, "hypoinverse", hypoinverse::register)?;
    add_submodule(m, "nonlinloc", nonlinloc::register)?;
    add_submodule(m, "pick", pick::register)?;
    add_submodule(m, "octo", octo::register)?;
    add_submodule(m, "response", response::register)?;
    add_submodule(m, "source", source::register)?;
    add_submodule(m, "stationxml", stationxml::register)?;
    add_submodule(m, "waveform", waveform::register)?;
    add_submodule(m, "xcorr", xcorr::register)?;
    Ok(())
}
