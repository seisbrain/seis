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
/// mimalloc, compiled into it (no system library). Every call returns new
/// arrays: glibc's malloc hands large freed blocks back to the OS and pays
/// page faults on each new one, while mimalloc keeps and reuses them
/// (measured: taper of 100 traces of 1e5 samples on one thread, 41 ms to
/// 15 ms). The cost is memory kept resident after a call until mimalloc
/// reuses or purges it (measured: about one call's output). Arrays moved
/// into numpy are freed by Rust's drop of their `PySliceContainer` base,
/// capsules and Arrow exports by Rust destructors, so every block returns
/// to the allocator that made it. `local_dynamic_tls` asks for the ELF
/// thread-local model of a library loaded with dlopen, as Python loads
/// extensions. Not on macOS, where mimalloc 3 keeps its thread state in
/// fixed TLS slots that another mimalloc in the process (pyarrow's) uses
/// too.
#[cfg(not(target_os = "macos"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// mimalloc reserves address space for its arenas 1 GiB at a time. Under an
/// address-space limit (``RLIMIT_AS``: ``ulimit -v``, a batch system's
/// ``h_vmem``) the reservation counts against the limit and leaves seis's
/// pool (`common::pool`) little room, so there arenas are reserved 64 MiB at
/// a time (mimalloc doubles the size every 8 arenas). Called before the
/// module allocates anything.
#[cfg(target_os = "linux")]
fn limit_arena_reserve() {
    use std::ffi::{c_int, c_long};
    unsafe extern "C" {
        fn mi_option_set(option: c_int, value: c_long);
    }
    /// `mi_option_arena_reserve` of `mi_option_e` in mimalloc.h (3.3).
    const ARENA_RESERVE: c_int = 23;
    /// KiB.
    const RESERVE: c_long = 64 << 10;
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit writes only the struct it is given.
    let found = unsafe { libc::getrlimit(libc::RLIMIT_AS, &raw mut limit) } == 0;
    if found && limit.rlim_cur != libc::RLIM_INFINITY {
        // SAFETY: sets one option of the mimalloc linked into this library;
        // it allocates nothing.
        unsafe { mi_option_set(ARENA_RESERVE, RESERVE) };
    }
}

/// Gives the memory of freed blocks back to the system at once, for work
/// that goes by the memory that is free: what each thread freed would
/// otherwise count as used for a while.
pub(crate) fn give_back_memory() {
    #[cfg(not(target_os = "macos"))]
    {
        unsafe extern "C" {
            fn mi_collect(force: bool);
        }
        // SAFETY: any thread may call it at any time; it frees nothing that
        // is in use.
        unsafe { mi_collect(true) };
    }
}

mod catalog;
mod common;
mod dvv;
mod greens;
mod growclust;
mod hash;
mod hspec96;
mod hypodd;
mod hypoinverse;
mod isola;
mod ml;
mod nonlinloc;
mod octo;
mod patch;
mod pick;
mod qseis;
mod quakeml;
mod real;
mod response;
mod satsi;
mod slopes;
mod source;
mod specfem2d;
mod stationxml;
mod surface;
mod taup;
mod velocity;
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
    #[cfg(target_os = "linux")]
    limit_arena_reserve();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    add_submodule(m, "catalog", catalog::register)?;
    add_submodule(m, "common", common::register)?;
    add_submodule(m, "dvv", dvv::register)?;
    add_submodule(m, "greens", greens::register)?;
    add_submodule(m, "growclust", growclust::register)?;
    add_submodule(m, "hash", hash::register)?;
    add_submodule(m, "hspec96", hspec96::register)?;
    add_submodule(m, "hypodd", hypodd::register)?;
    add_submodule(m, "hypoinverse", hypoinverse::register)?;
    add_submodule(m, "isola", isola::register)?;
    add_submodule(m, "ml", ml::register)?;
    add_submodule(m, "nonlinloc", nonlinloc::register)?;
    add_submodule(m, "patch", patch::register)?;
    add_submodule(m, "pick", pick::register)?;
    add_submodule(m, "qseis", qseis::register)?;
    add_submodule(m, "octo", octo::register)?;
    add_submodule(m, "real", real::register)?;
    add_submodule(m, "quakeml", quakeml::register)?;
    add_submodule(m, "response", response::register)?;
    add_submodule(m, "satsi", satsi::register)?;
    add_submodule(m, "slopes", slopes::register)?;
    add_submodule(m, "source", source::register)?;
    add_submodule(m, "specfem2d", specfem2d::register)?;
    add_submodule(m, "stationxml", stationxml::register)?;
    add_submodule(m, "surface", surface::register)?;
    add_submodule(m, "taup", taup::register)?;
    add_submodule(m, "velocity", velocity::register)?;
    add_submodule(m, "waveform", waveform::register)?;
    add_submodule(m, "xcorr", xcorr::register)?;
    Ok(())
}
