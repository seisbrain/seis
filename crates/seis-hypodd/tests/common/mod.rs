//! Helpers shared by the integration tests: finding the reference
//! binaries and the HypoDD example data, and skipping (or, with
//! `SEIS_ORACLE`, failing) when they are missing.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

/// Whether `SEIS_ORACLE` is on ([`seis_testsupport::env::flag`]).
pub fn require_reference() -> bool {
    seis_testsupport::env::flag("SEIS_ORACLE")
}

/// `v`, or None after printing why the test is skipped; panics instead
/// when the reference is required.
pub fn available<T>(v: Option<T>, what: &str) -> Option<T> {
    if v.is_none() {
        assert!(
            !require_reference(),
            "{what} not available and SEIS_ORACLE is on"
        );
        eprintln!("skipping: {what} not available (set SEIS_BIN_DIR / SEIS_HYPODD_EXAMPLES)");
    }
    v
}

#[macro_export]
macro_rules! require {
    ($e:expr, $what:literal) => {
        match $crate::common::available($e, $what) {
            Some(v) => v,
            None => return,
        }
    };
}

pub fn examples() -> Option<PathBuf> {
    const DOWNLOAD: &str = "cmake/_deps/hypodd_upstream-src/examples";
    let candidates = [
        std::env::var_os("SEIS_HYPODD_EXAMPLES").map(PathBuf::from),
        std::env::var_os("SEIS_BIN_DIR").map(|b| Path::new(&b).join("../..").join(DOWNLOAD)),
        Some(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../build/reference")
                .join(DOWNLOAD),
        ),
    ];
    candidates
        .into_iter()
        .flatten()
        .find(|p| p.join("example1").is_dir())
}
