//! Helpers shared by the integration tests: finding the reference
//! binaries and the HypoDD example data, and skipping (or, with
//! `ASEIS_REQUIRE_REFERENCE`, failing) when they are missing.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

/// Whether `ASEIS_REQUIRE_REFERENCE` is on ([`aseis_core::env::flag`]).
pub fn require_reference() -> bool {
    aseis_core::env::flag("ASEIS_REQUIRE_REFERENCE")
}

/// `v`, or None after printing why the test is skipped; panics instead
/// when the reference is required.
pub fn available<T>(v: Option<T>, what: &str) -> Option<T> {
    if v.is_none() {
        assert!(
            !require_reference(),
            "{what} not available and ASEIS_REQUIRE_REFERENCE is on"
        );
        eprintln!("skipping: {what} not available (set ASEIS_BIN_DIR / ASEIS_HYPODD_EXAMPLES)");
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
        std::env::var_os("ASEIS_HYPODD_EXAMPLES").map(PathBuf::from),
        std::env::var_os("ASEIS_BIN_DIR").map(|b| Path::new(&b).join("../..").join(DOWNLOAD)),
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
