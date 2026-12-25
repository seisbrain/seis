//! The HypoDD example data of the integration tests.

use std::path::{Path, PathBuf};

use seis_testsupport::oracle::skip;

/// The examples of the original, else [`skip`].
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
        .or_else(|| skip("no HypoDD example data (set SEIS_HYPODD_EXAMPLES)"))
}
