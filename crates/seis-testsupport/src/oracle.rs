//! Finding the original programs that differential tests compare with. A
//! test whose oracle is missing is skipped with a note, and fails instead
//! when `SEIS_ORACLE` is on ([`seis_core::env::flag`]).

use std::path::{Path, PathBuf};

/// Whether a missing oracle fails the test: `SEIS_ORACLE` is on.
pub fn required() -> bool {
    seis_core::env::flag("SEIS_ORACLE")
}

/// `None`, printing that the test is skipped because of `why`; fails if
/// the oracle is [`required`].
#[track_caller]
pub fn skip<T>(why: &str) -> Option<T> {
    skip_unless(required(), why)
}

#[track_caller]
fn skip_unless<T>(required: bool, why: &str) -> Option<T> {
    assert!(!required, "SEIS_ORACLE is on but {why}");
    eprintln!("skipping: {why}");
    None
}

/// The original program `name` of `SEIS_BIN_DIR`, else [`skip`].
#[track_caller]
pub fn program(name: &str) -> Option<PathBuf> {
    // (Read first: a bad value fails even where the oracle is found.)
    let required = required();
    let Some(dir) = std::env::var_os("SEIS_BIN_DIR") else {
        return skip_unless(required, "SEIS_BIN_DIR is not set");
    };
    match find(Path::new(&dir), name) {
        Ok(path) => Some(path),
        Err(why) => skip_unless(required, &why),
    }
}

fn find(dir: &Path, name: &str) -> Result<PathBuf, String> {
    let path = dir.join(name);
    if path.is_file() {
        Ok(path)
    } else {
        Err(format!("{} not found", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_oracle_skips() {
        assert_eq!(skip_unless::<()>(false, "x is missing"), None);
    }

    #[test]
    #[should_panic(expected = "SEIS_ORACLE is on but x is missing")]
    fn a_missing_oracle_fails_when_required() {
        skip_unless::<()>(true, "x is missing");
    }

    #[test]
    fn programs_are_files_of_the_directory() {
        let dir = crate::scratch_dir("oracle");
        std::fs::write(dir.join("prog"), "").unwrap();
        assert_eq!(find(&dir, "prog"), Ok(dir.join("prog")));
        let why = find(&dir, "other").unwrap_err();
        assert!(why.contains("other") && why.ends_with("not found"), "{why}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
