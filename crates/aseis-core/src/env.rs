//! On/off switches read from the environment by the tests and benchmarks
//! (`ASEIS_REQUIRE_REFERENCE`, `ASEIS_SLOW_TESTS`, `ASEIS_GOLDEN_EXACT`,
//! `ASEIS_GOLDEN_PRINT`, ...). One rule for every switch, the same as
//! `tests/conftest.py::env_flag` on the Python side:
//!
//! * off: unset, empty, `0`, `false`, `no`, `off`;
//! * on: `1`, `true`, `yes`, `on`;
//!
//! case-insensitive, ignoring surrounding ASCII whitespace. Any other value is an
//! error, so a misspelled switch cannot silently pass or skip a test.

/// Whether `value`, the value of the switch `name` (`None` when unset), is
/// on; an error naming the switch for a value that is neither on nor off.
pub fn parse_flag(name: &str, value: Option<&str>) -> Result<bool, String> {
    let Some(v) = value else {
        return Ok(false);
    };
    match v.trim_ascii().to_ascii_lowercase().as_str() {
        "" | "0" | "false" | "no" | "off" => Ok(false),
        "1" | "true" | "yes" | "on" => Ok(true),
        _ => Err(format!(
            "{name}={v:?} is neither on (1, true, yes, on) nor off \
             (unset, empty, 0, false, no, off)"
        )),
    }
}

/// Whether the environment variable `name` is on ([`parse_flag`]).
///
/// # Panics
///
/// If the variable has any other value, or is not valid Unicode: meant
/// for tests and benchmarks, where a bad switch must stop the run.
pub fn flag(name: &str) -> bool {
    flag_value(name, std::env::var(name))
}

/// [`flag`] of the result of `std::env::var(name)`.
fn flag_value(name: &str, value: Result<String, std::env::VarError>) -> bool {
    let value = match value {
        Ok(v) => Some(v),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(v)) => panic!("{name}={v:?} is not valid Unicode"),
    };
    parse_flag(name, value.as_deref()).unwrap_or_else(|e| panic!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env::VarError;

    #[test]
    fn one_rule_for_every_switch() {
        for (value, on) in [
            (None, false),
            (Some(""), false),
            (Some(" "), false),
            (Some("0"), false),
            (Some("false"), false),
            (Some("No"), false),
            (Some("OFF"), false),
            (Some("1"), true),
            (Some("true"), true),
            (Some("TRUE"), true),
            (Some(" yes\n"), true),
            (Some("on"), true),
        ] {
            assert_eq!(parse_flag("X", value), Ok(on), "{value:?}");
        }
        for value in ["2", "y", "enabled", "-1", "0.0", "\x1cyes", "\u{a0}1"] {
            let e = parse_flag("ASEIS_X", Some(value)).unwrap_err();
            assert!(e.starts_with(&format!("ASEIS_X={value:?}")), "{e}");
        }
    }

    #[test]
    fn flag_of_the_environment() {
        assert!(!flag("ASEIS_CORE_ENV_TEST_NEVER_SET"));
        assert!(flag_value("X", Ok("yes".into())));
        assert!(!flag_value("X", Err(VarError::NotPresent)));
        let bad = std::panic::catch_unwind(|| flag_value("X", Ok("maybe".into())));
        assert!(bad.is_err());
    }

    #[cfg(unix)]
    #[test]
    fn flag_of_non_unicode_panics() {
        use std::os::unix::ffi::OsStringExt;
        let v = std::ffi::OsString::from_vec(vec![0xff]);
        let bad = std::panic::catch_unwind(|| flag_value("X", Err(VarError::NotUnicode(v))));
        assert!(bad.is_err());
    }
}
