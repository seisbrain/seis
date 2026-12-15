#![no_main]
//! Control-file text: parsing (with `INCLUDE` files read in place),
//! formatting and every derived input must return a value or an error,
//! never panic; formatted text parses back to the same statements.

use aseis_nonlinloc::NllError;
use aseis_nonlinloc::control::Control;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    // the text before the first NUL is the control file, the rest the
    // file every INCLUDE names (absent without a NUL)
    let (main, included) = match text.split_once('\0') {
        Some((m, i)) => (m, Some(i)),
        None => (text, None),
    };
    let expanded = Control::parse_with_includes(main, |name| {
        included
            .map(str::to_string)
            .ok_or_else(|| NllError::InvalidParameter(format!("no {name}")))
    });
    if let Ok(c) = &expanded {
        assert!(c.statements.iter().all(|s| s.keyword != "INCLUDE"));
        let again = Control::parse(&c.text()).expect("formatted expanded text parses");
        assert_eq!(again.text(), c.text());
    }
    let Ok(c) = Control::parse(main) else {
        assert!(expanded.is_err());
        return;
    };
    let again = Control::parse(&c.text()).expect("formatted control text parses");
    assert_eq!(again.text(), c.text());
    let _ = c.projection();
    let _ = c.layers();
    let _ = c.model_grid();
    let _ = c.time_mode();
    let _ = c.stations();
    let _ = c.phase_ids();
    let _ = c.qual2err();
    let _ = c.locate_config();
});
