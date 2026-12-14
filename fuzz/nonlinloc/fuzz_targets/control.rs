#![no_main]
//! Control-file text: parsing, formatting and every derived input must
//! return a value or an error, never panic; formatted text parses back to
//! the same statements.

use aseis_nonlinloc::control::Control;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    let Ok(c) = Control::parse(text) else {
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
