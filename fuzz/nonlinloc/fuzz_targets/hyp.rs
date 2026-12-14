#![no_main]
//! Hypocenter-phase (.hyp) text, single or multi-event.

use aseis_nonlinloc::hyp::parse_hyp;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else {
        return;
    };
    if let Ok(events) = parse_hyp(text) {
        for e in &events {
            let _ = e.get("HYPOCENTER.x");
            assert!(
                e.phases
                    .iter()
                    .all(|p| p.1.len() == aseis_nonlinloc::hyp::PHASE_VALUES.len())
            );
        }
    }
});
