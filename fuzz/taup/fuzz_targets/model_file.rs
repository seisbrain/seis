//! Reading `.nd` and `.tvel` files (`parse_nd`, `parse_tvel`) from
//! arbitrary text, then building a model of what reads: an error or a
//! model whose travel times are finite, never a panic.
#![no_main]

mod quick;

use libfuzzer_sys::fuzz_target;
use seis_taup::{Model, parse_nd, parse_tvel, travel_times};

fuzz_target!(|data: &[u8]| {
    let Some((&which, rest)) = data.split_first() else {
        return;
    };
    let text = String::from_utf8_lossy(rest);
    let parsed = if which & 1 == 0 {
        parse_nd(&text)
    } else {
        parse_tvel(&text)
    };
    let Ok(profile) = parsed else {
        return;
    };
    assert_eq!(profile.depth.len(), profile.vp.len());
    assert_eq!(profile.depth.len(), profile.vs.len());
    if !quick::to_sample(&profile) {
        return;
    }
    if let Ok(model) = Model::from_profile("fuzz", &profile) {
        let phases = ["P".to_string(), "S".to_string(), "PcP".to_string()];
        if let Ok(tt) = travel_times(&model, &[0.0, 10.0], &[0.0, 0.0], &[30.0, 90.0], &phases) {
            assert!(tt.rows.iter().all(|r| r.time.is_finite()));
        }
    }
});
