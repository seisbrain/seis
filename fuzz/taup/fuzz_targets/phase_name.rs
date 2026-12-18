//! Reading fuzzed phase names (`phase_legs`) and computing their arrivals
//! in iasp91 for a fuzzed source, receiver and distance: an error, a
//! skipped phase or arrivals with finite times and angles, never a panic.
#![no_main]

mod common;

use common::Bytes;
use libfuzzer_sys::fuzz_target;
use seis_taup::{builtin, phase::phase_legs, phase_names, travel_times};

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let s = b.f64(0.0, 6371.0);
    let r = b.f64(0.0, 6371.0);
    let d = b.f64(-400.0, 400.0);
    let name = String::from_utf8_lossy(b.0).into_owned();
    if name.len() > 64 {
        return;
    }
    // (a group such as ttp is read as its names)
    let readable = phase_names(&[&name]).iter().all(|n| phase_legs(n).is_ok());
    let model = builtin("iasp91").unwrap();
    let tt = travel_times(&model, &[s], &[r], &[d], &[name]);
    if !readable {
        assert!(tt.is_err());
    }
    if let Ok(tt) = tt {
        assert!(tt.rows.iter().all(|row| {
            row.time.is_finite()
                && row.time >= 0.0
                && row.takeoff_angle.is_finite()
                && row.incident_angle.is_finite()
        }));
    }
});
