//! Reading PyOcto travel-time table files (`TravelTimeTable::read`) from
//! arbitrary bytes: an error or a valid table, never a panic or a huge
//! allocation.
#![no_main]

use aseis_pyocto::TravelTimeTable;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let dir = std::env::temp_dir().join(format!("aseis-pyocto-fuzz-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("table");
    if std::fs::write(&path, data).is_err() {
        return;
    }
    if let Ok(t) = TravelTimeTable::read(&path) {
        assert_eq!(t.p_times().len(), t.nx() * t.nz());
        assert!(t.p_times().iter().chain(t.s_times()).all(|v| v.is_finite()));
        let _ = t.interpolate(1.5, 0.5, aseis_pyocto::Phase::S);
    }
});
